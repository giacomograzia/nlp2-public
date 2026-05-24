import argparse
import json
from pathlib import Path

import numpy as np
import torch
from himalaya.kernel_ridge import KernelRidgeCV
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

from src.vem import PARTICIPANTS, voxelwise_pearsonr

TARGET_LAYERS = [7, 8, 10, 18, 31, 36]
MODELS = ["llm", "embedder"]

BRAIN_DIR        = Path("/scratch-shared/scur0417/brainPreprocessed")
EMB_DIR          = Path("/home/scur0417/brainPredicitivitySentenceEmbeddings/data/embeddings")
RESIDUAL_OUT_DIR = Path("/home/scur0417/brainPredicitivitySentenceEmbeddings/results/vem_residual")

MODEL_DIRS = {
    "llm":      EMB_DIR / "qwen3_4b_llm_embeddings",
    "embedder": EMB_DIR / "qwen3_4b_embedder_embeddings",
}
MODEL_IDS = {
    "llm":      "Qwen/Qwen3-4B",
    "embedder": "Qwen/Qwen3-Embedding-4B",
}


# layer-0 mean-pool extraction
def extract_layer0_meanpool(model_name: str) -> Path:
    
    save_path = MODEL_DIRS[model_name] / "layer_00_meanpool.npy"
    model_id  = MODEL_IDS[model_name]
    texts     = np.load(BRAIN_DIR / "M02.npz", allow_pickle=True)["combined_text"].tolist()

    print(f"  [extract] layer_00_meanpool not found for '{model_name}'.")
    print(f"  [extract] Loading {model_id} ...")

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model     = (
        AutoModel.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            output_hidden_states=True,
        )
        .to(device)
        .eval()
    )

    embeddings = []
    for i, text in enumerate(texts):
        inputs = tokenizer(
            text, return_tensors="pt", truncation=True, max_length=128
        ).to(device)
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        # hidden_states[0] = input embeddings before any attention
        h0   = outputs.hidden_states[0]                       # (1, seq_len, hidden)
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        mean = (h0 * mask).sum(1) / mask.sum(1)               # (1, hidden)
        embeddings.append(mean.squeeze(0).cpu().float().numpy())
        if (i + 1) % 20 == 0:
            print(f"  [extract] {i + 1}/{len(texts)} passages done")

    out = np.array(embeddings)  # (168, 4096)
    np.save(save_path, out)
    print(f"  [extract] Saved {out.shape} -> {save_path}")

    norms_std = np.linalg.norm(out, axis=1).std()
    variance  = out.var(axis=0).mean()
    print(f"  [extract] row-norm std = {norms_std:.6f}  |  mean variance = {variance:.6f}")
    if norms_std < 1e-6 or variance < 1e-6:
        raise RuntimeError(
            "layer_00_meanpool looks constant — check tokeniser and pooling logic."
        )

    del model
    torch.cuda.empty_cache()

    return save_path


def load_layer0_meanpool(model_name: str) -> np.ndarray:
    """
    Return layer_00_meanpool.npy, 
    extracting it first if necessary.
    """
    save_path = MODEL_DIRS[model_name] / "layer_00_meanpool.npy"
    if not save_path.exists():
        extract_layer0_meanpool(model_name)
    return np.load(save_path).astype(np.float32)


# Residual VEM
def check_linear_dependence(x_lex, x_ctx, alpha=1.0):
    """
    Fit Ridge on the full dataset and report mean R2 across output dimensions.
    This verifies the residual method assumption that x_lex linearly predicts
    x_ctx to a meaningful degree (Schultheiß et al., 2025).
    Ridge is used instead of OLS because n << p (168 samples, 2560 features)- overfit issue OLS
    """
    reg = Ridge(alpha=alpha, fit_intercept=True)
    reg.fit(x_lex, x_ctx)
    x_ctx_hat = reg.predict(x_lex)
    ss_res = ((x_ctx - x_ctx_hat) ** 2).sum(axis=0)
    ss_tot = ((x_ctx - x_ctx.mean(axis=0)) ** 2).sum(axis=0)
    r2_per_dim = 1.0 - ss_res / (ss_tot + 1e-12)
    mean_r2 = float(r2_per_dim.mean())
    print(f"  [linear dependence check] mean R^2 (x_lex -> x_ctx) = {mean_r2:.4f}")
    if mean_r2 < 0.05:
        print("  [warning] low R^2 — x_lex explains little variance in x_ctx; "
              "residual method assumption is weak for this layer.")
    return mean_r2


def run_one_layer_residual(x_lex, x_ctx, brain_responses, n_splits=5):
    """
    Residual variant of run_one_layer from vem.py.

    Within each outer fold: regress x_lex out of x_ctx using Ridge (OLS is
    inappropriate when n << p), then run the standard KernelRidgeCV pipeline
    on the residuals.
    """
    kf     = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    alphas = np.logspace(1, 20, 20)

    n_stimuli, n_voxels = brain_responses.shape
    preds_all = np.empty((n_stimuli, n_voxels), dtype=np.float32)

    for i, (train_idx, test_idx) in enumerate(kf.split(x_ctx)):
        print(f"    Fold {i + 1}/{n_splits}")

        # regress lexical component out of contextual embeddings using Ridge.
        # OLS would overfit (tried), reducing all training residuals to zero.
        # fit only on training data to prevent leakage into test residuals.
        lex_reg = Ridge(alpha=1.0, fit_intercept=True)
        lex_reg.fit(x_lex[train_idx], x_ctx[train_idx])

        r_train = (x_ctx[train_idx] - lex_reg.predict(x_lex[train_idx])).astype(np.float32)
        r_test  = (x_ctx[test_idx]  - lex_reg.predict(x_lex[test_idx])).astype(np.float32)

        # standard brain-encoding pipeline, identical to vem.run_one_layer.
        pipeline = make_pipeline(
            StandardScaler(with_mean=True, with_std=False),
            KernelRidgeCV(
                alphas=alphas,
                cv=KFold(n_splits=5, shuffle=True, random_state=123),
            ),
        )

        pipeline.fit(r_train, brain_responses[train_idx])
        preds_all[test_idx] = pipeline.predict(r_test).astype(np.float32)

    r_values = voxelwise_pearsonr(preds_all, brain_responses)
    return r_values, float(np.nanmean(r_values))


def run_experiment_residual(participant, model_name, layer, x_lex):
    print("=" * 70)
    print(f"Participant: {participant}  |  Model: {model_name}  |  Layer: {layer:02d}")
    print("=" * 70)

    brain_responses = (
        np.load(BRAIN_DIR / f"{participant}.npz")["combined_brain"].astype(np.float32)
    )
    x_ctx = np.load(MODEL_DIRS[model_name] / f"layer_{layer:02d}.npy").astype(np.float32)

    print(f"  Brain:   {brain_responses.shape}")
    print(f"  x_lex:   {x_lex.shape}")
    print(f"  x_ctx:   {x_ctx.shape}")

    assert brain_responses.shape[0] == x_lex.shape[0] == x_ctx.shape[0] == 168

    check_linear_dependence(x_lex, x_ctx)
    r_values, mean_r = run_one_layer_residual(x_lex, x_ctx, brain_responses)
    print(f"  Mean test r (residual): {mean_r:.5f}")

    save_dir = RESIDUAL_OUT_DIR / participant / model_name
    save_dir.mkdir(parents=True, exist_ok=True)
    np.save(save_dir / f"layer_{layer:02d}_r.npy", r_values)

    return mean_r


def main():
    parser = argparse.ArgumentParser(description="Residual VEM analysis")
    parser.add_argument("--participant", choices=PARTICIPANTS + ["all"], default="all")
    parser.add_argument("--model", choices=["llm", "embedder", "all"], default="all")
    parser.add_argument(
        "--layer",
        type=str,
        default="all",
        help="Single int or 'all' (runs TARGET_LAYERS: 7 8 10 18 31 36)",
    )
    args = parser.parse_args()

    participants = PARTICIPANTS if args.participant == "all" else [args.participant]
    models       = MODELS       if args.model       == "all" else [args.model]
    layers       = TARGET_LAYERS if args.layer      == "all" else [int(args.layer)]

    summary = {}

    for model_name in models:
        # Load (or extract) x_lex once per model, shared across all
        # participants and layers since texts are identical.
        x_lex = load_layer0_meanpool(model_name)

        summary.setdefault(model_name, {})
        for participant in participants:
            summary[model_name].setdefault(participant, {})
            for layer in layers:
                mean_r = run_experiment_residual(participant, model_name, layer, x_lex)
                summary[model_name][participant][f"layer_{layer:02d}"] = mean_r

    RESIDUAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = RESIDUAL_OUT_DIR / "summary_residual.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\nDone.")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()