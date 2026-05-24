import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, false_discovery_control
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from himalaya.kernel_ridge import KernelRidgeCV


BRAIN_DIR = Path("/home/scur0416/brainPredicitivitySentenceEmbeddings/results/brainPreprocessed")
EMB_DIR = Path("/home/scur0416/brainPredicitivitySentenceEmbeddings/results/embeddings")
VEM_DIR = Path("/home/scur0416/brainPredicitivitySentenceEmbeddings/results/vem")
TABLE_DIR = Path("/home/scur0416/brainPredicitivitySentenceEmbeddings/results/tables")
OUT_DIR = Path("/home/scur0416/brainPredicitivitySentenceEmbeddings/results/permutation")

MODEL_DIRS = {
    "llm": EMB_DIR / "qwen3_4b_llm_embeddings",
    "embedder": EMB_DIR / "qwen3_4b_embedder_embeddings",
}

PARTICIPANTS = ["M02", "M04", "M07", "M15", "P01"]
MODELS = ["llm", "embedder"]


def voxelwise_pearsonr(y_pred, y_true):
    corrs, _ = pearsonr(y_pred, y_true, axis=0)
    return corrs.astype(np.float32)


def run_one_layer(model_embeddings, brain_responses, n_splits=5):
    """
    Same VEM logic as src/vem.py:
    5-fold CV, KernelRidgeCV inside each fold, one held-out prediction per passage.
    """

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    alphas = np.logspace(1, 20, 20)

    n_stimuli, n_voxels = brain_responses.shape
    preds_all = np.empty((n_stimuli, n_voxels), dtype=np.float32)

    for i, (train_index, test_index) in enumerate(kf.split(model_embeddings)):
        X_train = model_embeddings[train_index, :]
        X_test = model_embeddings[test_index, :]

        Y_train = brain_responses[train_index, :]

        pipeline = make_pipeline(
            StandardScaler(with_mean=True, with_std=False),
            KernelRidgeCV(
                alphas=alphas,
                cv=KFold(n_splits=5, shuffle=True, random_state=123),
            ),
        )

        pipeline.fit(X_train, Y_train)

        preds_test = pipeline.predict(X_test)
        preds_all[test_index, :] = preds_test.astype(np.float32)

    r_values = voxelwise_pearsonr(preds_all, brain_responses)

    return r_values


def load_peak_layer(participant, model):
    peak_path = TABLE_DIR / "peak_layers_for_permutation.json"

    if not peak_path.exists():
        raise FileNotFoundError(
            f"Missing {peak_path}. Run python -m src.vem_plots first."
        )

    with open(peak_path, "r") as f:
        peak_layers = json.load(f)

    return int(peak_layers[participant][model])


def compute_permutation_pvalues(real_r, null_rs):
    """
    One-sided p-values:
    p = probability that null r >= observed real r.

    Add +1 correction to avoid zero p-values:
    p = (count(null >= real) + 1) / (n_perm + 1)
    """

    n_perm = null_rs.shape[0]

    p_values = (np.sum(null_rs >= real_r[None, :], axis=0) + 1) / (n_perm + 1)

    return p_values.astype(np.float32)


def run_permutation_test(participant, model_name, n_perm, q, seed):
    peak_layer = load_peak_layer(participant, model_name)

    print("=" * 70)
    print(f"Participant: {participant}")
    print(f"Model:       {model_name}")
    print(f"Peak layer:  {peak_layer:02d}")
    print(f"N perm:      {n_perm}")
    print("=" * 70)

    brain_path = BRAIN_DIR / f"{participant}.npz"
    emb_path = MODEL_DIRS[model_name] / f"layer_{peak_layer:02d}.npy"
    real_r_path = VEM_DIR / participant / model_name / f"layer_{peak_layer:02d}_r.npy"

    brain_responses = np.load(brain_path)["combined_brain"].astype(np.float32)
    model_embeddings = np.load(emb_path).astype(np.float32)
    real_r = np.load(real_r_path).astype(np.float32)

    print(f"  Brain responses:  {brain_responses.shape}")
    print(f"  Model embeddings: {model_embeddings.shape}")
    print(f"  Real r:           {real_r.shape}")

    assert brain_responses.shape[0] == model_embeddings.shape[0] == 168
    assert real_r.shape[0] == brain_responses.shape[1]

    rng = np.random.default_rng(seed)

    n_voxels = brain_responses.shape[1]
    null_rs = np.empty((n_perm, n_voxels), dtype=np.float32)

    for perm_idx in range(n_perm):
        print(f"  Permutation {perm_idx + 1}/{n_perm}", flush=True)

        shuffled_indices = rng.permutation(brain_responses.shape[0])
        shuffled_brain = brain_responses[shuffled_indices, :]

        perm_r = run_one_layer(
            model_embeddings=model_embeddings,
            brain_responses=shuffled_brain,
        )

        null_rs[perm_idx, :] = perm_r

    p_values = compute_permutation_pvalues(real_r=real_r, null_rs=null_rs)

    # FDR correction across voxels
    p_values_fdr = false_discovery_control(
        p_values,
        method="bh",
    ).astype(np.float32)

    significant = p_values_fdr < q
    proportion_significant = float(np.mean(significant))

    mean_real_r = float(np.nanmean(real_r))
    n_significant = int(np.sum(significant))

    print(f"  Mean real r:              {mean_real_r:.5f}")
    print(f"  Significant voxels:       {n_significant}/{n_voxels}")
    print(f"  Proportion significant:   {proportion_significant:.5f}")

    save_dir = OUT_DIR / participant / model_name
    save_dir.mkdir(parents=True, exist_ok=True)

    np.save(save_dir / f"layer_{peak_layer:02d}_null_rs.npy", null_rs)
    np.save(save_dir / f"layer_{peak_layer:02d}_p_values.npy", p_values)
    np.save(save_dir / f"layer_{peak_layer:02d}_p_values_fdr.npy", p_values_fdr)
    np.save(save_dir / f"layer_{peak_layer:02d}_significant.npy", significant)

    summary = {
        "participant": participant,
        "model": model_name,
        "peak_layer": peak_layer,
        "n_perm": n_perm,
        "q": q,
        "seed": seed,
        "n_voxels": n_voxels,
        "mean_real_r": mean_real_r,
        "n_significant": n_significant,
        "proportion_significant": proportion_significant,
    }

    with open(save_dir / f"layer_{peak_layer:02d}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--participant", choices=PARTICIPANTS + ["all"], default="M02")
    parser.add_argument("--model", choices=MODELS + ["all"], default="llm")
    parser.add_argument("--n_perm", type=int, default=1000)
    parser.add_argument("--q", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()

    participants = PARTICIPANTS if args.participant == "all" else [args.participant]
    models = MODELS if args.model == "all" else [args.model]

    all_summaries = []

    for participant in participants:
        for model_name in models:
            summary = run_permutation_test(
                participant=participant,
                model_name=model_name,
                n_perm=args.n_perm,
                q=args.q,
                seed=args.seed,
            )
            all_summaries.append(summary)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_path = OUT_DIR / "permutation_summary_latest.json"
    with open(summary_path, "w") as f:
        json.dump(all_summaries, f, indent=2)

    print("\nDone.")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
    