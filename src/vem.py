import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from himalaya.kernel_ridge import KernelRidgeCV


BRAIN_DIR = Path("/scratch-shared/scur0417/brainPreprocessed")
EMB_DIR   = Path("/home/scur0417/brainPredicitivitySentenceEmbeddings/data/embeddings")
OUT_DIR   = Path("/home/scur0417/brainPredicitivitySentenceEmbeddings/results/vem")

MODEL_DIRS = {
    "llm":      EMB_DIR / "qwen3_4b_llm_embeddings",
    "embedder": EMB_DIR / "qwen3_4b_embedder_embeddings",
}

PARTICIPANTS = ["M02", "M04", "M07", "M15", "P01"]
N_LAYERS = 37
LAYERS = list(range(1, N_LAYERS))


def voxelwise_pearsonr(y_pred, y_true):
    """
    Compute one Pearson r per voxel across all 168 held-out predictions.
    """
    corrs, _ = pearsonr(y_pred, y_true, axis=0)
    return corrs.astype(np.float32)


def run_one_layer(model_embeddings, brain_responses, n_splits=5):
    """
    One participant, one model, one layer.

    model_embeddings: shape (168, 2560)
    brain_responses: shape (168, n_voxels)
    """

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    alphas = np.logspace(1, 20, 20)

    n_stimuli, n_voxels = brain_responses.shape

    # Store final held-out predictions for each passage.
    # Each passage will be predicted exactly once.
    preds_all = np.empty((n_stimuli, n_voxels), dtype=np.float32)

    accs_train = np.empty((n_splits, n_voxels), dtype=np.float32)

    for i, (train_index, test_index) in enumerate(kf.split(model_embeddings)):
        print(f"    Fold {i + 1}/{n_splits}")

        X_train = model_embeddings[train_index, :]
        X_test = model_embeddings[test_index, :]

        Y_train = brain_responses[train_index, :]
        Y_test = brain_responses[test_index, :]

        pipeline = make_pipeline(
            StandardScaler(with_mean=True, with_std=False),
            KernelRidgeCV(
                alphas=alphas,
                cv=KFold(n_splits=5, shuffle=True, random_state=123),
            ),
        )

        pipeline.fit(X_train, Y_train)

        # Training accuracy is only diagnostic, not the main result
        preds_train = pipeline.predict(X_train)
        corrs_train, _ = pearsonr(preds_train, Y_train, axis=0)
        accs_train[i] = corrs_train

        # Main held-out prediction
        preds_test = pipeline.predict(X_test)
        preds_all[test_index, :] = preds_test.astype(np.float32)

    r_values = voxelwise_pearsonr(preds_all, brain_responses)

    mean_train_r = float(np.nanmean(accs_train))
    mean_test_r = float(np.nanmean(r_values))

    return r_values, preds_all, mean_train_r, mean_test_r


def run_experiment(participant, model_name, layer):
    print("=" * 70)
    print(f"Participant: {participant}")
    print(f"Model:       {model_name}")
    print(f"Layer:       {layer:02d}")
    print("=" * 70)

    brain_path = BRAIN_DIR / f"{participant}.npz"
    emb_path = MODEL_DIRS[model_name] / f"layer_{layer:02d}.npy"

    brain_responses = np.load(brain_path)["combined_brain"].astype(np.float32)
    model_embeddings = np.load(emb_path).astype(np.float32)

    print(f"  Brain responses:  {brain_responses.shape}")
    print(f"  Model embeddings: {model_embeddings.shape}")

    assert brain_responses.shape[0] == model_embeddings.shape[0] == 168

    r_values, preds_all, mean_train_r, mean_test_r = run_one_layer(
        model_embeddings=model_embeddings,
        brain_responses=brain_responses,
    )

    print(f"  Mean train r diagnostic: {mean_train_r:.5f}")
    print(f"  Mean test r:             {mean_test_r:.5f}")

    save_dir = OUT_DIR / participant / model_name
    save_dir.mkdir(parents=True, exist_ok=True)

    np.save(save_dir / f"layer_{layer:02d}_r.npy", r_values)
    np.save(save_dir / f"layer_{layer:02d}_predictions.npy", preds_all)

    return mean_test_r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--participant", choices=PARTICIPANTS + ["all"], default="M02")
    parser.add_argument("--model", choices=["llm", "embedder", "all"], default="llm")
    parser.add_argument("--layer", type=str, default="1")
    args = parser.parse_args()

    participants = PARTICIPANTS if args.participant == "all" else [args.participant]
    models = ["llm", "embedder"] if args.model == "all" else [args.model]

    if args.layer == "all":
        layers = LAYERS
    else:
        layers = [int(args.layer)]

    summary = {}

    for participant in participants:
        summary[participant] = {}

        for model_name in models:
            summary[participant][model_name] = {}

            for layer in layers:
                mean_r = run_experiment(participant, model_name, layer)
                summary[participant][model_name][f"layer_{layer:02d}"] = mean_r

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_path = OUT_DIR / "summary_latest.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\nDone.")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
