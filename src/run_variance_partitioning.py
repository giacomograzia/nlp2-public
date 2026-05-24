import argparse
import json
from pathlib import Path

import numpy as np
from himalaya.ridge import GroupRidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from src.vem import PARTICIPANTS, voxelwise_pearsonr
from src.run_residual_vem import (
    TARGET_LAYERS,
    MODELS,
    BRAIN_DIR,
    MODEL_DIRS,
    load_layer0_meanpool,
)

VP_OUT_DIR = Path("/home/scur0417/brainPredicitivitySentenceEmbeddings/results/vem_vp")


# metrics

def voxelwise_r2(y_pred, y_true):
    """
    Cross-validated R2 
    per voxel. Can be negative.
    """
    ss_res = ((y_true - y_pred) ** 2).sum(axis=0)
    ss_tot = ((y_true - y_true.mean(axis=0)) ** 2).sum(axis=0)
    return (1.0 - ss_res / (ss_tot + 1e-12)).astype(np.float32)

# encoders

def _encode_group(feature_arrays, brain_responses, n_splits=5):
    """
    GroupRidgeCV (banded ridge) on one or more feature spaces, following
    Nunez-Elizalde et al. (2019) and Schultheiß et al. (2025).

    Accepts feature_arrays as a list of 2D arrays, one per group.
      [x_lex]: R2_lex  (single group, lexical baseline)
      [x_lex, x_ctx]: R2_joint (two groups, banded ridge assigns separate alpha)

    Using the same estimator for both ensures R2_unique = R2_joint - R2_lex
    cleanly attributes the gap to x_ctx alone (no estimator confound).
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    n_stimuli, n_voxels = brain_responses.shape
    preds_all = np.empty((n_stimuli, n_voxels), dtype=np.float32)

    scalers = [StandardScaler(with_mean=True, with_std=False) for _ in feature_arrays]

    for i, (train_idx, test_idx) in enumerate(kf.split(feature_arrays[0])):
        print(f"    Fold {i + 1}/{n_splits}")

        X_train = [s.fit_transform(x[train_idx]) for s, x in zip(scalers, feature_arrays)]
        X_test  = [s.transform(x[test_idx])      for s, x in zip(scalers, feature_arrays)]

        model = GroupRidgeCV(groups="input", cv=5, random_state=42)
        model.fit(X_train, brain_responses[train_idx])
        preds_all[test_idx] = model.predict(X_test).astype(np.float32)

    r  = voxelwise_pearsonr(preds_all, brain_responses)
    r2 = voxelwise_r2(preds_all, brain_responses)
    return r, r2


# per-layer variance partitioning
def run_vp_layer(participant, model_name, layer, x_lex, brain_responses):
    print("=" * 70)
    print(f"Participant: {participant}  |  Model: {model_name}  |  Layer: {layer:02d}")
    print("=" * 70)

    x_ctx = np.load(MODEL_DIRS[model_name] / f"layer_{layer:02d}.npy").astype(np.float32)

    print(f"  x_lex:   {x_lex.shape}")
    print(f"  x_ctx:   {x_ctx.shape}")

    # R2_lex — encode lexical baseline alone (GroupRidgeCV, single group)
    print("  Encoding x_lex (GroupRidgeCV — single group)...")
    r_lex, r2_lex = _encode_group([x_lex], brain_responses)
    print(f"  Mean r_lex:  {float(np.nanmean(r_lex)):.5f}  |  Mean R2_lex: {float(np.nanmean(r2_lex)):.5f}")

    # R2_joint — banded ridge on [x_lex, x_ctx]
    print("  Encoding [x_lex, x_ctx] (GroupRidgeCV — banded ridge, two groups)...")
    _, r2_joint = _encode_group([x_lex, x_ctx], brain_responses)
    print(f"  Mean R2_joint: {float(np.nanmean(r2_joint)):.5f}")

    # Unique contextual contribution
    r2_unique      = r2_joint - r2_lex
    mean_r2_unique = float(np.nanmean(r2_unique))
    print(f"  Mean R2_unique: {mean_r2_unique:.5f}")

    save_dir = VP_OUT_DIR / participant / model_name
    save_dir.mkdir(parents=True, exist_ok=True)

    np.save(save_dir / f"layer_{layer:02d}_r_lex.npy",   r_lex)
    np.save(save_dir / f"layer_{layer:02d}_r2_lex.npy",  r2_lex)
    np.save(save_dir / f"layer_{layer:02d}_r2_joint.npy",r2_joint)
    # _r.npy stores R2_unique for compatibility with collect_targeted loader
    np.save(save_dir / f"layer_{layer:02d}_r.npy",       r2_unique)

    return float(np.nanmean(r2_lex)), float(np.nanmean(r2_joint)), mean_r2_unique


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--participant", choices=PARTICIPANTS + ["all"], default="all")
    parser.add_argument("--model",       choices=MODELS + ["all"],       default="all")
    parser.add_argument(
        "--layer",
        default="all",
        help="Single int or 'all' (runs TARGET_LAYERS: 7 8 10 18 31 36)",
    )
    args = parser.parse_args()

    participants = PARTICIPANTS if args.participant == "all" else [args.participant]
    models       = MODELS       if args.model       == "all" else [args.model]
    layers       = TARGET_LAYERS if args.layer == "all" else [int(args.layer)]

    summary = {m: {} for m in MODELS}

    for model_name in models:
        for participant in participants:
            print(f"\n{'#' * 70}")
            print(f"# {model_name} / {participant}")
            print(f"{'#' * 70}")

            brain_responses = (
                np.load(BRAIN_DIR / f"{participant}.npz")["combined_brain"]
                .astype(np.float32)
            )
            x_lex = load_layer0_meanpool(model_name)

            assert brain_responses.shape[0] == x_lex.shape[0] == 168

            if participant not in summary[model_name]:
                summary[model_name][participant] = {}

            for layer in layers:
                _, _, mean_r2_unique = run_vp_layer(
                    participant, model_name, layer, x_lex, brain_responses
                )
                summary[model_name][participant][f"layer_{layer:02d}"] = mean_r2_unique

    VP_OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = VP_OUT_DIR / "summary_vp.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nDone. Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
