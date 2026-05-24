from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from src.vem_plots import (
    MODEL_COLORS,
    MODEL_LABELS,
    MODELS,
    PARTICIPANTS,
    prettify_axis,
)
from src.plot_residual_results import collect_targeted as _collect_vp

TARGET_LAYERS = [7, 8, 10, 18, 31, 36]

_RESULTS = Path("/home/scur0417/brainPredicitivitySentenceEmbeddings/results")
VP_DIR   = _RESULTS / "vem_vp"
FIG_DIR  = _RESULTS / "figures"


# Layer-wise curves per participant
def plot_participant_layer_curves(vp, target_layers):
    for participant in PARTICIPANTS:
        fig, ax = plt.subplots(figsize=(7.2, 4.6))

        for model in MODELS:
            ax.plot(
                target_layers,
                vp[participant][model]["mean_by_layer"],
                marker="o",
                markersize=4,
                linewidth=2.2,
                color=MODEL_COLORS[model],
                label=MODEL_LABELS[model],
            )

        ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.4)
        ax.set_xlabel("Layer", fontsize=11)
        ax.set_ylabel("Mean voxelwise R²_unique", fontsize=11)
        ax.set_title(f"Unique contextual R² — {participant}", fontsize=13, pad=10)
        ax.set_xlim(min(target_layers) - 1, max(target_layers) + 1)
        ax.set_xticks(target_layers)
        prettify_axis(ax)
        ax.legend(frameon=False, fontsize=9)

        fig.tight_layout()
        out = FIG_DIR / f"layer_curve_{participant}_vp.png"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {out}")


# Group-average layer curve
def plot_group_layer_curve(vp, target_layers):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    layers_arr = np.array(target_layers)

    for model in MODELS:
        color = MODEL_COLORS[model]
        curves     = np.stack([vp[p][model]["mean_by_layer"] for p in PARTICIPANTS])
        mean_curve = np.nanmean(curves, axis=0)
        sem_curve  = np.nanstd(curves, axis=0, ddof=1) / np.sqrt(len(PARTICIPANTS))

        ax.plot(
            layers_arr, mean_curve,
            marker="o", markersize=4, linewidth=2.4,
            color=color, label=MODEL_LABELS[model],
        )
        ax.fill_between(
            layers_arr,
            mean_curve - sem_curve,
            mean_curve + sem_curve,
            color=color, alpha=0.18, linewidth=0,
        )

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.4)
    ax.set_xlabel("Layer", fontsize=11)
    ax.set_ylabel("Mean voxelwise R²_unique (±1 SE)", fontsize=11)
    ax.set_title("Group-average unique contextual R²", fontsize=13, pad=10)
    ax.set_xlim(min(target_layers) - 1, max(target_layers) + 1)
    ax.set_xticks(target_layers)
    prettify_axis(ax)
    ax.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    out = FIG_DIR / "group_layer_curve_vp.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# Peak R2_unique bar chart
def plot_peak_scores(vp):
    x     = np.arange(len(PARTICIPANTS))
    width = 0.30

    fig, ax = plt.subplots(figsize=(8.0, 4.6))

    for m_idx, model in enumerate(MODELS):
        offset = (m_idx - 0.5) * width
        ax.bar(
            x + offset,
            [vp[p][model]["peak_score"] for p in PARTICIPANTS],
            width,
            label=MODEL_LABELS[model],
            color=MODEL_COLORS[model],
            alpha=0.90,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(PARTICIPANTS)
    ax.set_xlabel("Participant", fontsize=11)
    ax.set_ylabel("Peak mean voxelwise R²_unique", fontsize=11)
    ax.set_title("Peak unique contextual R² per participant", fontsize=13, pad=10)
    prettify_axis(ax)
    ax.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    out = FIG_DIR / "peak_scores_by_participant_vp.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# Best-layer-per-voxel R²_unique bar chart
def plot_best_layer_per_voxel_scores(vp):
    x     = np.arange(len(PARTICIPANTS))
    width = 0.30

    fig, ax = plt.subplots(figsize=(8.0, 4.6))

    for m_idx, model in enumerate(MODELS):
        offset = (m_idx - 0.5) * width
        ax.bar(
            x + offset,
            [vp[p][model]["best_layer_per_voxel_score"] for p in PARTICIPANTS],
            width,
            label=MODEL_LABELS[model],
            color=MODEL_COLORS[model],
            alpha=0.90,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(PARTICIPANTS)
    ax.set_xlabel("Participant", fontsize=11)
    ax.set_ylabel("Mean best-layer-per-voxel R²_unique", fontsize=11)
    ax.set_title("Best-layer-per-voxel unique contextual R²", fontsize=13, pad=10)
    prettify_axis(ax)
    ax.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    out = FIG_DIR / "best_layer_per_voxel_scores_vp.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")

def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading variance partitioning results (true R²_unique)...")
    vp = _collect_vp(VP_DIR, TARGET_LAYERS)

    print("Plotting layer curves per participant...")
    plot_participant_layer_curves(vp, TARGET_LAYERS)

    print("Plotting group-average layer curve...")
    plot_group_layer_curve(vp, TARGET_LAYERS)

    print("Plotting peak scores...")
    plot_peak_scores(vp)

    print("Plotting best-layer-per-voxel scores...")
    plot_best_layer_per_voxel_scores(vp)

    print(f"\nDone. Figures saved to: {FIG_DIR}")


if __name__ == "__main__":
    main()
