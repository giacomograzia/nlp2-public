import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from src.vem_plots import (
    MODEL_COLORS,
    MODEL_LABELS,
    MODELS,
    PARTICIPANTS,
    collect_results,
    prettify_axis,
    FIG_DIR,
)


def plot_peak_comparison(results):
    x      = np.arange(len(PARTICIPANTS))
    width  = 0.18
    offsets = [-1.5, -0.5, 0.5, 1.5]

    fig, ax = plt.subplots(figsize=(10, 5))

    for m_idx, model in enumerate(MODELS):
        color = MODEL_COLORS[model]
        label = MODEL_LABELS[model]

        peak_scores = [results[p][model]["peak_score"]               for p in PARTICIPANTS]
        blpv_scores = [results[p][model]["best_layer_per_voxel_score"] for p in PARTICIPANTS]

        o_peak, o_blpv = offsets[m_idx * 2], offsets[m_idx * 2 + 1]

        # solid bar
        ax.bar(
            x + o_peak * width, peak_scores,
            width, color=color, alpha=0.90,
            label=f"{label} — peak layer",
        )
        # hatched bar, best-layer-per-voxel
        ax.bar(
            x + o_blpv * width, blpv_scores,
            width, color=color, alpha=0.45,
            hatch="///", edgecolor=color,
            label=f"{label} — best layer per voxel",
        )


    ax.set_xticks(x)
    ax.set_xticklabels(PARTICIPANTS, fontsize=11)
    ax.set_xlabel("Participant", fontsize=11)
    ax.set_ylabel("Mean voxelwise Pearson r", fontsize=11)
    ax.set_title("Peak layer score vs. best-layer-per-voxel score", fontsize=13, pad=10)
    prettify_axis(ax)

    handles = []
    for model in MODELS:
        color = MODEL_COLORS[model]
        label = MODEL_LABELS[model]
        handles.append(mpatches.Patch(color=color, alpha=0.90,
                                      label=f"{label} — peak layer"))
        handles.append(mpatches.Patch(color=color, alpha=0.45, hatch="///",
                                      label=f"{label} — best layer per voxel"))
    ax.legend(handles=handles, frameon=False, fontsize=9, ncol=2)

    fig.tight_layout()
    out = FIG_DIR / "peak_vs_best_layer_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    results = collect_results()
    plot_peak_comparison(results)


if __name__ == "__main__":
    main()
