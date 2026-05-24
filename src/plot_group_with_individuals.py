import numpy as np
import matplotlib.pyplot as plt

from src.vem_plots import (
    MODEL_COLORS,
    MODEL_LABELS,
    MODELS,
    LAYERS,
    PARTICIPANTS,
    collect_results,
    prettify_axis,
    FIG_DIR,
)

Y_MIN, Y_MAX = 0.08, 0.36 
INDIVIDUAL_COLOR = "#999999"
MIN_LABEL_GAP = 0.012


def _spread_labels(y_positions, min_gap):
    order = np.argsort(y_positions)
    pos   = y_positions[order].copy()
    for _ in range(200):
        moved = False
        for i in range(1, len(pos)):
            if pos[i] - pos[i - 1] < min_gap:
                mid = (pos[i] + pos[i - 1]) / 2
                pos[i - 1] = mid - min_gap / 2
                pos[i]     = mid + min_gap / 2
                moved = True
        if not moved:
            break
    result = np.empty_like(y_positions)
    result[order] = pos
    return result


def plot_group_with_individuals(results):
    layers = np.array(LAYERS)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    for ax, model in zip(axes, MODELS):
        color = MODEL_COLORS[model]

        curves = np.stack(
            [results[p][model]["mean_by_layer"] for p in PARTICIPANTS], axis=0
        )

        raw_y = np.array([results[p][model]["mean_by_layer"][-1] for p in PARTICIPANTS])
        label_y = _spread_labels(raw_y, MIN_LABEL_GAP)

        for p, ly in zip(PARTICIPANTS, label_y):
            y = results[p][model]["mean_by_layer"]
            ax.plot(
                layers, y,
                linestyle="--",
                linewidth=0.9,
                color=INDIVIDUAL_COLOR,
                alpha=0.55,
                zorder=2,
            )
            ax.annotate(
                p,
                xy=(layers[-1], y[-1]),
                xytext=(layers[-1] + 0.4, ly),
                textcoords="data",
                va="center",
                ha="left",
                fontsize=7.5,
                color=INDIVIDUAL_COLOR,
                clip_on=False,
                arrowprops=dict(
                    arrowstyle="-",
                    color=INDIVIDUAL_COLOR,
                    lw=0.5,
                    shrinkA=0,
                    shrinkB=2,
                ),
            )

        mean_curve = np.nanmean(curves, axis=0)
        sem_curve  = np.nanstd(curves, axis=0, ddof=1) / np.sqrt(len(PARTICIPANTS))

        ax.plot(
            layers, mean_curve,
            linestyle="-",
            linewidth=2.6,
            color=color,
            zorder=5,
        )
        ax.fill_between(
            layers,
            mean_curve - sem_curve,
            mean_curve + sem_curve,
            color=color, alpha=0.18, linewidth=0,
            zorder=4,
        )

        ax.text(
            0.5, 0.97,
            "— Group mean (±1 SE)",
            transform=ax.transAxes,
            va="top",
            ha="center",
            fontsize=8.5,
            color=color,
        )

        for y_ref in (0.15, 0.33):
            ax.axhline(y_ref, color="#1a6b2e", linewidth=0.8, linestyle=":",
                       zorder=1, alpha=0.8)

        ax.set_xlabel("Layer", fontsize=11)
        ax.set_ylabel("Mean voxelwise Pearson r", fontsize=11)
        ax.set_title(MODEL_LABELS[model], fontsize=13)
        ax.set_xlim(min(LAYERS), max(LAYERS) + 3)  
        ax.set_ylim(Y_MIN, Y_MAX)
        prettify_axis(ax)

    axes[1].set_ylabel("")

    fig.suptitle(
        "Layer-wise brain predictivity — individual participants and group average",
        fontsize=13,
    )
    fig.tight_layout()
    out = FIG_DIR / "group_layer_curve_with_individuals.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    results = collect_results()
    plot_group_with_individuals(results)


if __name__ == "__main__":
    main()
