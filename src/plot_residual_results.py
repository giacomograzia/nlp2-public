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

TARGET_LAYERS = [7, 8, 10, 18, 31, 36]

_RESULTS         = Path("/home/scur0417/brainPredicitivitySentenceEmbeddings/results")
VEM_DIR          = _RESULTS / "vem"
RESIDUAL_VEM_DIR = _RESULTS / "vem_residual"
FIG_DIR          = _RESULTS / "figures"

_ORIG_KW     = {"linestyle": "-",  "marker": "o", "alpha": 1.00}
_RESIDUAL_KW = {"linestyle": "--", "marker": "s", "alpha": 0.80}


# Data loading
def _load_targeted(base_dir, participant, model, layers):
    layer_rs = []
    for layer in layers:
        path = base_dir / participant / model / f"layer_{layer:02d}_r.npy"
        layer_rs.append(np.load(path))
    return np.stack(layer_rs, axis=0)  # (n_target_layers, n_voxels)


def collect_targeted(base_dir, layers):
    results = {}
    for participant in PARTICIPANTS:
        results[participant] = {}
        for model in MODELS:
            r_by_layer_voxel = _load_targeted(base_dir, participant, model, layers)
            mean_by_layer = np.nanmean(r_by_layer_voxel, axis=1)
            peak_idx = int(np.nanargmax(mean_by_layer))
            results[participant][model] = {
                "r_by_layer_voxel": r_by_layer_voxel,
                "mean_by_layer": mean_by_layer,
                "peak_layer": layers[peak_idx],
                "peak_score": float(mean_by_layer[peak_idx]),
                "best_layer_per_voxel_score": float(
                    np.nanmean(np.nanmax(r_by_layer_voxel, axis=0))
                ),
            }
    return results


# Layer-wise curves (per participant)
def plot_participant_layer_curves(orig_results, res_results, target_layers):
    for participant in PARTICIPANTS:
        fig, ax = plt.subplots(figsize=(7.2, 4.6))

        for model in MODELS:
            color = MODEL_COLORS[model]
            label = MODEL_LABELS[model]

            ax.plot(
                target_layers,
                orig_results[participant][model]["mean_by_layer"],
                **_ORIG_KW,
                markersize=4,
                linewidth=2.2,
                color=color,
                label=f"{label} (original)",
            )
            ax.plot(
                target_layers,
                res_results[participant][model]["mean_by_layer"],
                **_RESIDUAL_KW,
                markersize=4,
                linewidth=2.2,
                color=color,
                label=f"{label} (residual)",
            )

        ax.set_xlabel("Layer", fontsize=11)
        ax.set_ylabel("Mean voxelwise Pearson r", fontsize=11)
        ax.set_title(f"Layer-wise brain predictivity — {participant}", fontsize=13, pad=10)
        ax.set_xlim(min(target_layers) - 1, max(target_layers) + 1)
        ax.set_xticks(target_layers)
        prettify_axis(ax)
        ax.legend(frameon=False, fontsize=9)

        fig.tight_layout()
        out = FIG_DIR / f"layer_curve_{participant}_residual.png"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {out}")


# Group-average layer curve
def plot_group_layer_curve(orig_results, res_results, target_layers):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    layers_arr = np.array(target_layers)

    for model in MODELS:
        color = MODEL_COLORS[model]
        label = MODEL_LABELS[model]

        for results, style_kw, suffix in [
            (orig_results, _ORIG_KW, "original"),
            (res_results, _RESIDUAL_KW, "residual"),
        ]:
            curves = np.stack(
                [results[p][model]["mean_by_layer"] for p in PARTICIPANTS], axis=0
            )
            mean_curve = np.nanmean(curves, axis=0)
            sem_curve = np.nanstd(curves, axis=0, ddof=1) / np.sqrt(len(PARTICIPANTS))

            ax.plot(
                layers_arr,
                mean_curve,
                **style_kw,
                markersize=4,
                linewidth=2.4,
                color=color,
                label=f"{label} ({suffix})",
            )
            ax.fill_between(
                layers_arr,
                mean_curve - sem_curve,
                mean_curve + sem_curve,
                color=color,
                alpha=0.10,
                linewidth=0,
            )

            peak_idx = int(np.nanargmax(mean_curve))
            ax.scatter(
                target_layers[peak_idx],
                float(mean_curve[peak_idx]),
                s=85,
                color=color,
                edgecolor="black",
                linewidth=0.7,
                zorder=5,
            )

    ax.set_xlabel("Layer", fontsize=11)
    ax.set_ylabel("Mean voxelwise Pearson r", fontsize=11)
    ax.set_title("Group-average layer-wise brain predictivity", fontsize=13, pad=10)
    ax.set_xlim(min(target_layers) - 1, max(target_layers) + 1)
    ax.set_xticks(target_layers)
    prettify_axis(ax)
    ax.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    out = FIG_DIR / "group_layer_curve_residual.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# Peak brain predictivity per participant (bar chart)
def plot_peak_scores(orig_results, res_results):
    x = np.arange(len(PARTICIPANTS))
    width = 0.20

    fig, ax = plt.subplots(figsize=(8.0, 4.6))

    for model, orig_off, res_off in [("llm", -1.5, -0.5), ("embedder", 0.5, 1.5)]:
        color = MODEL_COLORS[model]
        label = MODEL_LABELS[model]
        orig_scores = [orig_results[p][model]["peak_score"] for p in PARTICIPANTS]
        res_scores  = [res_results[p][model]["peak_score"]  for p in PARTICIPANTS]

        ax.bar(
            x + orig_off * width, orig_scores, width,
            label=f"{label} (original)", color=color, alpha=0.9,
        )
        ax.bar(
            x + res_off * width, res_scores, width,
            label=f"{label} (residual)", color=color, alpha=0.5, hatch="///",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(PARTICIPANTS)
    ax.set_xlabel("Participant", fontsize=11)
    ax.set_ylabel("Peak mean voxelwise Pearson r", fontsize=11)
    ax.set_title("Peak brain predictivity per participant", fontsize=13, pad=10)
    prettify_axis(ax)
    ax.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    out = FIG_DIR / "peak_scores_by_participant_residual.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# Best-layer-per-voxel summary score (bar chart)
def plot_best_layer_per_voxel_scores(orig_results, res_results):
    x = np.arange(len(PARTICIPANTS))
    width = 0.20

    fig, ax = plt.subplots(figsize=(8.0, 4.6))

    for model, orig_off, res_off in [("llm", -1.5, -0.5), ("embedder", 0.5, 1.5)]:
        color = MODEL_COLORS[model]
        label = MODEL_LABELS[model]
        orig_scores = [orig_results[p][model]["best_layer_per_voxel_score"] for p in PARTICIPANTS]
        res_scores  = [res_results[p][model]["best_layer_per_voxel_score"]  for p in PARTICIPANTS]

        ax.bar(
            x + orig_off * width, orig_scores, width,
            label=f"{label} (original)", color=color, alpha=0.9,
        )
        ax.bar(
            x + res_off * width, res_scores, width,
            label=f"{label} (residual)", color=color, alpha=0.5, hatch="///",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(PARTICIPANTS)
    ax.set_xlabel("Participant", fontsize=11)
    ax.set_ylabel("Mean best-layer-per-voxel Pearson r", fontsize=11)
    ax.set_title("Best-layer-per-voxel summary score", fontsize=13, pad=10)
    prettify_axis(ax)
    ax.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    out = FIG_DIR / "best_layer_per_voxel_scores_residual.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading original VEM results for target layers...")
    orig_results = collect_targeted(VEM_DIR, TARGET_LAYERS)

    print("Loading residual VEM results...")
    res_results = collect_targeted(RESIDUAL_VEM_DIR, TARGET_LAYERS)

    print("\nPlotting layer curves per participant...")
    plot_participant_layer_curves(orig_results, res_results, TARGET_LAYERS)

    print("Plotting group-average layer curve...")
    plot_group_layer_curve(orig_results, res_results, TARGET_LAYERS)

    print("Plotting peak scores...")
    plot_peak_scores(orig_results, res_results)

    print("Plotting best-layer-per-voxel scores...")
    plot_best_layer_per_voxel_scores(orig_results, res_results)

    print(f"\nDone. Figures saved to: {FIG_DIR}")


if __name__ == "__main__":
    main()
