import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


VEM_DIR   = Path("/home/scur0417/brainPredicitivitySentenceEmbeddings/results/vem")
FIG_DIR   = Path("/home/scur0417/brainPredicitivitySentenceEmbeddings/results/figures")
TABLE_DIR = Path("/home/scur0417/brainPredicitivitySentenceEmbeddings/results/tables")

PARTICIPANTS = ["M02", "M04", "M07", "M15", "P01"]
MODELS = ["llm", "embedder"]
N_LAYERS = 37
LAYERS = list(range(1, N_LAYERS))

MODEL_LABELS = {
    "llm": "Qwen3-4B",
    "embedder": "Qwen3-Embedding-4B",
}

MODEL_COLORS = {
    "llm": "#7B2CBF",       # purple
    "embedder": "#00B4D8",  # turquoise
}


def prettify_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", alpha=0.25)
    ax.tick_params(axis="both", labelsize=10)


def load_r_values(participant, model):
    layer_rs = []

    for layer in LAYERS:
        path = VEM_DIR / participant / model / f"layer_{layer:02d}_r.npy"

        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

        r = np.load(path)
        layer_rs.append(r)

    return np.stack(layer_rs, axis=0)


def collect_results():
    results = {}

    for participant in PARTICIPANTS:
        results[participant] = {}

        for model in MODELS:
            r_by_layer_voxel = load_r_values(participant, model)
            mean_by_layer = np.nanmean(r_by_layer_voxel, axis=1)

            peak_idx = int(np.nanargmax(mean_by_layer))
            peak_layer = LAYERS[peak_idx]
            peak_score = float(mean_by_layer[peak_idx])

            best_r_per_voxel = np.nanmax(r_by_layer_voxel, axis=0)
            best_layer_per_voxel_score = float(np.nanmean(best_r_per_voxel))

            results[participant][model] = {
                "r_by_layer_voxel": r_by_layer_voxel,
                "mean_by_layer": mean_by_layer,
                "peak_layer": peak_layer,
                "peak_score": peak_score,
                "best_layer_per_voxel_score": best_layer_per_voxel_score,
            }

    return results


def plot_participant_layer_curves(results):
    for participant in PARTICIPANTS:
        fig, ax = plt.subplots(figsize=(7.2, 4.6))

        for model in MODELS:
            y = results[participant][model]["mean_by_layer"]

            ax.plot(
                LAYERS,
                y,
                marker="o",
                markersize=4,
                linewidth=2.2,
                color=MODEL_COLORS[model],
                label=MODEL_LABELS[model],
            )

            peak_layer = results[participant][model]["peak_layer"]
            peak_score = results[participant][model]["peak_score"]

            ax.scatter(
                peak_layer,
                peak_score,
                s=75,
                color=MODEL_COLORS[model],
                edgecolor="black",
                linewidth=0.7,
                zorder=5,
            )

        ax.set_xlabel("Layer", fontsize=11)
        ax.set_ylabel("Mean voxelwise Pearson r", fontsize=11)
        ax.set_title(f"Layer-wise brain predictivity — {participant}", fontsize=13, pad=10)
        ax.set_xlim(min(LAYERS), max(LAYERS))
        prettify_axis(ax)
        ax.legend(frameon=False, fontsize=10)

        fig.tight_layout()
        out = FIG_DIR / f"layer_curve_{participant}.png"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)


def plot_group_layer_curve(results):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))

    for model in MODELS:
        curves = np.stack(
            [results[p][model]["mean_by_layer"] for p in PARTICIPANTS],
            axis=0,
        )

        mean_curve = np.nanmean(curves, axis=0)
        sem_curve = np.nanstd(curves, axis=0, ddof=1) / np.sqrt(len(PARTICIPANTS))

        layers = np.array(LAYERS)

        ax.plot(
            layers,
            mean_curve,
            marker="o",
            markersize=4,
            linewidth=2.4,
            color=MODEL_COLORS[model],
            label=MODEL_LABELS[model],
        )

        ax.fill_between(
            layers,
            mean_curve - sem_curve,
            mean_curve + sem_curve,
            color=MODEL_COLORS[model],
            alpha=0.18,
            linewidth=0,
        )

        peak_idx = int(np.nanargmax(mean_curve))
        peak_layer = LAYERS[peak_idx]
        peak_score = float(mean_curve[peak_idx])

        ax.scatter(
            peak_layer,
            peak_score,
            s=85,
            color=MODEL_COLORS[model],
            edgecolor="black",
            linewidth=0.7,
            zorder=5,
        )

    ax.set_xlabel("Layer", fontsize=11)
    ax.set_ylabel("Mean voxelwise Pearson r", fontsize=11)
    ax.set_title("Group-average layer-wise brain predictivity", fontsize=13, pad=10)
    ax.set_xlim(min(LAYERS), max(LAYERS))
    prettify_axis(ax)
    ax.legend(frameon=False, fontsize=10)

    fig.tight_layout()
    out = FIG_DIR / "group_layer_curve.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_peak_scores(results):
    x = np.arange(len(PARTICIPANTS))
    width = 0.34

    fig, ax = plt.subplots(figsize=(7.2, 4.6))

    llm_scores = [results[p]["llm"]["peak_score"] for p in PARTICIPANTS]
    emb_scores = [results[p]["embedder"]["peak_score"] for p in PARTICIPANTS]

    ax.bar(
        x - width / 2,
        llm_scores,
        width,
        label=MODEL_LABELS["llm"],
        color=MODEL_COLORS["llm"],
        alpha=0.9,
    )
    ax.bar(
        x + width / 2,
        emb_scores,
        width,
        label=MODEL_LABELS["embedder"],
        color=MODEL_COLORS["embedder"],
        alpha=0.9,
    )

    for i, participant in enumerate(PARTICIPANTS):
        ax.text(
            x[i] - width / 2,
            llm_scores[i] + 0.004,
            f"L{results[participant]['llm']['peak_layer']}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
        ax.text(
            x[i] + width / 2,
            emb_scores[i] + 0.004,
            f"L{results[participant]['embedder']['peak_layer']}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(PARTICIPANTS)
    ax.set_xlabel("Participant", fontsize=11)
    ax.set_ylabel("Peak mean voxelwise Pearson r", fontsize=11)
    ax.set_title("Peak brain predictivity per participant", fontsize=13, pad=10)
    prettify_axis(ax)
    ax.legend(frameon=False, fontsize=10)

    fig.tight_layout()
    out = FIG_DIR / "peak_scores_by_participant.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_best_layer_per_voxel_scores(results):
    x = np.arange(len(PARTICIPANTS))
    width = 0.34

    fig, ax = plt.subplots(figsize=(7.2, 4.6))

    llm_scores = [
        results[p]["llm"]["best_layer_per_voxel_score"]
        for p in PARTICIPANTS
    ]
    emb_scores = [
        results[p]["embedder"]["best_layer_per_voxel_score"]
        for p in PARTICIPANTS
    ]

    ax.bar(
        x - width / 2,
        llm_scores,
        width,
        label=MODEL_LABELS["llm"],
        color=MODEL_COLORS["llm"],
        alpha=0.9,
    )
    ax.bar(
        x + width / 2,
        emb_scores,
        width,
        label=MODEL_LABELS["embedder"],
        color=MODEL_COLORS["embedder"],
        alpha=0.9,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(PARTICIPANTS)
    ax.set_xlabel("Participant", fontsize=11)
    ax.set_ylabel("Mean best-layer-per-voxel Pearson r", fontsize=11)
    ax.set_title("Best-layer-per-voxel summary score", fontsize=13, pad=10)
    prettify_axis(ax)
    ax.legend(frameon=False, fontsize=10)

    fig.tight_layout()
    out = FIG_DIR / "best_layer_per_voxel_scores.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_summary_tables(results):
    summary = {}

    rows = [
        "participant,model,peak_layer,peak_score,best_layer_per_voxel_score"
    ]

    peak_layers_for_permutation = {}

    for participant in PARTICIPANTS:
        summary[participant] = {}
        peak_layers_for_permutation[participant] = {}

        for model in MODELS:
            r = results[participant][model]

            summary[participant][model] = {
                "peak_layer": r["peak_layer"],
                "peak_score": r["peak_score"],
                "best_layer_per_voxel_score": r["best_layer_per_voxel_score"],
                "mean_by_layer": r["mean_by_layer"].tolist(),
            }

            peak_layers_for_permutation[participant][model] = r["peak_layer"]

            rows.append(
                f"{participant},{model},{r['peak_layer']},"
                f"{r['peak_score']:.8f},"
                f"{r['best_layer_per_voxel_score']:.8f}"
            )

    with open(TABLE_DIR / "vem_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    with open(TABLE_DIR / "peak_layers_for_permutation.json", "w") as f:
        json.dump(peak_layers_for_permutation, f, indent=2)

    with open(TABLE_DIR / "vem_summary.csv", "w") as f:
        f.write("\n".join(rows))


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    results = collect_results()

    plot_participant_layer_curves(results)
    plot_group_layer_curve(results)
    plot_peak_scores(results)
    plot_best_layer_per_voxel_scores(results)
    save_summary_tables(results)

    print("Done.")
    print(f"Figures saved to: {FIG_DIR}")
    print(f"Tables saved to:  {TABLE_DIR}")


if __name__ == "__main__":
    main()
    