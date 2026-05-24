from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from src.vem_plots import MODEL_COLORS, MODEL_LABELS, MODELS, PARTICIPANTS, prettify_axis

RESULTS = Path("/home/scur0417/brainPredicitivitySentenceEmbeddings/results")
VEM_DIR = RESULTS / "vem"
FIG_DIR = RESULTS / "figures"

LAYERS = list(range(1, 37))


def load_preferred_layers(model):
    """Return array of shape (n_participants, n_voxels) with preferred layer index (1-based)."""
    per_participant = []
    for p in PARTICIPANTS:
        r_by_layer = np.stack([
            np.load(VEM_DIR / p / model / f"layer_{l:02d}_r.npy")
            for l in LAYERS
        ])  # (36, n_voxels)
        best_layer_idx = np.argmax(r_by_layer, axis=0)  # (n_voxels,)
        preferred_layers = np.array(LAYERS)[best_layer_idx]  # (n_voxels,) with 1-based layer numbers
        per_participant.append(preferred_layers)
    return np.concatenate(per_participant)  # pool across participants


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)

    for ax, model in zip(axes, MODELS):
        color = MODEL_COLORS[model]
        label = MODEL_LABELS[model]

        preferred = load_preferred_layers(model)

        counts = np.array([np.sum(preferred == l) for l in LAYERS], dtype=float)
        pct    = counts / counts.sum() * 100

        ax.bar(LAYERS, pct, color=color, alpha=0.85, width=0.8)

        ax.axhline(100 / len(LAYERS), color="black", linewidth=1.0,
                   linestyle="--", label="Uniform (1/36)")

        ax.set_xlabel("Layer", fontsize=11)
        ax.set_ylabel("Voxels with preferred layer (%)", fontsize=11)
        ax.set_title(label, fontsize=13)
        ax.set_xlim(0.5, 36.5)
        ax.set_xticks([1, 6, 12, 18, 24, 30, 36])
        prettify_axis(ax)
        ax.legend(frameon=False, fontsize=9)

    fig.suptitle("Distribution of preferred layers across voxels (pooled across participants)",
                 fontsize=13, y=1.01)
    fig.tight_layout()
    out = FIG_DIR / "layer_preference_distribution.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
