import os
import numpy as np
from scipy.io import loadmat


def load_participant(
    participant_path,
    roi="languageLH",
    concat=False,
    dtype=np.float32,
):
    """
    Load fMRI data for one participant (Exp 2 + Exp 3),
    extract LH (or chosen ROI) voxel responses at passage level,
    and reconstruct passage texts.

    Returns:
        {
          "exp2": {"brain": (96, V), "text": list[str]},
          "exp3": {"brain": (72, V), "text": list[str]},
          "combined": {"brain": (168, V), "text": list[str]}  # if concat=True
        }
    """

    def load_experiment(mat_path):
        data = loadmat(mat_path, simplify_cells=True)

        # 1) extract ROI column indexes
        atlases = data["meta"]["atlases"]
        target_index = np.where(atlases == roi)[0].item()

        roi_columns = data["meta"]["roiColumns"][target_index]
        column_indexes = np.concatenate([arr - 1 for arr in roi_columns], axis=0)

        # 2) extract brain responses (passage-level)
        brain = data["examples_passages"][:, column_indexes].astype(dtype)

        # 3) reconstruct passages (no separation like shown in experiment)
        sentences = data["keySentences"]
        labels = data["labelsPassageForEachSentence"]

        n_passages = brain.shape[0]
        passages = []

        for p in range(1, n_passages + 1):  # "fix" MATLAB indexing (1-based)
            passage_text = " ".join(sentences[labels == p])
            passages.append(passage_text)

        # ensure each brain measurements is paired with one sentence (and other way arounf)
        assert brain.shape[0] == len(passages), "Mismatch brain/text alignment"
        assert not np.isnan(brain).any(), "NaNs found in brain data"

        return brain, passages

    # load experiments 1 and 2
    exp2_path = os.path.join(participant_path, "data_384sentences.mat")
    exp3_path = os.path.join(participant_path, "data_243sentences.mat")

    exp2_brain, exp2_text = load_experiment(exp2_path)
    exp3_brain, exp3_text = load_experiment(exp3_path)

    # check voxel consistency across experimnts
    assert exp2_brain.shape[1] == exp3_brain.shape[1], "Voxel mismatch between experiments"

    output = {
        "exp2": {"brain": exp2_brain, "text": exp2_text},
        "exp3": {"brain": exp3_brain, "text": exp3_text},
    }

    # concatenation if toggled by user
    if concat:
        combined_brain = np.concatenate([exp2_brain, exp3_brain], axis=0)
        combined_text = exp2_text + exp3_text

        output["combined"] = {
            "brain": combined_brain,
            "text": combined_text,
        }

    return output