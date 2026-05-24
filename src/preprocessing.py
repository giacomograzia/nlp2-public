import os
import numpy as np
from scipy.io import loadmat
from src.utils import load_participant

# paths to dtaa

RAW_DIR = "/home/scur0416/brainPredicitivitySentenceEmbeddings/data/uncompressed"
OUT_DIR = "/scratch-shared/scur0416/brainPreprocessed"

os.makedirs(OUT_DIR, exist_ok=True)


# main loop
participants = sorted([
    p for p in os.listdir(RAW_DIR)
    if os.path.isdir(os.path.join(RAW_DIR, p))
])

print(f"Found {len(participants)} participant folders: {participants}\n")

succeeded = []
skipped   = []

for p in participants:
    participant_path = os.path.join(RAW_DIR, p)
    out_file         = os.path.join(OUT_DIR, f"{p}.npz")

    # skip if already processed to avoid recomputations
    if os.path.exists(out_file):
        print(f"[SKIP] {p} — already exists at {out_file}")
        skipped.append(p)
        
        

    # check both .mat files are there before attempting to load
    exp2_path = os.path.join(participant_path, "data_384sentences.mat")
    exp3_path = os.path.join(participant_path, "data_243sentences.mat")
    missing   = [f for f in [exp2_path, exp3_path] if not os.path.exists(f)]

    if missing:
        print(f"[SKIP] {p} — missing files: {[os.path.basename(f) for f in missing]}")
        skipped.append(p)
        continue

    # load and save
    try:
        print(f"[PROCESSING] {p} ...", end=" ", flush=True)
        data = load_participant(participant_path, concat=True)

        np.savez(
            out_file,
            exp2_brain    = data["exp2"]["brain"],
            exp3_brain    = data["exp3"]["brain"],
            combined_brain= data["combined"]["brain"],
            exp2_text     = np.array(data["exp2"]["text"]),
            exp3_text     = np.array(data["exp3"]["text"]),
            combined_text = np.array(data["combined"]["text"]),
        )

        print(
            f"done. "
            f"exp2={data['exp2']['brain'].shape}, "
            f"exp3={data['exp3']['brain'].shape}"
        )
        succeeded.append(p)

    except Exception as e:
        print(f"\n[ERROR] {p} failed: {e}")
        skipped.append(p)

# summary
print(f"\n{'─'*50}")
print(f"Processed : {len(succeeded)} participants → {OUT_DIR}")
print(f"Skipped   : {len(skipped)} -> {skipped}")