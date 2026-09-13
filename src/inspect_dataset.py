from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = (
    PROJECT_ROOT
    / "ASVspoof2019"
    / "LA"
    / "LA"
)

PROTOCOL_DIR = (
    DATA_ROOT
    / "ASVspoof2019_LA_cm_protocols"
)


SPLITS = {
    "train": {
        "audio_dir": DATA_ROOT / "ASVspoof2019_LA_train" / "flac",
        "protocol": PROTOCOL_DIR / "ASVspoof2019.LA.cm.train.trn.txt",
    },
    "dev": {
        "audio_dir": DATA_ROOT / "ASVspoof2019_LA_dev" / "flac",
        "protocol": PROTOCOL_DIR / "ASVspoof2019.LA.cm.dev.trl.txt",
    },
    "eval": {
        "audio_dir": DATA_ROOT / "ASVspoof2019_LA_eval" / "flac",
        "protocol": PROTOCOL_DIR / "ASVspoof2019.LA.cm.eval.trl.txt",
    },
}


print("=" * 70)
print("ASVSPOOF 2019 LA DATASET INSPECTION")
print("=" * 70)

print("\nDataset root:")
print(DATA_ROOT)

print("\nProtocol directory:")
print(PROTOCOL_DIR)


for split, info in SPLITS.items():

    print("\n" + "=" * 70)
    print(split.upper())
    print("=" * 70)

    audio_dir = info["audio_dir"]
    protocol_file = info["protocol"]

    print("\nAudio directory:")
    print(audio_dir)

    print("Exists:", audio_dir.exists())

    if audio_dir.exists():
        flac_files = list(audio_dir.glob("*.flac"))
        print("FLAC files:", len(flac_files))
    else:
        print("FLAC files: 0")

    print("\nProtocol:")
    print(protocol_file)

    print("Exists:", protocol_file.exists())

    if not protocol_file.exists():
        continue

    with open(
        protocol_file,
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as f:
        lines = [
            line.strip()
            for line in f
            if line.strip()
        ]

    print("Protocol rows:", len(lines))

    print("\nFirst 3 rows:")

    for line in lines[:3]:
        print(" ", line)

    print("\nLast 3 rows:")

    for line in lines[-3:]:
        print(" ", line)


print("\n" + "=" * 70)
print("INSPECTION SELESAI")
print("=" * 70)