from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# CONFIGURATION
# ============================================================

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

OUTPUT_DIR = PROJECT_ROOT / "dataset"

RANDOM_STATE = 42

TARGET_SIZES = {
    "train": 1000,
    "dev": 1000,
    "eval": 2000,
}


# ============================================================
# PATHS
# ============================================================

SPLITS = {
    "train": {
        "audio_dir": DATA_ROOT / "ASVspoof2019_LA_train" / "flac",
        "protocol": (
            PROTOCOL_DIR
            / "ASVspoof2019.LA.cm.train.trn.txt"
        ),
    },
    "dev": {
        "audio_dir": DATA_ROOT / "ASVspoof2019_LA_dev" / "flac",
        "protocol": (
            PROTOCOL_DIR
            / "ASVspoof2019.LA.cm.dev.trl.txt"
        ),
    },
    "eval": {
        "audio_dir": DATA_ROOT / "ASVspoof2019_LA_eval" / "flac",
        "protocol": (
            PROTOCOL_DIR
            / "ASVspoof2019.LA.cm.eval.trl.txt"
        ),
    },
}


# ============================================================
# READ PROTOCOL
# ============================================================

def read_protocol(protocol_file, audio_dir):

    rows = []

    with open(
        protocol_file,
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            parts = line.split()

            if len(parts) != 5:
                print(
                    "WARNING: format tidak sesuai:",
                    line
                )
                continue

            speaker_id = parts[0]
            file_id = parts[1]
            system_id = parts[3]
            label = parts[4]

            audio_path = audio_dir / f"{file_id}.flac"

            rows.append({
                "file_id": file_id,
                "speaker_id": speaker_id,
                "file_path": str(audio_path),
                "label": label,
                "attack": system_id,
            })

    return pd.DataFrame(rows)


# ============================================================
# CHECK DATA
# ============================================================

def inspect_dataframe(df, split):

    print("\n" + "=" * 70)
    print(f"{split.upper()} - PROTOCOL DATA")
    print("=" * 70)

    print("Total protocol rows:", len(df))

    print("\nLabel distribution:")

    print(
        df["label"]
        .value_counts()
        .to_string()
    )

    missing = ~df["file_path"].map(
        lambda x: Path(x).exists()
    )

    print("\nMissing audio:", missing.sum())

    if missing.sum() > 0:

        print(
            "WARNING:",
            missing.sum(),
            "file dari protocol tidak ditemukan."
        )

    return df.loc[~missing].copy()


# ============================================================
# STRATIFIED SAMPLE
# ============================================================

def stratified_sample(df, target_size, split):

    if target_size >= len(df):

        print(
            f"\n{split}: target {target_size} >= "
            f"data tersedia {len(df)}."
        )

        return df.copy()

    sampled, _ = train_test_split(
        df,
        train_size=target_size,
        stratify=df["label"],
        random_state=RANDOM_STATE,
    )

    return sampled.reset_index(drop=True)


# ============================================================
# SAVE
# ============================================================

def save_dataset(df, split):

    output_file = OUTPUT_DIR / f"{split}.csv"

    df.to_csv(
        output_file,
        index=False,
        encoding="utf-8"
    )

    print("\nSaved:")
    print(output_file)

    print("\nJumlah:", len(df))

    print("\nLabel distribution:")

    print(
        df["label"]
        .value_counts()
        .to_string()
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("ASVSPOOF 2019 LA DATASET PREPARATION")
    print("=" * 70)

    print("\nProject root:")
    print(PROJECT_ROOT)

    print("\nDataset root:")
    print(DATA_ROOT)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for split, info in SPLITS.items():

        print("\n" + "#" * 70)
        print(f"# PROCESSING {split.upper()}")
        print("#" * 70)

        protocol_file = info["protocol"]
        audio_dir = info["audio_dir"]

        if not protocol_file.exists():
            raise FileNotFoundError(
                f"Protocol tidak ditemukan:\n"
                f"{protocol_file}"
            )

        if not audio_dir.exists():
            raise FileNotFoundError(
                f"Audio directory tidak ditemukan:\n"
                f"{audio_dir}"
            )

        df = read_protocol(
            protocol_file,
            audio_dir
        )

        df = inspect_dataframe(
            df,
            split
        )

        target_size = TARGET_SIZES[split]

        sampled = stratified_sample(
            df,
            target_size,
            split
        )

        save_dataset(
            sampled,
            split
        )

    print("\n" + "=" * 70)
    print("DATASET PREPARATION SELESAI")
    print("=" * 70)

    print("\nOutput:")

    for split in SPLITS:
        print(
            f"  {OUTPUT_DIR / f'{split}.csv'}"
        )


if __name__ == "__main__":
    main()