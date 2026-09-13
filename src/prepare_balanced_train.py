from pathlib import Path

import pandas as pd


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

TRAIN_AUDIO_DIR = (
    DATA_ROOT
    / "ASVspoof2019_LA_train"
    / "flac"
)

TRAIN_PROTOCOL = (
    PROTOCOL_DIR
    / "ASVspoof2019.LA.cm.train.trn.txt"
)

OUTPUT_DIR = PROJECT_ROOT / "dataset"

OUTPUT_FILE = (
    OUTPUT_DIR
    / "train_balanced.csv"
)

NUM_BONAFIDE = 500
NUM_SPOOF = 500

RANDOM_STATE = 42


# ============================================================
# READ TRAIN PROTOCOL
# ============================================================

def read_train_protocol(protocol_file, audio_dir):

    rows = []

    print("\nReading TRAIN protocol:")
    print(protocol_file)

    with open(
        protocol_file,
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as f:

        for line_number, line in enumerate(f, start=1):

            line = line.strip()

            if not line:
                continue

            parts = line.split()

            if len(parts) != 5:

                print(
                    "WARNING: format tidak sesuai "
                    f"pada line {line_number}:"
                )

                print(line)

                continue

            speaker_id = parts[0]
            file_id = parts[1]
            system_id = parts[3]
            label = parts[4]

            audio_path = (
                audio_dir
                / f"{file_id}.flac"
            )

            rows.append({
                "file_id": file_id,
                "speaker_id": speaker_id,
                "file_path": str(audio_path),
                "label": label,
                "attack": system_id,
            })

    return pd.DataFrame(rows)


# ============================================================
# INSPECT TRAIN PROTOCOL
# ============================================================

def inspect_dataset(df):

    print("\n" + "=" * 70)
    print("TRAIN - FULL PROTOCOL")
    print("=" * 70)

    print(
        f"\nTotal protocol rows: {len(df)}"
    )

    print("\nLabel distribution:")

    print(
        df["label"]
        .value_counts()
        .to_string()
    )

    # --------------------------------------------------------
    # CHECK DUPLICATE FILE IDs
    # --------------------------------------------------------

    duplicate_count = (
        df["file_id"]
        .duplicated()
        .sum()
    )

    print(
        f"\nDuplicate file_id: {duplicate_count}"
    )

    # --------------------------------------------------------
    # CHECK MISSING AUDIO
    # --------------------------------------------------------

    print("\nChecking audio files...")

    missing = ~df["file_path"].map(
        lambda x: Path(x).exists()
    )

    missing_count = missing.sum()

    print(
        f"Missing audio: {missing_count}"
    )

    if missing_count > 0:

        print(
            "\nWARNING:"
        )

        print(
            f"{missing_count} file dari protocol "
            "tidak ditemukan."
        )

        print(
            "File tersebut akan dikeluarkan "
            "sebelum sampling."
        )

    # Keep only files that actually exist
    df = df.loc[~missing].copy()

    print(
        f"\nData tersedia setelah "
        f"missing-file check: {len(df)}"
    )

    return df.reset_index(drop=True)


# ============================================================
# CREATE BALANCED TRAIN DATASET
# ============================================================

def create_balanced_dataset(df):

    print("\n" + "=" * 70)
    print("CREATE BALANCED TRAIN DATASET")
    print("=" * 70)

    # --------------------------------------------------------
    # SEPARATE LABELS
    # --------------------------------------------------------

    bonafide_df = df[
        df["label"] == "bonafide"
    ].copy()

    spoof_df = df[
        df["label"] == "spoof"
    ].copy()

    print(
        f"\nBonafide available: "
        f"{len(bonafide_df)}"
    )

    print(
        f"Spoof available   : "
        f"{len(spoof_df)}"
    )

    # --------------------------------------------------------
    # CHECK AVAILABILITY
    # --------------------------------------------------------

    if len(bonafide_df) < NUM_BONAFIDE:

        raise ValueError(
            "\nJumlah bonafide tidak mencukupi.\n"
            f"Tersedia : {len(bonafide_df)}\n"
            f"Dibutuhkan: {NUM_BONAFIDE}"
        )

    if len(spoof_df) < NUM_SPOOF:

        raise ValueError(
            "\nJumlah spoof tidak mencukupi.\n"
            f"Tersedia : {len(spoof_df)}\n"
            f"Dibutuhkan: {NUM_SPOOF}"
        )

    # --------------------------------------------------------
    # RANDOM SAMPLE
    # --------------------------------------------------------

    print(
        f"\nSampling {NUM_BONAFIDE} bonafide..."
    )

    selected_bonafide = bonafide_df.sample(
        n=NUM_BONAFIDE,
        random_state=RANDOM_STATE
    )

    print(
        f"Sampling {NUM_SPOOF} spoof..."
    )

    selected_spoof = spoof_df.sample(
        n=NUM_SPOOF,
        random_state=RANDOM_STATE
    )

    # --------------------------------------------------------
    # COMBINE
    # --------------------------------------------------------

    balanced_df = pd.concat(
        [
            selected_bonafide,
            selected_spoof
        ],
        ignore_index=True
    )

    # --------------------------------------------------------
    # SHUFFLE
    # --------------------------------------------------------

    balanced_df = balanced_df.sample(
        frac=1.0,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    return balanced_df


# ============================================================
# VALIDATE BALANCED DATASET
# ============================================================

def validate_dataset(df):

    print("\n" + "=" * 70)
    print("VALIDATE BALANCED DATASET")
    print("=" * 70)

    total = len(df)

    bonafide_count = (
        df["label"] == "bonafide"
    ).sum()

    spoof_count = (
        df["label"] == "spoof"
    ).sum()

    duplicate_file_ids = (
        df["file_id"]
        .duplicated()
        .sum()
    )

    print(
        f"\nTotal samples : {total}"
    )

    print(
        f"Bonafide      : {bonafide_count}"
    )

    print(
        f"Spoof         : {spoof_count}"
    )

    print(
        f"Duplicate IDs : {duplicate_file_ids}"
    )

    print("\nLabel distribution:")

    print(
        df["label"]
        .value_counts()
        .to_string()
    )

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    if total != 1000:

        raise ValueError(
            f"Total dataset bukan 1000. "
            f"Total: {total}"
        )

    if bonafide_count != 500:

        raise ValueError(
            f"Bonafide bukan 500. "
            f"Jumlah: {bonafide_count}"
        )

    if spoof_count != 500:

        raise ValueError(
            f"Spoof bukan 500. "
            f"Jumlah: {spoof_count}"
        )

    if duplicate_file_ids != 0:

        raise ValueError(
            "Terdapat duplicate file_id."
        )

    # Check every audio file
    print(
        "\nChecking selected audio files..."
    )

    missing_selected = ~df["file_path"].map(
        lambda x: Path(x).exists()
    )

    missing_selected_count = (
        missing_selected.sum()
    )

    print(
        f"Missing selected audio: "
        f"{missing_selected_count}"
    )

    if missing_selected_count != 0:

        raise ValueError(
            "Masih terdapat audio file "
            "yang tidak ditemukan."
        )

    print("\n✓ Total = 1000")
    print("✓ Bonafide = 500")
    print("✓ Spoof = 500")
    print("✓ Tidak ada duplicate file_id")
    print("✓ Semua file audio tersedia")


# ============================================================
# SAVE DATASET
# ============================================================

def save_dataset(df):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Jangan menggunakan header=False.
    # dataset.py membaca kolom berdasarkan nama.
    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("DATASET SAVED")
    print("=" * 70)

    print(
        f"\nFile:\n{OUTPUT_FILE}"
    )

    print(
        f"\nJumlah: {len(df)}"
    )

    print("\nColumns:")

    print(
        list(df.columns)
    )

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
    print("ASVSPOOF 2019 LA")
    print("BALANCED TRAIN DATASET PREPARATION")
    print("=" * 70)

    print(
        f"\nProject root:\n{PROJECT_ROOT}"
    )

    print(
        f"\nDataset root:\n{DATA_ROOT}"
    )

    print(
        f"\nTRAIN audio directory:\n"
        f"{TRAIN_AUDIO_DIR}"
    )

    print(
        f"\nTRAIN protocol:\n"
        f"{TRAIN_PROTOCOL}"
    )

    print(
        f"\nTarget:\n"
        f"500 bonafide + 500 spoof"
    )

    # --------------------------------------------------------
    # CHECK PATHS
    # --------------------------------------------------------

    if not TRAIN_PROTOCOL.exists():

        raise FileNotFoundError(
            "\nTRAIN protocol tidak ditemukan:\n"
            f"{TRAIN_PROTOCOL}"
        )

    if not TRAIN_AUDIO_DIR.exists():

        raise FileNotFoundError(
            "\nTRAIN audio directory "
            "tidak ditemukan:\n"
            f"{TRAIN_AUDIO_DIR}"
        )

    # --------------------------------------------------------
    # READ PROTOCOL
    # --------------------------------------------------------

    df = read_train_protocol(
        TRAIN_PROTOCOL,
        TRAIN_AUDIO_DIR
    )

    # --------------------------------------------------------
    # INSPECT
    # --------------------------------------------------------

    df = inspect_dataset(df)

    # --------------------------------------------------------
    # CREATE BALANCED DATASET
    # --------------------------------------------------------

    balanced_df = create_balanced_dataset(
        df
    )

    # --------------------------------------------------------
    # VALIDATE
    # --------------------------------------------------------

    validate_dataset(
        balanced_df
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    save_dataset(
        balanced_df
    )

    # --------------------------------------------------------
    # FINAL MESSAGE
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("BALANCED TRAIN DATASET SELESAI")
    print("=" * 70)

    print(
        "\ntrain_balanced.csv berhasil dibuat."
    )

    print(
        "\nDataset ini berasal dari FULL TRAIN "
        "protocol ASVspoof 2019 LA."
    )

    print(
        "\nKomposisi:"
    )

    print("  Bonafide : 500")
    print("  Spoof    : 500")
    print("  Total    : 1000")

    print(
        "\nFile train.csv lama tidak diubah."
    )


if __name__ == "__main__":
    main()
