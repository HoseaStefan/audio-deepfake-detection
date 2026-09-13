import os
import random
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = r"C:\TugasAkhir"

INPUT_CSV = os.path.join(
    BASE_DIR,
    "dataset",
    "train.csv"
)

OUTPUT_CSV = os.path.join(
    BASE_DIR,
    "dataset",
    "train_balanced.csv"
)

NUM_BONAFIDE = 500
NUM_SPOOF = 500

RANDOM_SEED = 42


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CREATE BALANCED TRAIN DATASET")
    print("=" * 70)

    print()
    print(f"Input CSV  : {INPUT_CSV}")
    print(f"Output CSV : {OUTPUT_CSV}")
    print(f"Bonafide   : {NUM_BONAFIDE}")
    print(f"Spoof      : {NUM_SPOOF}")
    print(f"Seed       : {RANDOM_SEED}")
    print()

    # --------------------------------------------------------
    # 1. CHECK INPUT FILE
    # --------------------------------------------------------

    if not os.path.exists(INPUT_CSV):
        raise FileNotFoundError(
            f"File tidak ditemukan:\n{INPUT_CSV}"
        )

    # --------------------------------------------------------
    # 2. LOAD DATA
    # --------------------------------------------------------

    df = pd.read_csv(
        INPUT_CSV,
        header=None
    )

    print(f"Jumlah data awal : {len(df)}")

    # train.csv memiliki 5 kolom:
    # speaker_id, file_id, codec, system_id, label

    if df.shape[1] < 5:
        raise ValueError(
            "Format train.csv tidak sesuai. "
            "Minimal harus memiliki 5 kolom."
        )

    # --------------------------------------------------------
    # 3. IDENTIFY LABEL COLUMN
    # --------------------------------------------------------

    label_column = 4

    bonafide_df = df[
        df[label_column] == "bonafide"
    ].copy()

    spoof_df = df[
        df[label_column] == "spoof"
    ].copy()

    print()
    print("Distribusi sebelum sampling:")
    print(
        f"Bonafide : {len(bonafide_df)}"
    )
    print(
        f"Spoof    : {len(spoof_df)}"
    )

    # --------------------------------------------------------
    # 4. CHECK WHETHER ENOUGH SAMPLES EXIST
    # --------------------------------------------------------

    if len(bonafide_df) < NUM_BONAFIDE:
        raise ValueError(
            f"Jumlah bonafide hanya {len(bonafide_df)}, "
            f"tetapi membutuhkan {NUM_BONAFIDE}."
        )

    if len(spoof_df) < NUM_SPOOF:
        raise ValueError(
            f"Jumlah spoof hanya {len(spoof_df)}, "
            f"tetapi membutuhkan {NUM_SPOOF}."
        )

    # --------------------------------------------------------
    # 5. RANDOM SAMPLING
    # --------------------------------------------------------

    selected_bonafide = bonafide_df.sample(
        n=NUM_BONAFIDE,
        random_state=RANDOM_SEED
    )

    selected_spoof = spoof_df.sample(
        n=NUM_SPOOF,
        random_state=RANDOM_SEED
    )

    # --------------------------------------------------------
    # 6. COMBINE
    # --------------------------------------------------------

    balanced_df = pd.concat(
        [
            selected_bonafide,
            selected_spoof
        ],
        ignore_index=True
    )

    # Shuffle supaya urutan tidak:
    # 500 bonafide kemudian 500 spoof

    balanced_df = balanced_df.sample(
        frac=1.0,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # 7. SAVE
    # --------------------------------------------------------

    balanced_df.to_csv(
        OUTPUT_CSV,
        index=False,
        header=False
    )

    # --------------------------------------------------------
    # 8. VERIFY
    # --------------------------------------------------------

    verification_df = pd.read_csv(
        OUTPUT_CSV,
        header=None
    )

    verification_bonafide = (
        verification_df[4] == "bonafide"
    ).sum()

    verification_spoof = (
        verification_df[4] == "spoof"
    ).sum()

    print()
    print("=" * 70)
    print("BALANCED DATASET BERHASIL DIBUAT")
    print("=" * 70)

    print()
    print(f"Output file : {OUTPUT_CSV}")
    print(
        f"Total       : {len(verification_df)}"
    )
    print(
        f"Bonafide    : {verification_bonafide}"
    )
    print(
        f"Spoof       : {verification_spoof}"
    )

    print()
    print("Distribusi:")
    print(
        verification_df[4].value_counts()
    )

    # --------------------------------------------------------
    # 9. FINAL VALIDATION
    # --------------------------------------------------------

    if (
        len(verification_df) == 1000
        and verification_bonafide == 500
        and verification_spoof == 500
    ):
        print()
        print("✓ VALIDASI BERHASIL")
        print("✓ 500 bonafide")
        print("✓ 500 spoof")
        print("✓ Total 1000 sampel")
        print()
        print("File siap digunakan untuk training E1.")

    else:
        print()
        print("⚠ VALIDASI GAGAL")
        print("Periksa kembali file output.")


if __name__ == "__main__":
    main()
