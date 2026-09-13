from pathlib import Path
import pandas as pd
import soundfile as sf


# ============================================================
# PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CSV_FILE = (
    PROJECT_ROOT
    / "dataset"
    / "dev.csv"
)


# ============================================================
# LOAD CSV
# ============================================================

df = pd.read_csv(CSV_FILE)

print("Jumlah data:", len(df))

print("\nData pertama:")
print(df.iloc[0])


# ============================================================
# LOAD AUDIO
# ============================================================

audio_path = df.iloc[0]["file_path"]

print("\nMembuka:")
print(audio_path)


audio, sample_rate = sf.read(
    audio_path
)


# ============================================================
# INFORMATION
# ============================================================

print("\n" + "=" * 50)
print("AUDIO INFORMATION")
print("=" * 50)

print("Sample rate :", sample_rate)
print("Shape       :", audio.shape)
print("Duration    :", len(audio) / sample_rate, "seconds")

print(
    "Min amplitude:",
    audio.min()
)

print(
    "Max amplitude:",
    audio.max()
)