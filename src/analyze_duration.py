from pathlib import Path

import pandas as pd
import torchaudio
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CSV_FILE = PROJECT_ROOT / "dataset" / "train_balanced.csv"


print("=" * 70)
print("AUDIO DURATION ANALYSIS")
print("=" * 70)

df = pd.read_csv(CSV_FILE)

print("\nJumlah audio:", len(df))


# ============================================================
# GET AUDIO DURATIONS
# ============================================================

durations = []

for i, row in df.iterrows():

    audio_path = row["file_path"]

    info = torchaudio.info(audio_path)

    duration = info.num_frames / info.sample_rate

    durations.append(duration)

    if (i + 1) % 100 == 0:
        print(
            f"Processed {i + 1}/{len(df)}"
        )


df["duration"] = durations


# ============================================================
# DURATION STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("DURATION STATISTICS")
print("=" * 70)

print(
    df["duration"].describe(
        percentiles=[
            0.25,
            0.50,
            0.75,
            0.90,
            0.95,
            0.99,
        ]
    )
)


print("\nMinimum :", df["duration"].min())
print("Maximum :", df["duration"].max())
print("Mean    :", df["duration"].mean())
print("Median  :", df["duration"].median())


# ============================================================
# HISTOGRAM - ALL AUDIO
# ============================================================

plt.figure(figsize=(10, 6))

plt.hist(
    df["duration"],
    bins=30,
    edgecolor="black"
)

# Mean
plt.axvline(
    df["duration"].mean(),
    linestyle="--",
    linewidth=2,
    label=f"Mean = {df['duration'].mean():.2f}s"
)

# Median
plt.axvline(
    df["duration"].median(),
    linestyle=":",
    linewidth=2,
    label=f"Median = {df['duration'].median():.2f}s"
)

plt.xlabel("Duration (seconds)")
plt.ylabel("Number of Audio Files")

plt.title("Distribution of Audio Duration")

plt.legend()
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.show()


# ============================================================
# HISTOGRAM - BY LABEL
# ============================================================

labels = df["label"].unique()

for label in labels:

    label_data = df[
        df["label"] == label
    ]["duration"]

    plt.figure(figsize=(10, 6))

    plt.hist(
        label_data,
        bins=30,
        edgecolor="black"
    )

    plt.axvline(
        label_data.mean(),
        linestyle="--",
        linewidth=2,
        label=f"Mean = {label_data.mean():.2f}s"
    )

    plt.axvline(
        label_data.median(),
        linestyle=":",
        linewidth=2,
        label=f"Median = {label_data.median():.2f}s"
    )

    plt.xlabel("Duration (seconds)")
    plt.ylabel("Number of Audio Files")

    plt.title(
        f"Audio Duration Distribution - Label: {label}"
    )

    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.show()


# ============================================================
# BY LABEL
# ============================================================

print("\n" + "=" * 70)
print("BY LABEL")
print("=" * 70)

print(
    df.groupby("label")["duration"]
    .describe()
)


# ============================================================
# ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("ANALYSIS SELESAI")
print("=" * 70)

# ============================================================
# BOXPLOT - DURATION BY LABEL
# ============================================================

plt.figure(figsize=(10, 6))

df.boxplot(
    column="duration",
    by="label"
)

plt.xlabel("Label")
plt.ylabel("Duration (seconds)")

plt.title("Audio Duration by Label")

plt.suptitle("")  # hapus title bawaan pandas

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.show()