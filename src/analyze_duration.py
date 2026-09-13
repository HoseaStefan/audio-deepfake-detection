from pathlib import Path

import pandas as pd
import torchaudio


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CSV_FILE = PROJECT_ROOT / "dataset" / "train.csv"


print("=" * 70)
print("AUDIO DURATION ANALYSIS")
print("=" * 70)

df = pd.read_csv(CSV_FILE)

print("\nJumlah audio:", len(df))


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


print("\n" + "=" * 70)
print("BY LABEL")
print("=" * 70)

print(
    df.groupby("label")["duration"]
    .describe()
)


print("\n" + "=" * 70)
print("ANALYSIS SELESAI")
print("=" * 70)