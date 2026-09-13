from pathlib import Path

import torch
import pandas as pd

from dataset import ASVspoofDataset
from model import AntiSpoofingModel


print("=" * 70)
print("FULL PIPELINE TEST")
print("=" * 70)


# ================================================================
# PROJECT ROOT
# ================================================================

project_root = Path(__file__).resolve().parent.parent

train_csv = project_root / "dataset" / "train.csv"


# ================================================================
# LOAD DATASET
# ================================================================

print("\nLoading dataset...")

dataset = ASVspoofDataset(
    csv_file=train_csv,
    use_rawboost=True
)

print("Jumlah data:", len(dataset))


# ================================================================
# AMBIL 1 AUDIO ASLI
# ================================================================

waveform, label, file_id, label_text = dataset[0]

print("\nAudio:")
print("File ID :", file_id)
print("Label   :", label_text)
print("Target  :", label.item())
print("Shape   :", tuple(waveform.shape))
print("Min     :", waveform.min().item())
print("Max     :", waveform.max().item())


# ================================================================
# TAMBAHKAN BATCH DIMENSION
# ================================================================

waveform = waveform.unsqueeze(0)

print("\nBatch waveform shape:")
print(tuple(waveform.shape))


# ================================================================
# MODEL
# ================================================================

print("\n" + "=" * 70)
print("MEMBUAT MODEL")
print("=" * 70)

model = AntiSpoofingModel(
    aggregation="last",
    num_layers=24
)

model.eval()


# ================================================================
# FORWARD
# ================================================================

print("\nRunning full pipeline...")

with torch.no_grad():

    logits = model(waveform)


# ================================================================
# HASIL
# ================================================================

print("\n" + "=" * 70)
print("HASIL")
print("=" * 70)

print("\nLogits:")
print(logits)

probabilities = torch.softmax(
    logits,
    dim=1
)

print("\nProbabilities:")
print(probabilities)

prediction = torch.argmax(
    probabilities,
    dim=1
)

print("\nPrediction:")
print("Class :", prediction.item())

if prediction.item() == 0:
    prediction_text = "bonafide"
else:
    prediction_text = "spoof"

print("Label :", prediction_text)


# ================================================================
# SCORE SPOOF
# ================================================================

spoof_score = probabilities[0, 1].item()

print("\nSpoof score :", spoof_score)


# ================================================================
# SELESAI
# ================================================================

print("\n" + "=" * 70)
print("FULL PIPELINE TEST BERHASIL")
print("=" * 70)