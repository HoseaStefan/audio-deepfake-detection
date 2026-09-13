import os
import sys
import torch
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.metrics import roc_curve

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from dataset import ASVspoofDataset
from model import AntiSpoofingModel


# ============================================================
# CONFIG
# ============================================================

DATASET_CSV = r"C:\TugasAkhir\dataset\eval.csv"
CHECKPOINT = r"C:\TugasAkhir\checkpoints\best_last_24.pt"

AGGREGATION = "last"
NUM_LAYERS = 24

BATCH_SIZE = 1

DEVICE = torch.device("cpu")


# ============================================================
# EER
# ============================================================

def calculate_eer(labels, scores):
    """
    labels:
        0 = bonafide
        1 = spoof

    scores:
        semakin besar = semakin spoof
    """

    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)

    fnr = 1 - tpr

    difference = abs(fpr - fnr)

    index = difference.argmin()

    eer = (fpr[index] + fnr[index]) / 2

    return eer


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("EVALUATION")
    print("=" * 60)

    print("\nLoading dataset...")

    dataset = ASVspoofDataset(
        DATASET_CSV,
        use_rawboost=False
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    print(f"Jumlah data: {len(dataset)}")

    print("\nLoading model...")

    model = AntiSpoofingModel(
        aggregation=AGGREGATION,
        num_layers=NUM_LAYERS
    )

    model.to(DEVICE)

    # Load checkpoint
    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE
    )

    if "model_state_dict" in checkpoint:
        model.load_state_dict(
            checkpoint["model_state_dict"]
        )
    else:
        model.load_state_dict(checkpoint)

    model.eval()

    print("Checkpoint berhasil dimuat.")

    # ========================================================
    # INFERENCE
    # ========================================================

    labels = []
    predictions = []
    spoof_scores = []

    print("\nRunning evaluation...")

    with torch.no_grad():

        for i, (waveform, target, file_id, label) in enumerate(loader):

            waveform = waveform.to(DEVICE)
            target = target.to(DEVICE)

            logits = model(waveform)

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            # class 1 = spoof
            spoof_score = probabilities[:, 1]

            prediction = torch.argmax(
                logits,
                dim=1
            )

            labels.extend(
                target.cpu().numpy().tolist()
            )

            predictions.extend(
                prediction.cpu().numpy().tolist()
            )

            spoof_scores.extend(
                spoof_score.cpu().numpy().tolist()
            )

            if (i + 1) % 100 == 0:
                print(
                    f"Processed {i + 1}/{len(loader)}"
                )

    # ========================================================
    # METRICS
    # ========================================================

    accuracy = accuracy_score(
        labels,
        predictions
    )

    precision = precision_score(
        labels,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        labels,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        labels,
        predictions,
        zero_division=0
    )

    cm = confusion_matrix(
        labels,
        predictions
    )

    auc = roc_auc_score(
        labels,
        spoof_scores
    )

    eer = calculate_eer(
        labels,
        spoof_scores
    )

    # ========================================================
    # RESULT
    # ========================================================

    print("\n" + "=" * 60)
    print("HASIL EVALUASI")
    print("=" * 60)

    print(f"Accuracy  : {accuracy:.6f}")
    print(f"Precision : {precision:.6f}")
    print(f"Recall    : {recall:.6f}")
    print(f"F1 Score  : {f1:.6f}")
    print(f"ROC-AUC   : {auc:.6f}")
    print(f"EER       : {eer:.6f}")
    print(f"EER (%)   : {eer * 100:.2f}%")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nInterpretasi:")
    print("Label 0 = bonafide")
    print("Label 1 = spoof")

    print("\nEvaluasi selesai.")


if __name__ == "__main__":
    main()

