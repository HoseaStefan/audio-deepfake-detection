import os
import sys
import torch
import numpy as np

from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from dataset import ASVspoofDataset
from model import AntiSpoofingModel


# ============================================================
# CONFIG
# ============================================================

DATASET_DEV_CSV = r"C:\TugasAkhir\dataset\dev.csv"
DATASET_EVAL_CSV = r"C:\TugasAkhir\dataset\eval.csv"

CHECKPOINT = (
    r"C:\TugasAkhir\checkpoints"
    r"\best_weighted_12_balanced_no_rawboost.pt"
)

AGGREGATION = "weighted"
NUM_LAYERS = 12

BATCH_SIZE = 1

DEVICE = torch.device("cpu")


# ============================================================
# EER
# ============================================================

def calculate_eer(labels, scores):
    """
    Menghitung Equal Error Rate (EER).

    labels:
        0 = bonafide
        1 = spoof

    scores:
        semakin besar = semakin spoof
    """

    fpr, tpr, thresholds = roc_curve(
        labels,
        scores,
        pos_label=1
    )

    fnr = 1 - tpr

    difference = abs(fpr - fnr)

    index = difference.argmin()

    eer = (fpr[index] + fnr[index]) / 2

    return eer


# ============================================================
# EVALUATE FUNCTION
# ============================================================

def evaluate_dataset(dataset_csv, split_name):
    """
    Evaluasi satu dataset.
    """

    print("\n" + "=" * 70)
    print(f"EVALUASI {split_name.upper()}")
    print("=" * 70)

    # ========================================================
    # DATASET
    # ========================================================

    print("\nLoading dataset...")

    dataset = ASVspoofDataset(
        dataset_csv,
        use_rawboost=False
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    print(f"CSV              : {dataset_csv}")
    print(f"Jumlah data      : {len(dataset)}")
    print(f"RawBoost         : OFF")
    print(f"Aggregation      : {AGGREGATION}")
    print(f"Num layers       : {NUM_LAYERS}")
    print(f"Batch size       : {BATCH_SIZE}")
    print(f"Device           : {DEVICE}")

    # ========================================================
    # MODEL
    # ========================================================

    print("\nLoading model...")

    model = AntiSpoofingModel(
        aggregation=AGGREGATION,
        num_layers=NUM_LAYERS
    )

    model.to(DEVICE)

    # ========================================================
    # LOAD CHECKPOINT
    # ========================================================

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE
    )

    if "model_state_dict" in checkpoint:

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

    else:

        model.load_state_dict(
            checkpoint
        )

    model.eval()

    print("Checkpoint berhasil dimuat.")

    # ========================================================
    # PARAMETER CHECK
    # ========================================================

    xlsr_total = sum(
        p.numel()
        for p in model.xlsr.model.parameters()
    )

    xlsr_trainable = sum(
        p.numel()
        for p in model.xlsr.model.parameters()
        if p.requires_grad
    )

    lcnn_trainable = sum(
        p.numel()
        for p in model.lcnn.parameters()
        if p.requires_grad
    )

    print("\nParameter check")
    print(f"XLS-R total      : {xlsr_total:,}")
    print(f"XLS-R trainable  : {xlsr_trainable:,}")
    print(f"LCNN trainable   : {lcnn_trainable:,}")

    # ========================================================
    # INFERENCE
    # ========================================================

    labels = []
    predictions = []
    spoof_scores = []

    print("\nRunning evaluation...")

    with torch.no_grad():

        for i, (
            waveform,
            target,
            file_id,
            label
        ) in enumerate(loader):

            waveform = waveform.to(DEVICE)

            target = target.to(DEVICE)

            # ------------------------------------------------
            # MODEL FORWARD
            # ------------------------------------------------

            logits = model(waveform)

            # ------------------------------------------------
            # PROBABILITY
            # ------------------------------------------------

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            # ------------------------------------------------
            # CLASS 1 = SPOOF
            # ------------------------------------------------

            spoof_score = probabilities[:, 1]

            # ------------------------------------------------
            # PREDICTION
            # ------------------------------------------------

            prediction = torch.argmax(
                logits,
                dim=1
            )

            # ------------------------------------------------
            # STORE RESULT
            # ------------------------------------------------

            labels.extend(
                target.cpu().numpy().tolist()
            )

            predictions.extend(
                prediction.cpu().numpy().tolist()
            )

            spoof_scores.extend(
                spoof_score.cpu().numpy().tolist()
            )

            # ------------------------------------------------
            # PROGRESS
            # ------------------------------------------------

            if (i + 1) % 100 == 0:

                print(
                    f"Processed "
                    f"{i + 1}/{len(loader)}"
                )

    # ========================================================
    # CONVERT TO NUMPY
    # ========================================================

    labels = np.array(labels)

    predictions = np.array(predictions)

    spoof_scores = np.array(spoof_scores)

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
    # SCORE DISTRIBUTION
    # ========================================================

    bonafide_scores = spoof_scores[labels == 0]

    spoof_scores_only = spoof_scores[labels == 1]

    # ========================================================
    # RESULT
    # ========================================================

    print("\n" + "=" * 70)
    print(f"HASIL EVALUASI {split_name.upper()}")
    print("=" * 70)

    print(
        f"Accuracy  : {accuracy:.6f}"
    )

    print(
        f"Precision : {precision:.6f}"
    )

    print(
        f"Recall    : {recall:.6f}"
    )

    print(
        f"F1 Score  : {f1:.6f}"
    )

    print(
        f"ROC-AUC   : {auc:.6f}"
    )

    print(
        f"EER       : {eer:.6f}"
    )

    print(
        f"EER (%)   : {eer * 100:.2f}%"
    )

    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    print("\nConfusion Matrix:")

    print(cm)

    print("\nLabel:")
    print("0 = bonafide")
    print("1 = spoof")

    # ========================================================
    # CLASS DISTRIBUTION
    # ========================================================

    print("\nClass Distribution:")

    print(
        f"Bonafide : {np.sum(labels == 0)}"
    )

    print(
        f"Spoof    : {np.sum(labels == 1)}"
    )

    # ========================================================
    # SCORE DISTRIBUTION
    # ========================================================

    print("\nSpoof Score Distribution:")

    if len(bonafide_scores) > 0:

        print(
            f"Bonafide min    : "
            f"{bonafide_scores.min():.6f}"
        )

        print(
            f"Bonafide mean   : "
            f"{bonafide_scores.mean():.6f}"
        )

        print(
            f"Bonafide median : "
            f"{np.median(bonafide_scores):.6f}"
        )

        print(
            f"Bonafide max    : "
            f"{bonafide_scores.max():.6f}"
        )

    if len(spoof_scores_only) > 0:

        print(
            f"Spoof min       : "
            f"{spoof_scores_only.min():.6f}"
        )

        print(
            f"Spoof mean      : "
            f"{spoof_scores_only.mean():.6f}"
        )

        print(
            f"Spoof median    : "
            f"{np.median(spoof_scores_only):.6f}"
        )

        print(
            f"Spoof max       : "
            f"{spoof_scores_only.max():.6f}"
        )

    print("\nEvaluasi selesai.")

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": auc,
        "eer": eer,
        "eer_percent": eer * 100,
        "confusion_matrix": cm
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("EVALUASI E7 - WEIGHTED 12 - TANPA RAWBOOST")
    print("=" * 70)

    print("\nCheckpoint:")
    print(CHECKPOINT)

    # ========================================================
    # CHECK FILE
    # ========================================================

    if not os.path.exists(CHECKPOINT):

        raise FileNotFoundError(
            f"Checkpoint tidak ditemukan:\n{CHECKPOINT}"
        )

    if not os.path.exists(DATASET_DEV_CSV):

        raise FileNotFoundError(
            f"Dev CSV tidak ditemukan:\n"
            f"{DATASET_DEV_CSV}"
        )

    if not os.path.exists(DATASET_EVAL_CSV):

        raise FileNotFoundError(
            f"Eval CSV tidak ditemukan:\n"
            f"{DATASET_EVAL_CSV}"
        )

    # ========================================================
    # EVALUATE DEV
    # ========================================================

    dev_results = evaluate_dataset(
        DATASET_DEV_CSV,
        "dev"
    )

    # ========================================================
    # EVALUATE EVAL
    # ========================================================

    eval_results = evaluate_dataset(
        DATASET_EVAL_CSV,
        "eval"
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n")
    print("=" * 70)
    print("RINGKASAN E7 TANPA RAWBOOST")
    print("=" * 70)

    print("\nDEV")
    print(
        f"Accuracy : "
        f"{dev_results['accuracy'] * 100:.2f}%"
    )
    print(
        f"F1       : "
        f"{dev_results['f1']:.6f}"
    )
    print(
        f"ROC-AUC  : "
        f"{dev_results['roc_auc']:.6f}"
    )
    print(
        f"EER      : "
        f"{dev_results['eer_percent']:.2f}%"
    )

    print("\nEVAL")
    print(
        f"Accuracy : "
        f"{eval_results['accuracy'] * 100:.2f}%"
    )
    print(
        f"F1       : "
        f"{eval_results['f1']:.6f}"
    )
    print(
        f"ROC-AUC  : "
        f"{eval_results['roc_auc']:.6f}"
    )
    print(
        f"EER      : "
        f"{eval_results['eer_percent']:.2f}%"
    )

    print("\n" + "=" * 70)
    print("EVALUASI E7 - WEIGHTED 12 - SELESAI")
    print("=" * 70)


if __name__ == "__main__":
    main()