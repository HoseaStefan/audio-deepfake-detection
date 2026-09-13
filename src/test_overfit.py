import os
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import confusion_matrix

from dataset import ASVspoofDataset
from model import AntiSpoofingModel


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = r"C:\TugasAkhir"

TRAIN_CSV = os.path.join(
    BASE_DIR,
    "dataset",
    "train.csv"
)

DEVICE = torch.device("cpu")

NUM_BONAFIDE = 50
NUM_SPOOF = 50

BATCH_SIZE = 8
NUM_EPOCHS = 30
LEARNING_RATE = 1e-4

RANDOM_SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("START OVERFIT TEST - BATCH SIZE 8")
    print("=" * 70)

    print()
    print("Configuration:")
    print(f"Train CSV      : {TRAIN_CSV}")
    print(f"Device         : {DEVICE}")
    print(f"Bonafide       : {NUM_BONAFIDE}")
    print(f"Spoof          : {NUM_SPOOF}")
    print(f"Batch Size     : {BATCH_SIZE}")
    print(f"Epochs         : {NUM_EPOCHS}")
    print(f"Learning Rate  : {LEARNING_RATE}")
    print("RawBoost       : OFF")
    print("Aggregation    : Last Layer 24")
    print("XLS-R          : Frozen")
    print()

    # --------------------------------------------------------
    # 1. LOAD FULL TRAIN DATASET
    # --------------------------------------------------------

    full_dataset = ASVspoofDataset(
        TRAIN_CSV,
        use_rawboost=False
    )

    print(f"Full dataset size : {len(full_dataset)}")

    # --------------------------------------------------------
    # 2. SELECT 50 BONAFIDE + 50 SPOOF
    # --------------------------------------------------------

    bonafide_indices = []
    spoof_indices = []

    for idx in range(len(full_dataset.data)):

        label = full_dataset.data.iloc[idx]["label"]

        if label == "bonafide":
            bonafide_indices.append(idx)

        elif label == "spoof":
            spoof_indices.append(idx)

    # Reproducible shuffle
    random.shuffle(bonafide_indices)
    random.shuffle(spoof_indices)

    selected_bonafide = bonafide_indices[:NUM_BONAFIDE]
    selected_spoof = spoof_indices[:NUM_SPOOF]

    selected_indices = selected_bonafide + selected_spoof

    # Shuffle selected dataset
    random.shuffle(selected_indices)

    print()
    print(f"Selected bonafide : {len(selected_bonafide)}")
    print(f"Selected spoof    : {len(selected_spoof)}")
    print(f"Total samples     : {len(selected_indices)}")

    # --------------------------------------------------------
    # 3. CREATE SUBSET
    # --------------------------------------------------------

    subset = Subset(
        full_dataset,
        selected_indices
    )

    # --------------------------------------------------------
    # 4. CREATE DATALOADER
    # --------------------------------------------------------

    loader = DataLoader(
        subset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    print(f"Number of batches : {len(loader)}")
    print()

    # --------------------------------------------------------
    # 5. CREATE MODEL
    # --------------------------------------------------------

    print("Creating model...")

    model = AntiSpoofingModel(
        aggregation="last",
        num_layers=24,
        num_classes=2
    )

    model = model.to(DEVICE)

    # --------------------------------------------------------
    # 6. CHECK TRAINABLE PARAMETERS
    # --------------------------------------------------------

    trainable_params = []
    frozen_params = []

    for name, param in model.named_parameters():

        if param.requires_grad:
            trainable_params.append(param)
        else:
            frozen_params.append(param)

    print()
    print(f"Trainable parameter tensors : {len(trainable_params)}")
    print(f"Frozen parameter tensors    : {len(frozen_params)}")

    # --------------------------------------------------------
    # 7. LOSS FUNCTION
    # --------------------------------------------------------

    # IMPORTANT:
    # No class weighting here because the diagnostic dataset
    # is intentionally balanced: 50 bonafide + 50 spoof.

    criterion = torch.nn.CrossEntropyLoss()

    # --------------------------------------------------------
    # 8. OPTIMIZER
    # --------------------------------------------------------

    optimizer = torch.optim.Adam(
        model.lcnn.parameters(),
        lr=LEARNING_RATE
    )

    # --------------------------------------------------------
    # 9. TRAINING
    # --------------------------------------------------------

    best_accuracy = 0.0

    print()
    print("=" * 70)
    print("TRAINING")
    print("=" * 70)

    for epoch in range(NUM_EPOCHS):

        model.train()

        # XLS-R must remain frozen/evaluation mode.
        model.xlsr.model.eval()

        running_loss = 0.0
        total_samples = 0
        correct_samples = 0

        all_targets = []
        all_predictions = []

        for batch in loader:

            waveform, target, file_ids, labels = batch

            waveform = waveform.to(DEVICE)
            target = target.to(DEVICE)

            # ------------------------------------------------
            # Forward
            # ------------------------------------------------

            logits = model(waveform)

            # ------------------------------------------------
            # Loss
            # ------------------------------------------------

            loss = criterion(
                logits,
                target
            )

            # ------------------------------------------------
            # Backward
            # ------------------------------------------------

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            # ------------------------------------------------
            # Statistics
            # ------------------------------------------------

            batch_size_actual = target.size(0)

            running_loss += (
                loss.item() * batch_size_actual
            )

            predictions = torch.argmax(
                logits,
                dim=1
            )

            correct_samples += (
                predictions == target
            ).sum().item()

            total_samples += batch_size_actual

            all_targets.extend(
                target.detach().cpu().numpy().tolist()
            )

            all_predictions.extend(
                predictions.detach().cpu().numpy().tolist()
            )

        # ----------------------------------------------------
        # Epoch statistics
        # ----------------------------------------------------

        epoch_loss = (
            running_loss / total_samples
        )

        epoch_accuracy = (
            correct_samples / total_samples
        )

        cm = confusion_matrix(
            all_targets,
            all_predictions,
            labels=[0, 1]
        )

        if epoch_accuracy > best_accuracy:
            best_accuracy = epoch_accuracy

        # ----------------------------------------------------
        # Print
        # ----------------------------------------------------

        print()
        print(f"Epoch {epoch + 1:02d}/{NUM_EPOCHS}")

        print(f"Loss     : {epoch_loss:.6f}")
        print(f"Accuracy : {epoch_accuracy:.6f}")

        print()
        print("Confusion Matrix:")
        print(cm)

        print(
            f"Best Acc : {best_accuracy:.6f}"
        )

    # ========================================================
    # FINISHED
    # ========================================================

    print()
    print("=" * 70)
    print("OVERFIT TEST BATCH SIZE 8 SELESAI")
    print("=" * 70)

    print()
    print(
        f"Best Training Accuracy: "
        f"{best_accuracy:.6f}"
    )

    print()
    print("Interpretasi sementara:")

    if best_accuracy >= 0.95:

        print(
            "✓ LCNN mampu meng-overfit dataset kecil "
            "dengan batch size 8."
        )

        print(
            "✓ Training dengan batch size 8 lebih stabil "
            "dan model memiliki kapasitas belajar yang cukup."
        )

        print(
            "→ Masalah utama eksperimen sebelumnya kemungkinan "
            "berkaitan dengan training stability / batch size "
            "dan generalisasi pada dataset penuh."
        )

    elif best_accuracy >= 0.90:

        print(
            "✓ LCNN mampu belajar dengan cukup baik "
            "pada dataset kecil."
        )

        print(
            "⚠ Tetapi belum mencapai overfit yang sangat kuat."
        )

        print(
            "→ Kita perlu membandingkan hasil ini dengan "
            "overfit batch size 1 sebelum mengubah arsitektur."
        )

    elif best_accuracy >= 0.80:

        print(
            "⚠ LCNN belajar, tetapi masih belum mampu "
            "meng-overfit dataset kecil dengan kuat."
        )

        print(
            "→ Training stability sudah lebih baik perlu "
            "dibandingkan dengan batch size 1."
        )

        print(
            "→ Jika hasil tetap sekitar 80-85%, "
            "arsitektur LCNN dan karakteristik feature XLS-R "
            "perlu diperiksa lebih lanjut."
        )

    else:

        print(
            "⚠ LCNN belum mampu meng-overfit dataset kecil."
        )

        print(
            "→ Kita perlu melakukan audit lebih lanjut "
            "terhadap feature XLS-R, LCNN, dan training setup."
        )


if __name__ == "__main__":
    main()
