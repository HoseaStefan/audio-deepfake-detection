import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix


# ============================================================
# PATH
# ============================================================

sys.path.append(
    os.path.dirname(os.path.abspath(__file__))
)

from dataset import ASVspoofDataset
from model import AntiSpoofingModel


# ============================================================
# CONFIGURATION
# ============================================================

TRAIN_CSV = r"C:\TugasAkhir\dataset\train_balanced.csv"
DEV_CSV = r"C:\TugasAkhir\dataset\dev.csv"

CHECKPOINT_DIR = r"C:\TugasAkhir\checkpoints"

CHECKPOINT_PATH = os.path.join(
    CHECKPOINT_DIR,
    "best_last_24.pt"
)


# ============================================================
# EXPERIMENT E1
# ============================================================

AGGREGATION = "last"
NUM_LAYERS = 24


# ============================================================
# TRAINING CONFIG
# ============================================================

NUM_EPOCHS = 2

BATCH_SIZE = 1

LEARNING_RATE = 1e-4

DEVICE = torch.device("cpu")


# ============================================================
# PREPARE CHECKPOINT DIRECTORY
# ============================================================

os.makedirs(
    CHECKPOINT_DIR,
    exist_ok=True
)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("TRAINING ASVspoof 2019 LA")
print("=" * 70)


# ============================================================
# LOAD TRAINING DATASET
# ============================================================

print("\nLoading training dataset...")

train_dataset = ASVspoofDataset(
    TRAIN_CSV,
    use_rawboost=True
)

print(
    f"Train samples: {len(train_dataset)}"
)


# ============================================================
# LOAD DEVELOPMENT DATASET
# ============================================================

print("\nLoading development dataset...")

dev_dataset = ASVspoofDataset(
    DEV_CSV,
    use_rawboost=False
)

print(
    f"Dev samples: {len(dev_dataset)}"
)


# ============================================================
# DATA LOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

dev_loader = DataLoader(
    dev_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================================
# CREATE MODEL
# ============================================================

print("\n" + "=" * 70)
print("MEMBUAT MODEL")
print("=" * 70)

model = AntiSpoofingModel(
    aggregation=AGGREGATION,
    num_layers=NUM_LAYERS
)

model.to(DEVICE)


# ============================================================
# MODEL INFORMATION
# ============================================================

print("\nModel configuration:")
print("Aggregation :", AGGREGATION)
print("Num layers  :", NUM_LAYERS)
print("Device      :", DEVICE)


# ============================================================
# PARAMETER INFORMATION
# ============================================================

trainable_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("\nParameters:")
print("Trainable   :", trainable_params)

# XLS-R berada di model.xlsr.model dan frozen.
xlsr_params = sum(
    p.numel()
    for p in model.xlsr.model.parameters()
)

print("XLS-R params:", xlsr_params)
print("XLS-R frozen: YES")


# ============================================================
# CLASS-WEIGHTED CROSS ENTROPY
# ============================================================

train_labels = train_dataset.data["label"].map({
    "bonafide": 0,
    "spoof": 1
}).values


class_counts = torch.bincount(
    torch.tensor(
        train_labels,
        dtype=torch.long
    ),
    minlength=2
)


num_classes = 2
total_samples = len(train_labels)


class_weights = total_samples / (
    num_classes * class_counts.float()
)


class_weights = class_weights.to(DEVICE)


print("\nClass distribution:")
print(
    f"Bonafide : {class_counts[0].item()}"
)
print(
    f"Spoof    : {class_counts[1].item()}"
)


print("\nClass weights:")
print(
    f"Bonafide : {class_weights[0].item():.6f}"
)
print(
    f"Spoof    : {class_weights[1].item():.6f}"
)


criterion = nn.CrossEntropyLoss(
    weight=class_weights
)


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.Adam(
    model.lcnn.parameters(),
    lr=LEARNING_RATE
)


print("\nOptimizer:")
print("Adam")
print(
    "Learning rate:",
    LEARNING_RATE
)


# ============================================================
# TRAINING
# ============================================================

best_dev_loss = float("inf")


print("\n" + "=" * 70)
print("START TRAINING")
print("=" * 70)


for epoch in range(
    1,
    NUM_EPOCHS + 1
):

    # ========================================================
    # TRAIN MODE
    # ========================================================

    model.train()

    # XLS-R frozen dan harus tetap evaluation mode
    model.xlsr.model.eval()

    train_loss = 0.0
    train_correct = 0
    train_total = 0

    train_all_labels = []
    train_all_predictions = []


    print(
        f"\nEpoch {epoch}/{NUM_EPOCHS}"
    )

    print("-" * 70)


    # ========================================================
    # TRAIN LOOP
    # ========================================================

    for batch_idx, batch in enumerate(
        train_loader
    ):

        waveform, labels, file_ids, label_texts = batch


        waveform = waveform.to(DEVICE)
        labels = labels.to(DEVICE)


        # ----------------------------------------------------
        # CLEAR GRADIENT
        # ----------------------------------------------------

        optimizer.zero_grad()


        # ----------------------------------------------------
        # FORWARD
        # ----------------------------------------------------

        logits = model(
            waveform
        )


        # ----------------------------------------------------
        # LOSS
        # ----------------------------------------------------

        loss = criterion(
            logits,
            labels
        )


        # ----------------------------------------------------
        # BACKPROPAGATION
        # ----------------------------------------------------

        loss.backward()


        # ----------------------------------------------------
        # UPDATE LCNN
        # ----------------------------------------------------

        optimizer.step()


        # ----------------------------------------------------
        # STATISTICS
        # ----------------------------------------------------

        train_loss += loss.item()


        predictions = torch.argmax(
            logits,
            dim=1
        )


        train_correct += (
            predictions == labels
        ).sum().item()


        train_total += labels.size(0)


        # Save labels/predictions
        train_all_labels.extend(
            labels.cpu().numpy().tolist()
        )

        train_all_predictions.extend(
            predictions.cpu().numpy().tolist()
        )


        # ----------------------------------------------------
        # PROGRESS
        # ----------------------------------------------------

        if (batch_idx + 1) % 50 == 0:

            current_loss = (
                train_loss /
                (batch_idx + 1)
            )

            current_acc = (
                train_correct /
                train_total
            )

            print(
                f"Batch {batch_idx + 1:4d}/"
                f"{len(train_loader)} "
                f"| Loss: {current_loss:.4f} "
                f"| Acc: {current_acc:.4f}"
            )


    # ========================================================
    # TRAIN RESULT
    # ========================================================

    avg_train_loss = (
        train_loss /
        len(train_loader)
    )


    train_accuracy = (
        train_correct /
        train_total
    )


    train_cm = confusion_matrix(
        train_all_labels,
        train_all_predictions,
        labels=[0, 1]
    )


    # ========================================================
    # VALIDATION
    # ========================================================

    model.eval()


    dev_loss = 0.0
    dev_correct = 0
    dev_total = 0

    dev_all_labels = []
    dev_all_predictions = []


    with torch.no_grad():

        for batch in dev_loader:

            waveform, labels, file_ids, label_texts = batch


            waveform = waveform.to(DEVICE)
            labels = labels.to(DEVICE)


            # ------------------------------------------------
            # FORWARD
            # ------------------------------------------------

            logits = model(
                waveform
            )


            # ------------------------------------------------
            # LOSS
            # ------------------------------------------------

            loss = criterion(
                logits,
                labels
            )


            dev_loss += loss.item()


            # ------------------------------------------------
            # PREDICTION
            # ------------------------------------------------

            predictions = torch.argmax(
                logits,
                dim=1
            )


            dev_correct += (
                predictions == labels
            ).sum().item()


            dev_total += labels.size(0)


            # Save labels/predictions
            dev_all_labels.extend(
                labels.cpu().numpy().tolist()
            )

            dev_all_predictions.extend(
                predictions.cpu().numpy().tolist()
            )


    # ========================================================
    # DEV RESULT
    # ========================================================

    avg_dev_loss = (
        dev_loss /
        len(dev_loader)
    )


    dev_accuracy = (
        dev_correct /
        dev_total
    )


    dev_cm = confusion_matrix(
        dev_all_labels,
        dev_all_predictions,
        labels=[0, 1]
    )


    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print("\nEpoch result:")

    print(
        f"Train Loss : {avg_train_loss:.4f}"
    )

    print(
        f"Train Acc  : {train_accuracy:.4f}"
    )

    print(
        f"Dev Loss   : {avg_dev_loss:.4f}"
    )

    print(
        f"Dev Acc    : {dev_accuracy:.4f}"
    )


    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    print("\nConfusion Matrix - TRAIN:")
    print(train_cm)


    print("\nConfusion Matrix - DEV:")
    print(dev_cm)


    print("\nFormat:")
    print(
        "[[TN, FP],"
    )
    print(
        " [FN, TP]]"
    )


    # ========================================================
    # CHECKPOINT
    # ========================================================

    if avg_dev_loss < best_dev_loss:

        best_dev_loss = avg_dev_loss


        torch.save(
            {
                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "epoch":
                    epoch,

                "dev_loss":
                    avg_dev_loss,

                "dev_accuracy":
                    dev_accuracy,

                "aggregation":
                    AGGREGATION,

                "num_layers":
                    NUM_LAYERS,

                "class_weights":
                    class_weights.cpu()
            },
            CHECKPOINT_PATH
        )


        print(
            "\n*** BEST CHECKPOINT SAVED ***"
        )

        print(
            CHECKPOINT_PATH
        )


# ============================================================
# FINISHED
# ============================================================

print("\n" + "=" * 70)
print("TRAINING SELESAI")
print("=" * 70)

print(
    f"\nBest Dev Loss: {best_dev_loss}"
)

print(
    f"Checkpoint: {CHECKPOINT_PATH}"
)

