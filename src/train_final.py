import os
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix


# ============================================================
# PATH
# ============================================================

PROJECT_ROOT = r"C:\TugasAkhir"

TRAIN_CSV = os.path.join(
    PROJECT_ROOT,
    "dataset",
    "train_balanced.csv"
)

DEV_CSV = os.path.join(
    PROJECT_ROOT,
    "dataset",
    "dev.csv"
)

CHECKPOINT_DIR = os.path.join(
    PROJECT_ROOT,
    "checkpoints"
)

CHECKPOINT_PATH = os.path.join(
    CHECKPOINT_DIR,
    "best_weighted_6_balanced_no_rawboost.pt"
)


# ============================================================
# IMPORT LOCAL MODULES
# ============================================================

sys.path.append(
    os.path.dirname(os.path.abspath(__file__))
)

from dataset import ASVspoofDataset
from model import AntiSpoofingModel


# ============================================================
# EXPERIMENT E6-A
# ============================================================

AGGREGATION = "weighted"
NUM_LAYERS = 6


# ============================================================
# TRAINING CONFIG
# ============================================================

NUM_EPOCHS = 5
BATCH_SIZE = 8
LEARNING_RATE = 1e-4
# LAYER_WEIGHT_LR = 1e-3   # LR khusus layer_weights (hanya dipakai jika AGGREGATION == "weighted")
LAYER_WEIGHT_LR = LEARNING_RATE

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
print("TRAINING ASVSPOOF 2019 LA - E6 BALANCED NO RAWBOOST")
print("=" * 70)

print("\nConfiguration:")
print("Train CSV    :", TRAIN_CSV)
print("Dev CSV      :", DEV_CSV)
print("Aggregation  :", AGGREGATION)
print("Num layers   :", NUM_LAYERS)
print("Epochs       :", NUM_EPOCHS)
print("Batch size   :", BATCH_SIZE)
print("Learning rate:", LEARNING_RATE)
if AGGREGATION == "weighted":
    print("Layer-w LR   :", LAYER_WEIGHT_LR)
print("Device       :", DEVICE)
print("RawBoost     : OFF")
print("Class weight : OFF")


# ============================================================
# CHECK FILES
# ============================================================

if not os.path.exists(TRAIN_CSV):
    raise FileNotFoundError(
        f"Train CSV tidak ditemukan:\n{TRAIN_CSV}"
    )

if not os.path.exists(DEV_CSV):
    raise FileNotFoundError(
        f"Dev CSV tidak ditemukan:\n{DEV_CSV}"
    )


# ============================================================
# LOAD TRAINING DATASET
# ============================================================

print("\n" + "=" * 70)
print("LOADING TRAINING DATASET")
print("=" * 70)

# RawBoost OFF
train_dataset = ASVspoofDataset(
    TRAIN_CSV,
    use_rawboost=False
)

print(
    f"Train samples: {len(train_dataset)}"
)


# ============================================================
# CHECK TRAIN DISTRIBUTION
# ============================================================

train_labels_text = (
    train_dataset.data["label"]
    .astype(str)
    .str.lower()
)

train_bonafide = (
    train_labels_text == "bonafide"
).sum()

train_spoof = (
    train_labels_text == "spoof"
).sum()

print("\nTrain class distribution:")

print(
    f"Bonafide : {train_bonafide}"
)

print(
    f"Spoof    : {train_spoof}"
)

if train_bonafide != 500 or train_spoof != 500:
    raise ValueError(
        "\nTRAIN DATASET TIDAK BALANCED!\n"
        f"Bonafide = {train_bonafide}\n"
        f"Spoof    = {train_spoof}\n"
        "Expected = 500 bonafide + 500 spoof."
    )

print(
    "\n[OK] Train dataset balanced: "
    "500 bonafide + 500 spoof"
)


# ============================================================
# LOAD DEVELOPMENT DATASET
# ============================================================

print("\n" + "=" * 70)
print("LOADING DEVELOPMENT DATASET")
print("=" * 70)

# Dev selalu tanpa RawBoost
dev_dataset = ASVspoofDataset(
    DEV_CSV,
    use_rawboost=False
)

print(
    f"Dev samples: {len(dev_dataset)}"
)


# ============================================================
# CHECK DEV DISTRIBUTION
# ============================================================

dev_labels_text = (
    dev_dataset.data["label"]
    .astype(str)
    .str.lower()
)

dev_bonafide = (
    dev_labels_text == "bonafide"
).sum()

dev_spoof = (
    dev_labels_text == "spoof"
).sum()

print("\nDev class distribution:")

print(
    f"Bonafide : {dev_bonafide}"
)

print(
    f"Spoof    : {dev_spoof}"
)

print(
    "\n[INFO] Dev distribution is intentionally NOT balanced."
)


# ============================================================
# DATA LOADERS
# ============================================================

print("\n" + "=" * 70)
print("CREATING DATA LOADERS")
print("=" * 70)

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

print(
    f"Train batches: {len(train_loader)}"
)

print(
    f"Dev batches  : {len(dev_loader)}"
)


# ============================================================
# CREATE MODEL
# ============================================================

print("\n" + "=" * 70)
print("CREATING MODEL")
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

print(
    "Aggregation :",
    AGGREGATION
)

print(
    "Num layers  :",
    NUM_LAYERS
)

print(
    "Device      :",
    DEVICE
)


# ============================================================
# CHECK XLS-R FREEZE
# ============================================================

print("\n" + "=" * 70)
print("CHECKING XLS-R FREEZE")
print("=" * 70)

xlsr_trainable_params = sum(
    p.numel()
    for p in model.xlsr.model.parameters()
    if p.requires_grad
)

xlsr_total_params = sum(
    p.numel()
    for p in model.xlsr.model.parameters()
)

lcnn_trainable_params = sum(
    p.numel()
    for p in model.lcnn.parameters()
    if p.requires_grad
)

print(
    f"XLS-R total parameters     : "
    f"{xlsr_total_params:,}"
)

print(
    f"XLS-R trainable parameters : "
    f"{xlsr_trainable_params:,}"
)

print(
    f"LCNN trainable parameters  : "
    f"{lcnn_trainable_params:,}"
)

if xlsr_trainable_params != 0:
    raise RuntimeError(
        "\nERROR: XLS-R masih memiliki "
        "parameter trainable!"
    )

if lcnn_trainable_params == 0:
    raise RuntimeError(
        "\nERROR: LCNN tidak memiliki "
        "parameter trainable!"
    )

print(
    "\n[OK] XLS-R benar-benar frozen."
)

print(
    "[OK] LCNN memiliki parameter trainable."
)


# ============================================================
# LOSS FUNCTION
# ============================================================

print("\n" + "=" * 70)
print("LOSS FUNCTION")
print("=" * 70)

# Train sudah balanced 500:500.
# Tidak menggunakan class weighting.

criterion = nn.CrossEntropyLoss()

print(
    "CrossEntropyLoss()"
)

print(
    "Class weighting: DISABLED"
)


# ============================================================
# OPTIMIZER
# ============================================================

print("\n" + "=" * 70)
print("OPTIMIZER")
print("=" * 70)

lcnn_params = list(model.lcnn.parameters())
lcnn_ids = {id(p) for p in lcnn_params}

# Parameter trainable di luar LCNN (mis. layer_weights pada WeightedSum).
# XLS-R sudah frozen sehingga tidak ikut terambil.
# Hanya relevan untuk strategi weighted; E1--E5 tetap LCNN saja.
extra_named = [
    (name, p)
    for name, p in model.named_parameters()
    if AGGREGATION == "weighted"
    and p.requires_grad
    and id(p) not in lcnn_ids
]
extra_params = [p for _, p in extra_named]

if AGGREGATION == "weighted" and len(extra_params) == 0:
    raise RuntimeError(
        "\nERROR: mode weighted, tetapi tidak ada parameter "
        "trainable di luar LCNN. layer_weights bukan nn.Parameter "
        "atau requires_grad=False."
    )

param_groups = [
    {"params": lcnn_params, "lr": LEARNING_RATE}
]

if extra_params:
    param_groups.append(
        {"params": extra_params, "lr": LAYER_WEIGHT_LR}
    )

optimizer = torch.optim.Adam(param_groups)

# Snapshot nilai awal untuk memantau perubahan layer_weights
init_extra = {
    name: p.detach().clone()
    for name, p in extra_named
}

print("Optimizer      : Adam")
print("LCNN LR        :", LEARNING_RATE)

if extra_named:
    print("Extra params   :")
    for name, p in extra_named:
        print(
            f"  - {name} {tuple(p.shape)} "
            f"(lr={LAYER_WEIGHT_LR})"
        )
else:
    print("Extra params   : -")

print("Optimized part: LCNN" + (" + layer_weights" if extra_named else " only"))


# ============================================================
# TRAINING
# ============================================================

best_dev_loss = float("inf")
best_epoch = 0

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

    # XLS-R frozen dan tetap evaluation mode.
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

        # Cek sekali: gradien layer_weights harus ada dan tidak nol.
        if epoch == 1 and batch_idx == 0:
            for name, p in extra_named:
                if p.grad is None or p.grad.abs().sum().item() == 0:
                    raise RuntimeError(
                        f"\nERROR: {name} tidak menerima gradien. "
                        "Periksa apakah agregasi berada di dalam "
                        "torch.no_grad() pada model.py."
                    )
                print(
                    f"[OK] {name} menerima gradien "
                    f"(norm = {p.grad.norm().item():.3e})"
                )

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

        train_all_labels.extend(
            labels.cpu()
            .numpy()
            .tolist()
        )

        train_all_predictions.extend(
            predictions.cpu()
            .numpy()
            .tolist()
        )

        # ----------------------------------------------------
        # PROGRESS
        # ----------------------------------------------------

        if (batch_idx + 1) % 25 == 0:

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

            dev_all_labels.extend(
                labels.cpu()
                .numpy()
                .tolist()
            )

            dev_all_predictions.extend(
                predictions.cpu()
                .numpy()
                .tolist()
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

    print(
        train_cm
    )

    print("\nConfusion Matrix - DEV:")

    print(
        dev_cm
    )

    print("\nFormat:")

    print(
        "[[TN, FP],"
    )

    print(
        " [FN, TP]]"
    )

    # ========================================================
    # MONITOR LAYER WEIGHTS
    # ========================================================

    for name, p in extra_named:
        delta = (p.detach() - init_extra[name]).abs().max().item()
        print(f"\n{name}: max |delta| dari init = {delta:.6f}")

        if p.ndim == 1:
            w = torch.softmax(p.detach(), dim=0)
            print(
                "  alpha (softmax):",
                [round(x, 4) for x in w.tolist()]
            )

    # ========================================================
    # CHECKPOINT
    # ========================================================

    if avg_dev_loss < best_dev_loss:

        best_dev_loss = avg_dev_loss
        best_epoch = epoch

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

                "batch_size":
                    BATCH_SIZE,

                "learning_rate":
                    LEARNING_RATE,

                "layer_weight_lr":
                    LAYER_WEIGHT_LR if extra_params else None,

                "class_weighted":
                    False,

                "rawboost":
                    False,

                "train_dataset":
                    "train_balanced.csv",

                "train_bonafide":
                    int(train_bonafide),

                "train_spoof":
                    int(train_spoof)
            },
            CHECKPOINT_PATH
        )

        print(
            "\n*** BEST CHECKPOINT SAVED ***"
        )

        print(
            CHECKPOINT_PATH
        )

        print(
            f"Best Dev Loss: "
            f"{best_dev_loss:.6f}"
        )


# ============================================================
# FINISHED
# ============================================================

print("\n" + "=" * 70)
print("TRAINING SELESAI")
print("=" * 70)

print(
    f"\nBest Epoch   : {best_epoch}"
)

print(
    f"Best Dev Loss: "
    f"{best_dev_loss:.6f}"
)

print(
    f"Checkpoint   : "
    f"{CHECKPOINT_PATH}"
)

print("\nTraining configuration:")

print(
    "- Train       : 500 bonafide + 500 spoof"
)

print(
    "- RawBoost    : OFF"
)

print(
    "- Dev         : RawBoost OFF"
)

print(
    f"- Aggregation : {AGGREGATION} ({NUM_LAYERS} layers)"
)

print(
    "- XLS-R       : Frozen"
)

print(
    "- LCNN        : Trainable"
)

if extra_named:
    print(
        f"- Layer weights: Trainable (lr={LAYER_WEIGHT_LR})"
    )

print(
    "- Batch size  : 8"
)

print(
    "- Loss        : CrossEntropyLoss"
)

print(
    "- Class weight: OFF"
)