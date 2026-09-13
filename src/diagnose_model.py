import os
import sys
import torch
from torch.utils.data import DataLoader

sys.path.append(
    os.path.dirname(os.path.abspath(__file__))
)

from dataset import ASVspoofDataset
from model import AntiSpoofingModel


# ============================================================
# CONFIG
# ============================================================

DATASET_CSV = r"C:\TugasAkhir\dataset\dev.csv"

CHECKPOINT = r"C:\TugasAkhir\checkpoints\best_last_24.pt"

DEVICE = torch.device("cpu")

BATCH_SIZE = 1


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("MODEL DIAGNOSTIC")
    print("=" * 70)

    # --------------------------------------------------------
    # DATASET
    # --------------------------------------------------------

    print("\nLoading development dataset...")

    dataset = ASVspoofDataset(
        DATASET_CSV,
        use_rawboost=False
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    print(
        f"Dev samples: {len(dataset)}"
    )


    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    print("\nLoading model...")

    model = AntiSpoofingModel(
        aggregation="last",
        num_layers=24
    )

    model.to(DEVICE)


    # --------------------------------------------------------
    # CHECKPOINT
    # --------------------------------------------------------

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

    print("Checkpoint loaded.")


    # --------------------------------------------------------
    # STORAGE
    # --------------------------------------------------------

    bonafide_scores = []
    spoof_scores = []

    bonafide_logits = []
    spoof_logits = []


    # --------------------------------------------------------
    # INFERENCE
    # --------------------------------------------------------

    print("\nRunning diagnostic...")

    with torch.no_grad():

        for i, (
            waveform,
            target,
            file_id,
            label
        ) in enumerate(loader):

            waveform = waveform.to(DEVICE)

            logits = model(
                waveform
            )

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            spoof_probability = (
                probabilities[0, 1].item()
            )


            logit0 = (
                logits[0, 0].item()
            )

            logit1 = (
                logits[0, 1].item()
            )


            if target.item() == 0:

                bonafide_scores.append(
                    spoof_probability
                )

                bonafide_logits.append(
                    (logit0, logit1)
                )

            else:

                spoof_scores.append(
                    spoof_probability
                )

                spoof_logits.append(
                    (logit0, logit1)
                )


            if (i + 1) % 100 == 0:

                print(
                    f"Processed "
                    f"{i + 1}/{len(loader)}"
                )


    # --------------------------------------------------------
    # HELPER
    # --------------------------------------------------------

    def print_statistics(
        name,
        values
    ):

        values = torch.tensor(
            values,
            dtype=torch.float32
        )

        print(
            f"\n{name}"
        )

        print(
            f"Count  : {len(values)}"
        )

        print(
            f"Min    : {values.min().item():.6f}"
        )

        print(
            f"Mean   : {values.mean().item():.6f}"
        )

        print(
            f"Median : {values.median().item():.6f}"
        )

        print(
            f"Max    : {values.max().item():.6f}"
        )

        print(
            f"Std    : {values.std().item():.6f}"
        )


    # --------------------------------------------------------
    # SCORE STATISTICS
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("SPOOF SCORE STATISTICS")
    print("=" * 70)

    print_statistics(
        "BONAFIDE",
        bonafide_scores
    )

    print_statistics(
        "SPOOF",
        spoof_scores
    )


    # --------------------------------------------------------
    # LOGIT STATISTICS
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("EXAMPLE LOGITS")
    print("=" * 70)


    print("\nFirst 10 BONAFIDE logits:")

    for x in bonafide_logits[:10]:

        print(
            f"class0={x[0]: .6f} "
            f"class1={x[1]: .6f}"
        )


    print("\nFirst 10 SPOOF logits:")

    for x in spoof_logits[:10]:

        print(
            f"class0={x[0]: .6f} "
            f"class1={x[1]: .6f}"
        )


    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("DIAGNOSTIC SELESAI")
    print("=" * 70)


if __name__ == "__main__":
    main()

