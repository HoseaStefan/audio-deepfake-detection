import torch
import torch.nn as nn

from xlsr import XLSRFeatureExtractor
from aggregation import (
    last_layer,
    mean_pooling,
    WeightedSum
)
from lcnn import LCNN


class AntiSpoofingModel(nn.Module):
    """
    Model utama anti-spoofing.

    Pipeline:

        waveform
            ↓
        XLS-R 300M
            ↓
        Aggregation
            ↓
        LCNN + MFM
            ↓
        2-class logits

    Input:
        [B, 96000]

    Output:
        [B, 2]
    """

    def __init__(
        self,
        aggregation="last",
        num_layers=24,
        num_classes=2
    ):
        super().__init__()

        self.aggregation = aggregation
        self.num_layers = num_layers

        # ============================================================
        # XLS-R
        # ============================================================
        self.xlsr = XLSRFeatureExtractor()

        # XLS-R dibekukan.
        for param in self.xlsr.model.parameters():
            param.requires_grad = False

        # Pastikan mode evaluation.
        self.xlsr.model.eval()

        # ============================================================
        # WEIGHTED SUM
        #
        # Hanya dibuat jika aggregation = weighted.
        # ============================================================
        if aggregation == "weighted":
            self.weighted_sum = WeightedSum(
                num_layers=num_layers
            )
        else:
            self.weighted_sum = None

        # ============================================================
        # LCNN
        # ============================================================
        self.lcnn = LCNN(
            num_classes=num_classes
        )

    def forward(self, waveform):
        """
        Parameters
        ----------
        waveform : torch.Tensor
            Shape [B, 96000]

        Returns
        -------
        logits : torch.Tensor
            Shape [B, 2]
        """

        # ============================================================
        # 1. XLS-R
        # ============================================================
        with torch.no_grad():
            hidden_states = self.xlsr.extract(
                waveform
            )

        # ============================================================
        # 2. AGGREGATION
        # ============================================================

        if self.aggregation == "last":

            features = last_layer(
                hidden_states,
                layer=self.num_layers
            )

        elif self.aggregation == "mean":

            features = mean_pooling(
                hidden_states,
                num_layers=self.num_layers
            )

        elif self.aggregation == "weighted":

            features = self.weighted_sum(
                hidden_states
            )

        else:
            raise ValueError(
                f"Aggregation tidak dikenal: "
                f"{self.aggregation}"
            )

        # ============================================================
        # 3. LCNN
        # ============================================================
        logits = self.lcnn(
            features
        )

        return logits


if __name__ == "__main__":

    print("=" * 70)
    print("ANTI-SPOOFING MODEL TEST")
    print("=" * 70)

    # ================================================================
    # TEST 1
    # ================================================================
    print("\nTEST 1: Last Layer 24")
    print("-" * 70)

    model = AntiSpoofingModel(
        aggregation="last",
        num_layers=24
    )

    print("Aggregation :", model.aggregation)
    print("Num layers  :", model.num_layers)

    # Gunakan audio dummy 6 detik.
    waveform = torch.randn(
        1,
        96000
    )

    print("Input shape :", tuple(waveform.shape))

    with torch.no_grad():
        logits = model(waveform)

    print("Output shape:", tuple(logits.shape))
    print("Logits      :", logits)

    assert logits.shape == (1, 2)

    # ================================================================
    # TEST 2
    # ================================================================
    print("\nTEST 2: Mean Pooling 6")
    print("-" * 70)

    model = AntiSpoofingModel(
        aggregation="mean",
        num_layers=6
    )

    print("Aggregation :", model.aggregation)
    print("Num layers  :", model.num_layers)

    with torch.no_grad():
        logits = model(waveform)

    print("Output shape:", tuple(logits.shape))
    print("Logits      :", logits)

    assert logits.shape == (1, 2)

    # ================================================================
    # TEST 3
    # ================================================================
    print("\nTEST 3: Weighted Sum 6")
    print("-" * 70)

    model = AntiSpoofingModel(
        aggregation="weighted",
        num_layers=6
    )

    print("Aggregation :", model.aggregation)
    print("Num layers  :", model.num_layers)

    with torch.no_grad():
        logits = model(waveform)

    print("Output shape:", tuple(logits.shape))
    print("Logits      :", logits)

    assert logits.shape == (1, 2)

    weights = model.weighted_sum.get_weights()

    print("Weights     :", weights)
    print("Weight sum  :", weights.sum().item())

    assert weights.shape == (6,)
    assert abs(weights.sum().item() - 1.0) < 1e-5

    # ================================================================
    # TEST 4
    # ================================================================
    print("\nTEST 4: Cek XLS-R frozen")
    print("-" * 70)

    trainable_xlsr = sum(
        p.numel()
        for p in model.xlsr.model.parameters()
        if p.requires_grad
    )

    total_xlsr = sum(
        p.numel()
        for p in model.xlsr.model.parameters()
    )

    print("Total XLS-R parameter     :", total_xlsr)
    print("Trainable XLS-R parameter:", trainable_xlsr)

    assert trainable_xlsr == 0

    # ================================================================
    # TEST 5
    # ================================================================
    print("\nTEST 5: Cek LCNN trainable")
    print("-" * 70)

    trainable_lcnn = sum(
        p.numel()
        for p in model.lcnn.parameters()
        if p.requires_grad
    )

    print("Trainable LCNN parameter:", trainable_lcnn)

    assert trainable_lcnn > 0

    # ================================================================
    # SELESAI
    # ================================================================
    print("\n" + "=" * 70)
    print("SEMUA MODEL TEST BERHASIL")
    print("=" * 70)