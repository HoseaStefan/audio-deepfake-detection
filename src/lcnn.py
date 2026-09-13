import torch
import torch.nn as nn

from mfm import MFM


class LCNN(nn.Module):
    """
    Lightweight Convolutional Neural Network (LCNN)
    dengan Max-Feature-Map (MFM).

    Input:
        [B, T, 1024]

    Output:
        [B, 2]

    B = batch size
    T = jumlah frame
    1024 = hidden dimension XLS-R
    """

    def __init__(self, num_classes=2):
        super().__init__()

        # ============================================================
        # BLOCK 1
        # Input  : [B, 1024, T]
        # Conv   : 1024 -> 256
        # MFM    : 256 -> 128
        # Pool   : T -> T/2
        # ============================================================
        self.conv1 = nn.Conv1d(
            in_channels=1024,
            out_channels=256,
            kernel_size=3,
            stride=1,
            padding=1
        )
        self.mfm1 = MFM()
        self.pool1 = nn.MaxPool1d(
            kernel_size=2,
            stride=2
        )

        # ============================================================
        # BLOCK 2
        # Input  : [B, 128, T/2]
        # Conv   : 128 -> 256
        # MFM    : 256 -> 128
        # Pool   : T/2 -> T/4
        # ============================================================
        self.conv2 = nn.Conv1d(
            in_channels=128,
            out_channels=256,
            kernel_size=3,
            stride=1,
            padding=1
        )
        self.mfm2 = MFM()
        self.pool2 = nn.MaxPool1d(
            kernel_size=2,
            stride=2
        )

        # ============================================================
        # BLOCK 3
        # Input  : [B, 128, T/4]
        # Conv   : 128 -> 512
        # MFM    : 512 -> 256
        # Pool   : T/4 -> T/8
        # ============================================================
        self.conv3 = nn.Conv1d(
            in_channels=128,
            out_channels=512,
            kernel_size=3,
            stride=1,
            padding=1
        )
        self.mfm3 = MFM()
        self.pool3 = nn.MaxPool1d(
            kernel_size=2,
            stride=2
        )

        # ============================================================
        # BLOCK 4
        # Input  : [B, 256, T/8]
        # Conv   : 256 -> 512
        # MFM    : 512 -> 256
        # Pool   : T/8 -> T/16
        # ============================================================
        self.conv4 = nn.Conv1d(
            in_channels=256,
            out_channels=512,
            kernel_size=3,
            stride=1,
            padding=1
        )
        self.mfm4 = MFM()
        self.pool4 = nn.MaxPool1d(
            kernel_size=2,
            stride=2
        )

        # ============================================================
        # GLOBAL POOLING
        # [B, 256, T/16]
        # ->
        # [B, 256, 1]
        # ->
        # [B, 256]
        # ============================================================
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        # ============================================================
        # FULLY CONNECTED
        # 256 -> 128
        # MFM 128 -> 64
        # ============================================================
        self.fc1 = nn.Linear(
            in_features=256,
            out_features=128
        )

        self.mfm_fc = MFM()

        # ============================================================
        # OUTPUT
        # 64 -> 2
        #
        # Output berupa logits.
        # Jangan gunakan Softmax di sini karena training
        # akan menggunakan CrossEntropyLoss.
        # ============================================================
        self.fc2 = nn.Linear(
            in_features=64,
            out_features=num_classes
        )

    def forward(self, x):
        """
        Forward pass.

        Input:
            x: [B, T, 1024]

        Output:
            logits: [B, 2]
        """

        # ------------------------------------------------------------
        # XLS-R menghasilkan [B, T, 1024]
        # Conv1d membutuhkan [B, C, T]
        # ------------------------------------------------------------
        x = x.transpose(1, 2)

        # ------------------------------------------------------------
        # Block 1
        # ------------------------------------------------------------
        x = self.conv1(x)
        x = self.mfm1(x)
        x = self.pool1(x)

        # ------------------------------------------------------------
        # Block 2
        # ------------------------------------------------------------
        x = self.conv2(x)
        x = self.mfm2(x)
        x = self.pool2(x)

        # ------------------------------------------------------------
        # Block 3
        # ------------------------------------------------------------
        x = self.conv3(x)
        x = self.mfm3(x)
        x = self.pool3(x)

        # ------------------------------------------------------------
        # Block 4
        # ------------------------------------------------------------
        x = self.conv4(x)
        x = self.mfm4(x)
        x = self.pool4(x)

        # ------------------------------------------------------------
        # Global Average Pooling
        # ------------------------------------------------------------
        x = self.global_pool(x)

        # [B, 256, 1] -> [B, 256]
        x = x.squeeze(-1)

        # ------------------------------------------------------------
        # Fully Connected
        # ------------------------------------------------------------
        x = self.fc1(x)

        # [B, 128] -> [B, 64]
        x = self.mfm_fc(x)

        # ------------------------------------------------------------
        # Classification
        # ------------------------------------------------------------
        logits = self.fc2(x)

        return logits


if __name__ == "__main__":

    print("=" * 70)
    print("LCNN TEST")
    print("=" * 70)

    # ================================================================
    # TEST 1
    # ================================================================
    print("\nTEST 1: Input XLS-R")

    batch_size = 1
    time_steps = 299
    hidden_dim = 1024

    x = torch.randn(
        batch_size,
        time_steps,
        hidden_dim
    )

    print("Input shape :", tuple(x.shape))

    model = LCNN(num_classes=2)

    with torch.no_grad():
        output = model(x)

    print("Output shape:", tuple(output.shape))
    print("Output      :", output)

    assert output.shape == (1, 2)

    # ================================================================
    # TEST 2
    # ================================================================
    print("\n" + "-" * 70)
    print("TEST 2: Batch size 2")

    x = torch.randn(
        2,
        299,
        1024
    )

    print("Input shape :", tuple(x.shape))

    with torch.no_grad():
        output = model(x)

    print("Output shape:", tuple(output.shape))

    assert output.shape == (2, 2)

    # ================================================================
    # TEST 3
    # ================================================================
    print("\n" + "-" * 70)
    print("TEST 3: Cek jumlah parameter")

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Total parameter    :", total_params)
    print("Trainable parameter:", trainable_params)

    # ================================================================
    # SELESAI
    # ================================================================
    print("\n" + "=" * 70)
    print("SEMUA LCNN TEST BERHASIL")
    print("=" * 70)