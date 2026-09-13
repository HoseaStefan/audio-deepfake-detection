import torch
import torch.nn as nn


class MFM(nn.Module):
    """
    Max-Feature-Map layer.

    Input:
        [B, 2*C, ...]

    Output:
        [B, C, ...]

    Dua feature map yang berpasangan akan dibandingkan
    dan nilai maksimum dipilih.
    """

    def __init__(self):
        super().__init__()

    def forward(self, x):
        if x.shape[1] % 2 != 0:
            raise ValueError(
                "Jumlah channel input MFM harus genap."
            )

        channels = x.shape[1] // 2

        x1 = x[:, :channels, ...]
        x2 = x[:, channels:, ...]

        output = torch.maximum(x1, x2)

        return output


if __name__ == "__main__":
    print("=" * 70)
    print("MFM TEST")
    print("=" * 70)

    # ---------------------------------------------------------------
    # TEST 1
    # ---------------------------------------------------------------

    print("\nTEST 1: 8 channels -> 4 channels")

    x = torch.tensor([
        [
            [1.0, 2.0, 3.0],
            [4.0, 1.0, 2.0],
            [5.0, 2.0, 1.0],
            [1.0, 8.0, 2.0],
            [2.0, 1.0, 4.0],
            [3.0, 5.0, 1.0],
            [1.0, 9.0, 3.0],
            [7.0, 1.0, 6.0],
        ]
    ])

    print("Input shape :", tuple(x.shape))

    mfm = MFM()

    y = mfm(x)

    print("Output shape:", tuple(y.shape))

    print("\nInput:")
    print(x)

    print("\nOutput:")
    print(y)

    # ---------------------------------------------------------------
    # TEST 2
    # ---------------------------------------------------------------

    print("\n" + "-" * 70)
    print("TEST 2: Random tensor")
    print("-" * 70)

    x_random = torch.randn(
        2,
        128,
        299,
    )

    y_random = mfm(x_random)

    print("Input shape :", tuple(x_random.shape))
    print("Output shape:", tuple(y_random.shape))

    assert y_random.shape == (
        2,
        64,
        299,
    )

    # ---------------------------------------------------------------
    # TEST 3
    # ---------------------------------------------------------------

    print("\n" + "-" * 70)
    print("TEST 3: MFM harus mempertahankan dimensi temporal")
    print("-" * 70)

    x_random = torch.randn(
        1,
        256,
        299,
    )

    y_random = mfm(x_random)

    print("Input shape :", tuple(x_random.shape))
    print("Output shape:", tuple(y_random.shape))

    assert y_random.shape == (
        1,
        128,
        299,
    )

    # ---------------------------------------------------------------
    # SELESAI
    # ---------------------------------------------------------------

    print("\n" + "=" * 70)
    print("SEMUA MFM TEST BERHASIL")
    print("=" * 70)