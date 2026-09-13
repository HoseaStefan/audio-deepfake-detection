import torch
import torch.nn as nn


def get_transformer_layers(hidden_states):
    """
    Ambil hanya Transformer layers.

    hidden_states:
        hidden_states[0]  = representation sebelum Transformer
        hidden_states[1]  = Transformer layer 1
        ...
        hidden_states[24] = Transformer layer 24

    Return:
        list tensor layer 1 sampai 24
    """

    return list(hidden_states[1:])


def last_layer(hidden_states, layer=24):
    """
    Last Layer Aggregation.

    Contoh:
        layer=24 -> menggunakan Transformer layer 24.

    Output:
        [batch, time, hidden_dim]
    """

    if layer < 1 or layer > 24:
        raise ValueError(
            "layer harus berada pada range 1 sampai 24."
        )

    return hidden_states[layer]


def mean_pooling(hidden_states, num_layers):
    """
    Mean Pooling antar Transformer layers.

    Contoh:
        num_layers=6
            -> mean layer 1 sampai 6

        num_layers=12
            -> mean layer 1 sampai 12

        num_layers=18
            -> mean layer 1 sampai 18

        num_layers=24
            -> mean layer 1 sampai 24

    Output:
        [batch, time, hidden_dim]
    """

    if num_layers not in [6, 12, 18, 24]:
        raise ValueError(
            "num_layers harus salah satu dari: 6, 12, 18, 24."
        )

    layers = hidden_states[1:num_layers + 1]

    stacked = torch.stack(
        layers,
        dim=0,
    )

    return torch.mean(
        stacked,
        dim=0,
    )


class WeightedSum(nn.Module):
    """
    Weighted Sum antar Transformer layers.

    Bobot layer dibuat learnable.

    Untuk N layer:
        score_i = learnable weight

    Bobot dinormalisasi menggunakan softmax sehingga:

        sum(weights) = 1

    """

    def __init__(self, num_layers):
        super().__init__()

        if num_layers not in [6, 12, 18, 24]:
            raise ValueError(
                "num_layers harus salah satu dari: 6, 12, 18, 24."
            )

        self.num_layers = num_layers

        self.layer_weights = nn.Parameter(
            torch.zeros(num_layers)
        )

    def forward(self, hidden_states):
        """
        Input:
            hidden_states:
                tuple 25 hidden states

        Output:
            [batch, time, hidden_dim]
        """

        layers = hidden_states[
            1:self.num_layers + 1
        ]

        stacked = torch.stack(
            layers,
            dim=0,
        )

        weights = torch.softmax(
            self.layer_weights,
            dim=0,
        )

        weights = weights.view(
            self.num_layers,
            1,
            1,
            1,
        )

        weighted = stacked * weights

        return weighted.sum(dim=0)

    def get_weights(self):
        """
        Mengambil bobot layer yang sudah dinormalisasi.
        """

        return torch.softmax(
            self.layer_weights,
            dim=0,
        ).detach()


if __name__ == "__main__":
    from pathlib import Path
    import pandas as pd

    from preprocessing import preprocess_audio
    from xlsr import XLSRFeatureExtractor

    print("=" * 70)
    print("AGGREGATION TEST")
    print("=" * 70)

    project_root = Path(__file__).resolve().parent.parent

    csv_file = project_root / "dataset" / "train.csv"

    df = pd.read_csv(csv_file)

    audio_path = df.iloc[0]["file_path"]

    print("\nAudio:")
    print(audio_path)

    # ---------------------------------------------------------------
    # PREPROCESSING
    # ---------------------------------------------------------------

    waveform = preprocess_audio(
        audio_path
    )

    print("\nWaveform:")
    print(tuple(waveform.shape))

    # ---------------------------------------------------------------
    # XLS-R
    # ---------------------------------------------------------------

    extractor = XLSRFeatureExtractor(
        device="cpu"
    )

    print("\nExtracting XLS-R hidden states...")

    hidden_states = extractor.extract(
        waveform
    )

    print(
        "Jumlah hidden states:",
        len(hidden_states)
    )

    # ---------------------------------------------------------------
    # LAST LAYER
    # ---------------------------------------------------------------

    print("\n" + "-" * 70)
    print("1. LAST LAYER")
    print("-" * 70)

    last = last_layer(
        hidden_states,
        layer=24,
    )

    print("Layer : 24")
    print("Shape :", tuple(last.shape))

    # ---------------------------------------------------------------
    # MEAN POOLING
    # ---------------------------------------------------------------

    print("\n" + "-" * 70)
    print("2. MEAN POOLING")
    print("-" * 70)

    for num_layers in [6, 12, 18, 24]:

        mean_feature = mean_pooling(
            hidden_states,
            num_layers=num_layers,
        )

        print(
            f"Mean {num_layers:02d} layers:",
            tuple(mean_feature.shape)
        )

    # ---------------------------------------------------------------
    # WEIGHTED SUM
    # ---------------------------------------------------------------

    print("\n" + "-" * 70)
    print("3. WEIGHTED SUM")
    print("-" * 70)

    for num_layers in [6, 12, 18, 24]:

        weighted_module = WeightedSum(
            num_layers=num_layers
        )

        weighted_feature = weighted_module(
            hidden_states
        )

        weights = weighted_module.get_weights()

        print(
            f"Weighted {num_layers:02d} layers:",
            tuple(weighted_feature.shape)
        )

        print(
            "  Jumlah bobot:",
            weights.sum().item()
        )

        print(
            "  Bobot min   :",
            weights.min().item()
        )

        print(
            "  Bobot max   :",
            weights.max().item()
        )

    # ---------------------------------------------------------------
    # CHECK
    # ---------------------------------------------------------------

    assert last.shape == (1, 299, 1024)

    for num_layers in [6, 12, 18, 24]:

        feature = mean_pooling(
            hidden_states,
            num_layers,
        )

        assert feature.shape == (1, 299, 1024)

        weighted_module = WeightedSum(
            num_layers
        )

        feature = weighted_module(
            hidden_states
        )

        assert feature.shape == (1, 299, 1024)

    print("\n" + "=" * 70)
    print("SEMUA AGGREGATION BERHASIL")
    print("=" * 70)