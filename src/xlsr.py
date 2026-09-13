from pathlib import Path

import torch
from transformers import Wav2Vec2Model


MODEL_NAME = "facebook/wav2vec2-xls-r-300m"


class XLSRFeatureExtractor:
    """
    XLS-R 300M feature extractor.

    Model dijalankan di CPU dan seluruh parameter
    dibekukan (frozen).
    """

    def __init__(self, device="cpu"):
        self.device = torch.device(device)

        print("=" * 70)
        print("LOADING XLS-R 300M")
        print("=" * 70)

        print("\nModel :", MODEL_NAME)
        print("Device:", self.device)

        self.model = Wav2Vec2Model.from_pretrained(
            MODEL_NAME
        )

        self.model.to(self.device)

        # Freeze XLS-R
        self.model.eval()

        for parameter in self.model.parameters():
            parameter.requires_grad = False

        print("\nXLS-R berhasil dimuat.")
        print("Parameter frozen: YES")

    @torch.no_grad()
    def extract(self, waveform):
        """
        Extract hidden states dari XLS-R.

        Input:
            waveform: [num_samples]

        Output:
            hidden_states:
                tuple berisi 25 tensor

                hidden_states[0]
                    = representation sebelum Transformer

                hidden_states[1] ... hidden_states[24]
                    = output masing-masing Transformer layer

        Setiap tensor:
            [batch, time, hidden_dim]
        """

        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)

        waveform = waveform.to(self.device)

        outputs = self.model(
            input_values=waveform,
            output_hidden_states=True,
            return_dict=True,
        )

        return outputs.hidden_states

    @staticmethod
    def print_hidden_state_info(hidden_states):
        print("\n" + "=" * 70)
        print("HIDDEN STATES INFORMATION")
        print("=" * 70)

        print("\nJumlah hidden states:", len(hidden_states))

        for i, hidden in enumerate(hidden_states):
            print(
                f"Layer {i:02d}: "
                f"shape={tuple(hidden.shape)} "
                f"dtype={hidden.dtype}"
            )


if __name__ == "__main__":
    import pandas as pd

    from preprocessing import preprocess_audio

    print("=" * 70)
    print("XLS-R 300M FEATURE EXTRACTION TEST")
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

    print("\nPreprocessing audio...")

    waveform = preprocess_audio(audio_path)

    print("Waveform shape:", tuple(waveform.shape))

    # ---------------------------------------------------------------
    # LOAD XLS-R
    # ---------------------------------------------------------------

    extractor = XLSRFeatureExtractor(
        device="cpu"
    )

    # ---------------------------------------------------------------
    # EXTRACT
    # ---------------------------------------------------------------

    print("\nExtracting hidden states...")

    hidden_states = extractor.extract(
        waveform
    )

    # ---------------------------------------------------------------
    # INFORMATION
    # ---------------------------------------------------------------

    extractor.print_hidden_state_info(
        hidden_states
    )

    # ---------------------------------------------------------------
    # CHECK EXPECTED DIMENSION
    # ---------------------------------------------------------------

    assert len(hidden_states) == 25, (
        f"Expected 25 hidden states, "
        f"got {len(hidden_states)}"
    )

    for hidden in hidden_states:
        assert hidden.shape[0] == 1
        assert hidden.shape[2] == 1024

    print("\n" + "=" * 70)
    print("CHECK BERHASIL")
    print("=" * 70)

    print("\nExpected:")
    print("Hidden states : 25")
    print("Hidden dim    : 1024")

    print("\nActual:")
    print("Hidden states :", len(hidden_states))
    print("Hidden dim    :", hidden_states[0].shape[2])

    print("\n" + "=" * 70)
    print("XLS-R TEST SELESAI")
    print("=" * 70)