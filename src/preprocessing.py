from pathlib import Path

import torch
import torchaudio


TARGET_SAMPLE_RATE = 16000
TARGET_DURATION = 6.0
TARGET_LENGTH = int(TARGET_SAMPLE_RATE * TARGET_DURATION)


def load_audio(audio_path):
    """
    Load audio, convert to mono, resample to 16 kHz.
    Output shape: [num_samples]
    """

    waveform, sample_rate = torchaudio.load(audio_path)

    # Convert stereo -> mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample if necessary
    if sample_rate != TARGET_SAMPLE_RATE:
        waveform = torchaudio.functional.resample(
            waveform,
            sample_rate,
            TARGET_SAMPLE_RATE,
        )

    waveform = waveform.squeeze(0)

    return waveform


def pad_or_truncate(waveform, target_length=TARGET_LENGTH):
    """
    Make audio length exactly target_length.
    """

    current_length = waveform.shape[0]

    if current_length < target_length:
        padding_length = target_length - current_length

        waveform = torch.nn.functional.pad(
            waveform,
            (0, padding_length),
        )

    elif current_length > target_length:
        waveform = waveform[:target_length]

    return waveform


def preprocess_audio(audio_path):
    """
    Complete preprocessing:
    1. Load
    2. Mono
    3. Resample to 16 kHz
    4. Pad/truncate to 6 seconds
    """

    waveform = load_audio(audio_path)
    waveform = pad_or_truncate(waveform)

    return waveform


if __name__ == "__main__":
    print("=" * 70)
    print("PREPROCESSING TEST")
    print("=" * 70)

    test_file = (
        Path(__file__).resolve().parent.parent
        / "dataset"
        / "train.csv"
    )

    import pandas as pd

    df = pd.read_csv(test_file)

    audio_path = df.iloc[0]["file_path"]

    print("\nAudio:")
    print(audio_path)

    waveform = preprocess_audio(audio_path)

    print("\nOutput:")
    print("Shape       :", tuple(waveform.shape))
    print("Sample rate :", TARGET_SAMPLE_RATE)
    print("Duration    :", waveform.shape[0] / TARGET_SAMPLE_RATE, "seconds")
    print("Min         :", waveform.min().item())
    print("Max         :", waveform.max().item())

    print("\nExpected:")
    print("Shape       :", (TARGET_LENGTH,))
    print("Duration    :", TARGET_DURATION, "seconds")

    print("\n" + "=" * 70)
    print("PREPROCESSING TEST SELESAI")
    print("=" * 70)