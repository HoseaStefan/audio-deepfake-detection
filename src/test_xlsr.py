from pathlib import Path

import pandas as pd
import torch
import torchaudio
import torch_directml

from transformers import AutoFeatureExtractor, Wav2Vec2Model


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CSV_FILE = (
    PROJECT_ROOT
    / "dataset"
    / "dev.csv"
)

MODEL_NAME = "facebook/wav2vec2-xls-r-300m"

SAMPLE_RATE = 16000


# ============================================================
# DEVICE
# ============================================================

device = torch_directml.device()

print("=" * 70)
print("XLS-R 300M TEST")
print("=" * 70)

print("PyTorch version :", torch.__version__)
print("Device          :", device)
print("Model           :", MODEL_NAME)


# ============================================================
# LOAD DATASET
# ============================================================

if not CSV_FILE.exists():
    raise FileNotFoundError(
        f"CSV tidak ditemukan:\n{CSV_FILE}"
    )

df = pd.read_csv(CSV_FILE)

print("\nJumlah data:", len(df))

if len(df) == 0:
    raise ValueError("Dataset kosong.")


# ============================================================
# SELECT ONE AUDIO
# ============================================================

row = df.iloc[0]

audio_path = row["file_path"]
label = row["label"]

print("\nAudio:")
print("File ID :", row["file_id"])
print("File    :", audio_path)
print("Label   :", label)


# ============================================================
# LOAD AUDIO
# ============================================================

print("\nMembaca audio...")

waveform, sample_rate = torchaudio.load(audio_path)

print("Original sample rate :", sample_rate)
print("Original shape       :", waveform.shape)


# ============================================================
# STEREO -> MONO
# ============================================================

if waveform.shape[0] > 1:
    waveform = waveform.mean(
        dim=0,
        keepdim=True
    )

print("After mono           :", waveform.shape)


# ============================================================
# RESAMPLE -> 16 kHz
# ============================================================

if sample_rate != SAMPLE_RATE:

    print(
        f"Resampling {sample_rate} Hz "
        f"-> {SAMPLE_RATE} Hz"
    )

    resampler = torchaudio.transforms.Resample(
        orig_freq=sample_rate,
        new_freq=SAMPLE_RATE
    )

    waveform = resampler(waveform)

    sample_rate = SAMPLE_RATE


print("Final sample rate    :", sample_rate)
print("Final waveform shape :", waveform.shape)

audio = waveform.squeeze(0)


# ============================================================
# LOAD FEATURE EXTRACTOR
# ============================================================

print("\nLoading feature extractor...")

feature_extractor = AutoFeatureExtractor.from_pretrained(
    MODEL_NAME
)


# ============================================================
# LOAD XLS-R
# ============================================================

print("\nLoading XLS-R 300M...")
print("Pertama kali akan membutuhkan waktu karena model")
print("harus di-download dari Hugging Face.")

xlsr = Wav2Vec2Model.from_pretrained(
    MODEL_NAME
)

xlsr = xlsr.to(device)

xlsr.eval()


# ============================================================
# PREPARE INPUT
# ============================================================

print("\nPreparing input...")

inputs = feature_extractor(
    audio.numpy(),
    sampling_rate=SAMPLE_RATE,
    return_tensors="pt"
)

inputs = {
    key: value.to(device)
    for key, value in inputs.items()
}


print("Input keys:")

for key, value in inputs.items():
    print(
        f"  {key}: "
        f"shape={value.shape}, "
        f"device={value.device}"
    )


# ============================================================
# FORWARD XLS-R
# ============================================================

print("\nRunning XLS-R...")
print("Mohon tunggu...")

with torch.no_grad():

    outputs = xlsr(
        **inputs,
        output_hidden_states=True
    )


# ============================================================
# CHECK OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("XLS-R OUTPUT")
print("=" * 70)

print("Output type:",
      type(outputs))

hidden_states = outputs.hidden_states

print(
    "Jumlah hidden states:",
    len(hidden_states)
)


# ============================================================
# PRINT ALL HIDDEN LAYERS
# ============================================================

print("\nHidden layer shapes:")

for i, hidden in enumerate(hidden_states):

    print(
        f"Index {i:2d}: "
        f"{tuple(hidden.shape)}"
    )


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)

print(
    "Jumlah hidden states :",
    len(hidden_states)
)

print(
    "Transformer layers   :",
    len(hidden_states) - 1
)

print(
    "Last hidden shape    :",
    tuple(hidden_states[-1].shape)
)

print(
    "\nXLS-R test selesai."
)