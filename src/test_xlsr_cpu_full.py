from pathlib import Path

import pandas as pd
import torch
import torchaudio

from transformers import AutoFeatureExtractor, Wav2Vec2Model


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_FILE = PROJECT_ROOT / "dataset" / "dev.csv"

MODEL_NAME = "facebook/wav2vec2-xls-r-300m"
SAMPLE_RATE = 16000


print("=" * 70)
print("XLS-R 300M CPU FULL AUDIO TEST")
print("=" * 70)

print("PyTorch version :", torch.__version__)
print("Device          : CPU")
print("Model           :", MODEL_NAME)


# ------------------------------------------------------------
# 1. Load dataset
# ------------------------------------------------------------

if not CSV_FILE.exists():
    raise FileNotFoundError(
        f"CSV tidak ditemukan:\n{CSV_FILE}"
    )

df = pd.read_csv(CSV_FILE)

print("\nJumlah data:", len(df))

row = df.iloc[0]

audio_path = row["file_path"]

print("\nAudio:")
print("File ID :", row["file_id"])
print("File    :", audio_path)
print("Label   :", row["label"])


# ------------------------------------------------------------
# 2. Load audio
# ------------------------------------------------------------

print("\nMembaca audio...")

waveform, sample_rate = torchaudio.load(audio_path)

print("Original sample rate :", sample_rate)
print("Original shape       :", waveform.shape)

if waveform.shape[0] > 1:
    waveform = waveform.mean(
        dim=0,
        keepdim=True
    )

if sample_rate != SAMPLE_RATE:
    print(
        f"Resampling {sample_rate} Hz -> {SAMPLE_RATE} Hz"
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

duration = len(audio) / SAMPLE_RATE

print(f"Duration             : {duration:.4f} seconds")


# ------------------------------------------------------------
# 3. Feature extractor
# ------------------------------------------------------------

print("\nLoading feature extractor...")

feature_extractor = AutoFeatureExtractor.from_pretrained(
    MODEL_NAME
)


# ------------------------------------------------------------
# 4. Load XLS-R
# ------------------------------------------------------------

print("\nLoading XLS-R 300M...")

xlsr = Wav2Vec2Model.from_pretrained(
    MODEL_NAME
)

xlsr.eval()

print("Model berhasil dimuat.")


# ------------------------------------------------------------
# 5. Prepare input
# ------------------------------------------------------------

print("\nPreparing input...")

inputs = feature_extractor(
    audio.numpy(),
    sampling_rate=SAMPLE_RATE,
    return_tensors="pt"
)

for key, value in inputs.items():
    print(
        f"  {key}: "
        f"shape={tuple(value.shape)}, "
        f"device={value.device}"
    )


# ------------------------------------------------------------
# 6. Forward
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("RUNNING XLS-R CPU")
print("=" * 70)

print("Mohon tunggu...")
print("Audio TIDAK dipotong.")


with torch.no_grad():
    outputs = xlsr(
        **inputs,
        output_hidden_states=True
    )


print("\nForward pass BERHASIL!")


# ------------------------------------------------------------
# 7. Hidden states
# ------------------------------------------------------------

hidden_states = outputs.hidden_states

print("\n" + "=" * 70)
print("HIDDEN STATES")
print("=" * 70)

print("Jumlah hidden states:", len(hidden_states))

for i, hidden in enumerate(hidden_states):

    print(
        f"Index {i:2d}: "
        f"shape={tuple(hidden.shape)}"
    )


# ------------------------------------------------------------
# 8. Memory estimation
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("MEMORY ESTIMATION")
print("=" * 70)

total_elements = 0

for hidden in hidden_states:
    total_elements += hidden.numel()

bytes_used = total_elements * 4
mb_used = bytes_used / (1024 ** 2)

print(
    f"Total hidden-state elements : {total_elements:,}"
)

print(
    f"Approx. FP32 memory         : {mb_used:.2f} MB"
)


print("\n" + "=" * 70)
print("TEST BERHASIL")
print("=" * 70)