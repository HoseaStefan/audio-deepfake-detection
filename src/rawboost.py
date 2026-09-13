import torch


def rand_snr(min_snr=10.0, max_snr=30.0):
    """
    Generate random SNR dalam dB.
    """
    return torch.empty(1).uniform_(min_snr, max_snr).item()


def add_noise(signal, noise, snr_db):
    """
    Menambahkan noise ke signal berdasarkan SNR.
    """

    signal_power = torch.mean(signal ** 2)
    noise_power = torch.mean(noise ** 2)

    if noise_power <= 1e-12:
        return signal

    snr_linear = 10 ** (snr_db / 10.0)

    desired_noise_power = signal_power / snr_linear

    scale = torch.sqrt(desired_noise_power / noise_power)

    return signal + scale * noise


def convolutive_noise(
    signal,
    min_snr=10.0,
    max_snr=30.0,
):
    """
    Convolutive noise sederhana menggunakan random impulse response.
    """

    snr_db = rand_snr(min_snr, max_snr)

    kernel_size = 5

    kernel = torch.randn(
        1,
        1,
        kernel_size,
        dtype=signal.dtype,
        device=signal.device,
    )

    kernel = kernel / (
        torch.sqrt(torch.sum(kernel ** 2)) + 1e-8
    )

    x = signal.unsqueeze(0).unsqueeze(0)

    noisy = torch.nn.functional.conv1d(
        x,
        kernel,
        padding=kernel_size // 2,
    )

    noisy = noisy.squeeze(0).squeeze(0)

    noise = noisy - signal

    return add_noise(signal, noise, snr_db)


def impulsive_noise(
    signal,
    probability=0.001,
    min_snr=10.0,
    max_snr=30.0,
):
    """
    Impulsive signal-dependent additive noise.
    """

    snr_db = rand_snr(min_snr, max_snr)

    mask = (
        torch.rand_like(signal) < probability
    ).float()

    impulse = torch.randn_like(signal)

    noise = mask * impulse * torch.abs(signal)

    return add_noise(signal, noise, snr_db)


def stationary_noise(
    signal,
    min_snr=10.0,
    max_snr=30.0,
):
    """
    Stationary signal-independent additive noise.
    """

    snr_db = rand_snr(min_snr, max_snr)

    noise = torch.randn_like(signal)

    return add_noise(signal, noise, snr_db)


def rawboost(
    signal,
    use_convolutive=True,
    use_impulsive=True,
    use_stationary=True,
):
    """
    RawBoost augmentation.

    Komponen:
    1. Convolutive noise
    2. Impulsive signal-dependent additive noise
    3. Stationary signal-independent additive noise
    """

    augmented = signal.clone()

    if use_convolutive:
        augmented = convolutive_noise(augmented)

    if use_impulsive:
        augmented = impulsive_noise(augmented)

    if use_stationary:
        augmented = stationary_noise(augmented)

    # Hindari clipping berlebihan
    augmented = torch.clamp(
        augmented,
        min=-1.0,
        max=1.0,
    )

    return augmented


if __name__ == "__main__":
    from pathlib import Path
    import pandas as pd

    from preprocessing import preprocess_audio

    print("=" * 70)
    print("RAWBOOST TEST")
    print("=" * 70)

    project_root = Path(__file__).resolve().parent.parent

    csv_file = project_root / "dataset" / "train.csv"

    df = pd.read_csv(csv_file)

    audio_path = df.iloc[0]["file_path"]

    print("\nAudio:")
    print(audio_path)

    signal = preprocess_audio(audio_path)

    print("\nOriginal signal:")
    print("Shape :", tuple(signal.shape))
    print("Min   :", signal.min().item())
    print("Max   :", signal.max().item())
    print("Mean  :", signal.mean().item())
    print("Std   :", signal.std().item())

    augmented = rawboost(signal)

    print("\nRawBoost signal:")
    print("Shape :", tuple(augmented.shape))
    print("Min   :", augmented.min().item())
    print("Max   :", augmented.max().item())
    print("Mean  :", augmented.mean().item())
    print("Std   :", augmented.std().item())

    print("\nDifference:")
    difference = augmented - signal

    print("Mean absolute difference :",
          difference.abs().mean().item())

    print("Maximum absolute difference :",
          difference.abs().max().item())

    print("\n" + "=" * 70)
    print("RAWBOOST TEST SELESAI")
    print("=" * 70)