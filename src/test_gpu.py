import torch


print("=" * 60)
print("PYTORCH TEST")
print("=" * 60)

print("PyTorch version :", torch.__version__)
print("CUDA available  :", torch.cuda.is_available())
print("CUDA device     :", torch.cuda.device_count())


print("\n" + "=" * 60)
print("DIRECTML TEST")
print("=" * 60)

try:

    import torch_directml

    device = torch_directml.device()

    print("DirectML device :", device)

    # Buat tensor
    x = torch.randn(
        2000,
        2000,
        device=device
    )

    y = torch.randn(
        2000,
        2000,
        device=device
    )

    # Operasi matrix multiplication
    z = torch.matmul(x, y)

    print("Tensor device   :", z.device)
    print("Tensor shape    :", z.shape)

    print("\nDirectML berhasil digunakan.")

except Exception as e:

    print("\nDirectML ERROR:")
    print(e)