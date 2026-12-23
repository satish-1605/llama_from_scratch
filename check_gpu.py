
import torch
import psutil

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

print(
    "System RAM:",
    round(psutil.virtual_memory().total / (1024**3), 2),
    "GB"
)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

    print(
        "GPU VRAM:",
        round(
            torch.cuda.get_device_properties(0).total_memory
            / (1024**3),
            2
        ),
        "GB"
    )
else:
    print("GPU: Not available to PyTorch")
