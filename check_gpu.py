# check_gpu.py
import torch

print(f"PyTorch version: {torch.__version__}")
print("-" * 30)
is_cuda_available = torch.cuda.is_available()
print(f"Is CUDA available? -> {is_cuda_available}")

if is_cuda_available:
    print(f"Number of GPUs: {torch.cuda.device_count()}")
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")
else:
    print("\nCUDA is not available. This means you likely have the CPU-only version of PyTorch installed.")
    print("Please follow the instructions in the next section to fix this.")