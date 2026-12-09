import torch

print("=" * 50)
print("XAI-Guard | Device Verification")
print("=" * 50)

print("PyTorch Version:", torch.__version__)

if torch.cuda.is_available():
    device = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0))

elif hasattr(torch, "xpu") and torch.xpu.is_available():
    device = torch.device("xpu")
    print("GPU:", torch.xpu.get_device_name(0))

else:
    device = torch.device("cpu")

print("Selected Device:", device)

# Forward computation
x = torch.randn(
    512, 512,
    device=device,
    requires_grad=True
)

output = (x @ x.T).mean()

print("Forward Pass: SUCCESS")

# Backward computation
output.backward()

assert x.grad is not None
assert torch.isfinite(x.grad).all().item()

if device.type == "xpu":
    torch.xpu.synchronize()
elif device.type == "cuda":
    torch.cuda.synchronize()

print("Backward Pass: SUCCESS")
print("Gradient Device:", x.grad.device)
print("Gradient Validation: SUCCESS")

print("=" * 50)
print("Device verification completed.")