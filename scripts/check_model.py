import json
import torch

from xai_guard.config import (
    DEVICE,
    MODEL_CHECKPOINT,
    MODEL_REPORT,
    IMAGE_SIZE,
    THRESHOLD,
    CLASS_TO_IDX,
    MEAN,
    STD,
    synchronize_device
)

from xai_guard.model import load_model

print("=" * 60)
print("XAI-Guard | Model Verification")
print("=" * 60)

# Verify checkpoint metadata
checkpoint = torch.load(
    MODEL_CHECKPOINT,
    map_location="cpu",
    weights_only=True
)

print("Architecture:", checkpoint["architecture"])
print("Checkpoint Epoch:", checkpoint["epoch"])
print("Class Mapping:", checkpoint["class_to_idx"])

assert checkpoint["epoch"] == 25
assert checkpoint["image_size"] == IMAGE_SIZE
assert checkpoint["class_to_idx"] == CLASS_TO_IDX

torch.testing.assert_close(
    torch.tensor(checkpoint["mean"]),
    torch.tensor(MEAN)
)

torch.testing.assert_close(
    torch.tensor(checkpoint["std"]),
    torch.tensor(STD)
)

# Verify model report
with open(MODEL_REPORT, "r") as file:
    report = json.load(file)

assert abs(float(report["threshold"]) - THRESHOLD) < 1e-8

print("Checkpoint Metadata: VERIFIED")

del checkpoint

# Load trained model
model = load_model()

print("Model Loading: SUCCESS")
print("Model Device:", next(model.parameters()).device)
print("Evaluation Mode:", not model.training)

total_params = sum(
    p.numel() for p in model.parameters()
)

trainable_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print(f"Total Parameters: {total_params:,}")
print(f"Trainable Parameters: {trainable_params:,}")

# Test forward pass
dummy_input = torch.randn(
    1, 3, IMAGE_SIZE, IMAGE_SIZE,
    device=DEVICE
)

with torch.inference_mode():

    logits = model(dummy_input)

    probabilities = torch.softmax(logits, dim=1)

synchronize_device()

assert logits.shape == (1, 2)
assert torch.isfinite(logits).all().item()

print("Output Shape:", logits.shape)
print("Probabilities:", probabilities.cpu().tolist())
print("Forward Pass: SUCCESS")

# Test gradient computation for explainability
dummy_input = dummy_input.detach().requires_grad_(True)

logits = model(dummy_input)

score = logits[0, 1]

gradient = torch.autograd.grad(
    score,
    dummy_input
)[0]

synchronize_device()

assert gradient is not None
assert torch.isfinite(gradient).all().item()

print("Gradient Shape:", gradient.shape)
print("Gradient Computation: SUCCESS")

print("=" * 60)
print("Model verification completed successfully!")