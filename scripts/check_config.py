from xai_guard.config import (
    ROOT,
    DEVICE,
    MODEL_CHECKPOINT,
    MODEL_REPORT,
    TRAIN_MANIFEST,
    VAL_MANIFEST,
    TEST_MANIFEST,
    TEST_PREDICTIONS,
    THRESHOLD,
    IMAGE_SIZE
)

print("=" * 60)
print("XAI-Guard | Configuration Verification")
print("=" * 60)

print("Project Root:", ROOT)
print("Device:", DEVICE)
print("Threshold:", THRESHOLD)
print("Image Size:", IMAGE_SIZE)

required_files = [
    MODEL_CHECKPOINT,
    MODEL_REPORT,
    TRAIN_MANIFEST,
    VAL_MANIFEST,
    TEST_MANIFEST,
    TEST_PREDICTIONS
]

missing = []

for path in required_files:
    if path.is_file():
        print(f"[OK] {path.relative_to(ROOT)}")
    else:
        print(f"[MISSING] {path}")
        missing.append(path)

if missing:
    raise FileNotFoundError(
        f"{len(missing)} required files are missing."
    )

print("=" * 60)
print("Configuration verification successful!")