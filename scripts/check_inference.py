import numpy as np
from PIL import Image

from xai_guard.inference import InferenceEngine
from xai_guard.preprocessing import image_to_tensor

print("=" * 60)
print("XAI-Guard | Inference Verification")
print("=" * 60)

engine = InferenceEngine()

# Synthetic image to test the pipeline
rng = np.random.default_rng(42)

image = Image.fromarray(
    rng.integers(
        0, 256,
        size=(350, 280, 3),
        dtype=np.uint8
    )
)

tensor = image_to_tensor(image)

print("Original Image Size:", image.size)
print("Actual Tensor Shape:", tensor.shape)
print("Tensor Dimensions:", tensor.ndim)
print("Tensor Data Type:", tensor.dtype)

assert tensor.shape == (1, 3, 224, 224), (
    f"Unexpected tensor shape: {tensor.shape}"
)

print("Preprocessing: SUCCESS")
print("Tensor Shape:", tensor.shape)

standard_result = engine.predict_image(
    image,
    tta=False
)

tta_result = engine.predict_image(
    image,
    tta=True
)

print("\nStandard Inference:")
print(standard_result)

print("\nTTA Inference:")
print(tta_result)

for result in [standard_result, tta_result]:

    assert abs(
        result["probability_all"]
        + result["probability_hem"]
        - 1.0
    ) < 1e-5

    assert result["prediction"] == int(
        result["probability_all"] >= engine.threshold
    )

print("\nProbability Validation: SUCCESS")
print("Threshold Validation: SUCCESS")
print("Inference Pipeline: SUCCESS")