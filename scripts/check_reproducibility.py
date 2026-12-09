import time
import numpy as np
import pandas as pd

from xai_guard.config import (
    TEST_PREDICTIONS,
    THRESHOLD,
    XAI_DIR,
    synchronize_device
)

from xai_guard.dataset import CNMCDataset
from xai_guard.inference import InferenceEngine

print("=" * 60)
print("XAI-Guard | Inference Reproducibility")
print("=" * 60)

dataset = CNMCDataset()
engine = InferenceEngine()

# Original Colab predictions
reference = pd.read_csv(TEST_PREDICTIONS)

print("\nReference Columns:")
print(reference.columns.tolist())

# Select 32 reproducible samples
samples = reference.sample(
    n=32,
    random_state=42
)

results = []

for i, (_, row) in enumerate(samples.iterrows(), start=1):

    dataset_index = int(row["dataset_index"])

    image = dataset.get_image(dataset_index)

    synchronize_device()
    start = time.perf_counter()

    prediction = engine.predict_image(
        image,
        tta=True
    )

    synchronize_device()
    elapsed = time.perf_counter() - start

    original_prob = float(row["probability_all"])
    local_prob = prediction["probability_all"]

    original_class = int(original_prob >= THRESHOLD)
    local_class = prediction["prediction"]

    difference = abs(original_prob - local_prob)

    results.append({
        "dataset_index": dataset_index,
        "colab_probability": original_prob,
        "local_probability": local_prob,
        "absolute_difference": difference,
        "colab_prediction": original_class,
        "local_prediction": local_class,
        "prediction_match": original_class == local_class,
        "inference_time_ms": elapsed * 1000
    })

    print(
        f"[{i:02d}/32] "
        f"Index: {dataset_index} | "
        f"Colab: {original_prob:.6f} | "
        f"Local: {local_prob:.6f} | "
        f"Diff: {difference:.6f}"
    )

results = pd.DataFrame(results)

# Reproducibility metrics
mean_diff = results["absolute_difference"].mean()
max_diff = results["absolute_difference"].max()

agreement = results["prediction_match"].mean()

rmse = np.sqrt(
    np.mean(
        (
            results["colab_probability"]
            - results["local_probability"]
        ) ** 2
    )
)

print("\n" + "=" * 60)
print("REPRODUCIBILITY REPORT")
print("=" * 60)

print("Samples:", len(results))
print(f"Mean Absolute Difference: {mean_diff:.8f}")
print(f"Maximum Absolute Difference: {max_diff:.8f}")
print(f"RMSE: {rmse:.8f}")
print(f"Prediction Agreement: {agreement * 100:.2f}%")

print(
    f"Average Inference Time: "
    f"{results['inference_time_ms'].mean():.2f} ms"
)

print("\nLargest Probability Differences:")

print(
    results.nlargest(
        5, "absolute_difference"
    ).to_string(index=False)
)

# Save results
XAI_DIR.mkdir(parents=True, exist_ok=True)

output_path = XAI_DIR / "reproducibility_report.csv"

results.to_csv(output_path, index=False)

print("\nReport saved to:", output_path)

if agreement == 1.0 and max_diff < 0.01:
    print("\nInitial reproducibility check: PASSED")
else:
    print("\nReproducibility requires investigation.")