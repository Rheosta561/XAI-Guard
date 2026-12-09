import time
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from xai_guard.config import (
    DEVICE,
    THRESHOLD,
    TEST_PREDICTIONS,
    XAI_DIR,
    synchronize_device,
    TTA_ROTATIONS,
)
from xai_guard.dataset import CNMCDataset
from xai_guard.inference import InferenceEngine
from xai_guard.model import load_model
from xai_guard.preprocessing import image_to_tensor

REFERENCE_CSV = TEST_PREDICTIONS
OUTPUT_CSV = XAI_DIR / "precision_comparison.csv"
OUTPUT_JSON = XAI_DIR / "precision_comparison.json"

USE_AUTOCAST = None  # probed on first fp16 run
AUTOCAST_ERROR = None


def run_tta(model, tensor, use_autocast):

    probabilities = []

    for k in TTA_ROTATIONS:

        rotated = torch.rot90(tensor, k=k, dims=(-2, -1))

        if use_autocast:

            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16):
                logits = model(rotated)

        else:

            logits = model(rotated)

        probabilities.append(torch.softmax(logits.float(), dim=1))

    return torch.stack(probabilities).mean(dim=0)


def warm_up(model, tensor):

    _ = run_tta(model, tensor, use_autocast=False)
    try:
        _ = run_tta(model, tensor, use_autocast=True)
    except Exception as exc:
        global USE_AUTOCAST, AUTOCAST_ERROR
        USE_AUTOCAST = False
        AUTOCAST_ERROR = exc


def main():

    XAI_DIR.mkdir(parents=True, exist_ok=True)

    dataset = CNMCDataset()
    model = load_model(DEVICE)
    model.eval()

    reference = pd.read_csv(REFERENCE_CSV)
    samples = reference.sample(n=32, random_state=42)

    # One-time warm-up on the first sample (discarded).
    first_index = int(samples.iloc[0]["dataset_index"])
    warm_up_tensor = image_to_tensor(dataset.get_image(first_index))
    warm_up(model, warm_up_tensor)

    rows = []

    for _, row in samples.iterrows():

        dataset_index = int(row["dataset_index"])
        original_probability = float(row["probability_all"])

        image = dataset.get_image(dataset_index)
        tensor = image_to_tensor(image)

        # Experiment A: FP32 (no autocast).
        synchronize_device()
        t0 = time.perf_counter()
        probs_fp32 = run_tta(model, tensor, use_autocast=False)
        synchronize_device()
        t1 = time.perf_counter()
        fp32_time_ms = (t1 - t0) * 1000.0

        # Experiment B: FP16 mixed precision (autocast, no model.half()).
        synchronize_device()
        t0 = time.perf_counter()
        try:
            probs_fp16 = run_tta(model, tensor, use_autocast=True)
            fp16_error = None
        except Exception as exc:
            global USE_AUTOCAST, AUTOCAST_ERROR
            USE_AUTOCAST = False
            AUTOCAST_ERROR = exc
            probs_fp16 = torch.full((1, 2), float("nan"), device=DEVICE)
            fp16_error = str(exc)
        synchronize_device()
        t1 = time.perf_counter()
        fp16_time_ms = (t1 - t0) * 1000.0

        fp32_probability = float(probs_fp32[0, 1].item())
        fp16_probability = float(probs_fp16[0, 1].item())

        original_prediction = int(original_probability >= THRESHOLD)
        fp32_prediction = int(fp32_probability >= THRESHOLD)
        if fp16_error is not None or np.isnan(fp16_probability):
            fp16_prediction = -1
        else:
            fp16_prediction = int(fp16_probability >= THRESHOLD)

        rows.append({
            "dataset_index": dataset_index,
            "original_probability": original_probability,
            "fp32_probability": fp32_probability,
            "fp16_probability": fp16_probability,
            "fp32_absolute_error": abs(original_probability - fp32_probability),
            "fp16_absolute_error": (abs(original_probability - fp16_probability)
                                    if not np.isnan(fp16_probability) else float("nan")),
            "fp32_prediction": fp32_prediction,
            "fp16_prediction": fp16_prediction,
            "original_prediction": original_prediction,
            "fp32_inference_time_ms": fp32_time_ms,
            "fp16_inference_time_ms": fp16_time_ms,
            "fp16_error": fp16_error,
        })

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT_CSV, index=False)

    def aggregate(prob_col, err_col, pred_col, time_col, label):

        errors = results[err_col].dropna().to_numpy(dtype=float)
        probs = results[prob_col].to_numpy(dtype=float)
        originals = results["original_probability"].to_numpy(dtype=float)
        preds = results[pred_col].to_numpy(dtype=int)
        original_preds = results["original_prediction"].to_numpy(dtype=int)
        times = results[time_col].to_numpy(dtype=float)

        mae = float(np.mean(errors)) if errors.size else float("nan")
        max_err = float(np.max(errors)) if errors.size else float("nan")
        rmse = float(np.sqrt(np.mean((originals - probs) ** 2))) if probs.size else float("nan")
        agreement = float(np.mean(preds == original_preds)) if preds.size else float("nan")
        avg_latency = float(np.mean(times)) if times.size else float("nan")
        above_01 = int(np.sum(errors > 0.01)) if errors.size else 0

        return {
            "label": label,
            "samples": int(len(results)),
            "mean_absolute_error": mae,
            "max_absolute_error": max_err,
            "rmse": rmse,
            "classification_agreement": agreement,
            "average_inference_latency_ms": avg_latency,
            "samples_above_0.01_error": above_01,
        }

    agg_fp32 = aggregate(
        "fp32_probability", "fp32_absolute_error",
        "fp32_prediction", "fp32_inference_time_ms", "FP32",
    )
    agg_fp16 = aggregate(
        "fp16_probability", "fp16_absolute_error",
        "fp16_prediction", "fp16_inference_time_ms", "FP16",
    )

    mae_reduction = None
    rmse_reduction = None
    if agg_fp32["mean_absolute_error"] and agg_fp32["mean_absolute_error"] != 0:
        mae_reduction = float(
            (agg_fp32["mean_absolute_error"] - agg_fp16["mean_absolute_error"])
            / agg_fp32["mean_absolute_error"] * 100.0
        )
    if agg_fp32["rmse"] and agg_fp32["rmse"] != 0:
        rmse_reduction = float(
            (agg_fp32["rmse"] - agg_fp16["rmse"]) / agg_fp32["rmse"] * 100.0
        )

    report = {
        "device": str(DEVICE),
        "torch_version": torch.__version__,
        "threshold": THRESHOLD,
        "samples": int(len(results)),
        "autocast_supported": bool(USE_AUTOCAST if USE_AUTOCAST is not None else AUTOCAST_ERROR is None),
        "autocast_error": AUTOCAST_ERROR,
        "experiment_A_fp32": agg_fp32,
        "experiment_B_fp16": agg_fp16,
        "mae_reduction_percent": mae_reduction,
        "rmse_reduction_percent": rmse_reduction,
    }

    with open(OUTPUT_JSON, "w") as f:
        json.dump(report, f, indent=4, default=str)

    pd.set_option("display.width", 200)

    print("=" * 70)
    print("XAI-Guard | Controlled Numerical Precision Experiment")
    print("=" * 70)
    print(f"Device: {DEVICE} | torch: {torch.__version__} | threshold: {THRESHOLD}")
    print(f"Autocast FP16 supported: {report['autocast_supported']}")
    if AUTOCAST_ERROR is not None:
        print(f"Autocast error: {AUTOCAST_ERROR}")
    print()

    print("--- Aggregate metrics ---")
    for label, agg in (("FP32 (no autocast)", agg_fp32), ("FP16 (autocast)", agg_fp16)):
        print(f"\n{label}:")
        for key, value in agg.items():
            if key in ("label", "samples"):
                continue
            print(f"  {key}: {value}")

    print("\n--- Error reduction (FP32 -> FP16) ---")
    print(f"MAE reduction:  {mae_reduction:.4f}%" if mae_reduction is not None else "MAE reduction: N/A")
    print(f"RMSE reduction: {rmse_reduction:.4f}%" if rmse_reduction is not None else "RMSE reduction: N/A")

    discrepancy = [7658, 10493, 7706, 9141, 7674]
    print("\n--- Discrepancy samples ---")
    for idx in discrepancy:
        match = results[results["dataset_index"] == idx]
        if match.empty:
            print(f"  {idx}: not in sample")
            continue
        r = match.iloc[0]
        print(
            f"  {idx}: orig={r['original_probability']:.6f} "
            f"fp32={r['fp32_probability']:.6f} err={r['fp32_absolute_error']:.6f} "
            f"fp16={r['fp16_probability']:.6f} err={r['fp16_absolute_error']:.6f}"
        )

    print(f"\nSaved per-sample results: {OUTPUT_CSV}")
    print(f"Saved aggregate metrics:   {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
