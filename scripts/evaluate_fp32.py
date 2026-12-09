import time
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)

from xai_guard.config import (
    DEVICE,
    THRESHOLD,
    CLASS_TO_IDX,
    CLASS_NAMES,
    TEST_PREDICTIONS,
    XAI_DIR,
    synchronize_device,
    IMAGE_SIZE,
    TTA_ROTATIONS,
)
from xai_guard.dataset import CNMCDataset
from xai_guard.inference import InferenceEngine
from xai_guard.preprocessing import image_to_tensor

RESNET50_V2_DIR = Path("results/resnet50_v2")
FP32_DIR = RESNET50_V2_DIR / "fp32_evaluation"
BATCH_SIZE = 32


def predict_batch_fp32(engine, tensors):
    """Run batched FP32 TTA inference on a list of (1,3,224,224) tensors.

    No autocast is used anywhere. Returns (probabilities (B,2), elapsed_s).
    """
    batch = torch.cat(tensors, dim=0)
    synchronize_device()
    t0 = time.perf_counter()
    with torch.inference_mode():
        probs = engine.predict_batch(batch, tta=True)
    synchronize_device()
    t1 = time.perf_counter()
    return probs, (t1 - t0)


def main():

    FP32_DIR.mkdir(parents=True, exist_ok=True)

    dataset = CNMCDataset()
    engine = InferenceEngine(DEVICE)

    test_manifest = dataset.get_manifest("test")
    reference = pd.read_csv(TEST_PREDICTIONS)

    assert "dataset_index" in reference.columns, (
        "Reference predictions missing dataset_index column"
    )

    all_indices = []
    all_probs = []
    all_true = []
    all_subjects = []

    total_time = 0.0
    total_images = 0

    batch_tensors = []
    batch_meta = []

    def flush_batch():
        nonlocal total_time, total_images
        if not batch_tensors:
            return
        probs, elapsed = predict_batch_fp32(engine, batch_tensors)
        total_time += elapsed
        total_images += len(batch_tensors)
        probs_np = probs.cpu().numpy()
        for i, (di, sid, tl) in enumerate(batch_meta):
            all_indices.append(di)
            all_probs.append(float(probs_np[i, 1]))
            all_true.append(tl)
            all_subjects.append(sid)
        batch_tensors.clear()
        batch_meta.clear()

    for _, row in test_manifest.iterrows():

        di = int(row["dataset_index"])
        sid = row["subject_id"]
        label = CLASS_TO_IDX[row["class_label"].lower()]

        image = dataset.get_image(di)
        tensor = image_to_tensor(image)

        batch_tensors.append(tensor)
        batch_meta.append((di, sid, label))

        if len(batch_tensors) >= BATCH_SIZE:
            flush_batch()

    flush_batch()

    all_indices = np.array(all_indices)
    all_probs = np.array(all_probs)
    all_true = np.array(all_true, dtype=int)
    all_subjects = np.array(all_subjects)
    all_preds = (all_probs >= THRESHOLD).astype(int)

    # --- FP32 metrics ---
    accuracy = float(accuracy_score(all_true, all_preds))
    balanced_acc = float(balanced_accuracy_score(all_true, all_preds))
    precision = float(
        precision_score(all_true, all_preds, zero_division=0)
    )
    sensitivity = float(
        recall_score(all_true, all_preds, zero_division=0)
    )
    specificity = float(
        recall_score(
            all_true, all_preds, pos_label=0, zero_division=0
        )
    )
    f1_binary = float(f1_score(all_true, all_preds, zero_division=0))
    f1_macro = float(
        f1_score(all_true, all_preds, average="macro", zero_division=0)
    )
    f1_weighted = float(
        f1_score(all_true, all_preds, average="weighted", zero_division=0)
    )
    roc_auc = float(roc_auc_score(all_true, all_probs))
    avg_precision = float(average_precision_score(all_true, all_probs))
    tn, fp, fn, tp = confusion_matrix(
        all_true, all_preds, labels=[0, 1]
    ).ravel()

    # Patient-wise accuracy
    patient_df = pd.DataFrame({
        "subject_id": all_subjects,
        "true_label": all_true,
        "predicted_label": all_preds,
        "probability_all": all_probs,
    })
    patient_df["correct"] = (
        patient_df["true_label"] == patient_df["predicted_label"]
    ).astype(int)
    patient_results = (
        patient_df.groupby("subject_id")
        .agg(
            total_images=("correct", "size"),
            correct_predictions=("correct", "sum"),
            accuracy=("correct", "mean"),
        )
        .reset_index()
        .sort_values("subject_id")
    )
    mean_patient_accuracy = float(patient_results["accuracy"].mean())

    avg_latency_ms = (total_time / total_images) * 1000.0
    throughput = total_images / total_time

    # --- Save test_predictions.csv ---
    test_predictions_out = test_manifest.reset_index(drop=True).copy()
    test_predictions_out["true_label"] = all_true
    test_predictions_out["predicted_label"] = all_preds
    test_predictions_out["probability_all"] = all_probs
    test_predictions_out["probability_hem"] = 1 - all_probs
    test_predictions_out["correct"] = (all_true == all_preds).astype(int)
    test_predictions_out.to_csv(
        FP32_DIR / "test_predictions.csv", index=False
    )

    # --- Save patient_level_analysis.csv ---
    patient_results.to_csv(
        FP32_DIR / "patient_level_analysis.csv", index=False
    )

    # --- Save evaluation_report.json ---
    report = {
        "project": "XAI-Guard v0.1",
        "architecture": "ResNet50-SupCon",
        "checkpoint": str(
            Path("checkpoints/resnet50_v2/best_f1.pth")
        ),
        "best_epoch": 25,
        "device": str(DEVICE),
        "precision": "FP32",
        "autocast": False,
        "inference_method": "TTA",
        "image_size": IMAGE_SIZE,
        "classification_threshold": THRESHOLD,
        "class_to_idx": CLASS_TO_IDX,
        "class_names": CLASS_NAMES,
        "test_images": int(len(test_manifest)),
        "test_subjects": int(test_manifest["subject_id"].nunique()),
        "batch_size": BATCH_SIZE,
        "evaluation_metrics": {
            "accuracy": accuracy,
            "balanced_accuracy": balanced_acc,
            "precision": precision,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "f1": f1_binary,
            "macro_f1": f1_macro,
            "weighted_f1": f1_weighted,
            "roc_auc": roc_auc,
            "average_precision": avg_precision,
            "mean_patient_accuracy": mean_patient_accuracy,
        },
        "confusion_matrix": {
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
        },
        "inference": {
            "total_images": int(total_images),
            "total_time_s": float(total_time),
            "average_latency_ms": float(avg_latency_ms),
            "throughput_images_per_s": float(throughput),
        },
    }
    with open(FP32_DIR / "evaluation_report.json", "w") as f:
        json.dump(report, f, indent=4)

    # --- Comparison against original FP16 baseline ---
    ref = reference.set_index("dataset_index")
    mine = pd.DataFrame({
        "dataset_index": all_indices,
        "probability_all": all_probs,
        "predicted_label": all_preds,
        "true_label": all_true,
    }).set_index("dataset_index")

    common = mine.index.intersection(ref.index)
    assert len(common) == len(test_manifest), (
        f"Index alignment: {len(common)} vs {len(test_manifest)}"
    )

    merged = pd.DataFrame({
        "dataset_index": common,
        "original_probability": ref.loc[common, "probability_all"],
        "original_prediction": ref.loc[common, "predicted_label"],
        "fp32_probability": mine.loc[common, "probability_all"],
        "fp32_prediction": mine.loc[common, "predicted_label"],
        "true_label": mine.loc[common, "true_label"],
    })
    merged["absolute_difference"] = (
        merged["original_probability"] - merged["fp32_probability"]
    ).abs()
    merged["prediction_changed"] = (
        merged["original_prediction"] != merged["fp32_prediction"]
    )
    merged["crosses_threshold"] = (
        (merged["original_probability"] >= THRESHOLD)
        != (merged["fp32_probability"] >= THRESHOLD)
    )

    changed = merged[merged["prediction_changed"]]
    changed.to_csv(FP32_DIR / "prediction_disagreements.csv", index=False)

    mae = float(merged["absolute_difference"].mean())
    max_err = float(merged["absolute_difference"].max())
    rmse = float(
        np.sqrt(
            ((merged["original_probability"] - merged["fp32_probability"]) ** 2).mean()
        )
    )
    agreement = float(
        (merged["original_prediction"] == merged["fp32_prediction"]).mean()
    )
    crossing_count = int(merged["crosses_threshold"].sum())

    # Original FP16 reference metrics (from final_test_report.json)
    orig_metrics = {
        "accuracy": 0.850919651500484,
        "balanced_accuracy": 0.832720234770586,
        "precision": 0.8793356130923302,
        "sensitivity": 0.8933002481389578,
        "specificity": 0.772140221402214,
        "f1": 0.8862629246676514,
        "macro_f1": 0.8349853949180954,
        "weighted_f1": 0.8503901642620246,
        "roc_auc": 0.8883177826815489,
        "average_precision": 0.8961238094624522,
        "mean_patient_accuracy": 0.7791041342335897,
    }
    orig_confusion = {"TN": 837, "FP": 247, "FN": 215, "TP": 1800}

    my_metrics = {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_acc,
        "precision": precision,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": f1_binary,
        "macro_f1": f1_macro,
        "weighted_f1": f1_weighted,
        "roc_auc": roc_auc,
        "average_precision": avg_precision,
        "mean_patient_accuracy": mean_patient_accuracy,
    }
    my_confusion = {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }

    precision_rows = []
    for key in my_metrics:
        orig_val = orig_metrics[key]
        my_val = my_metrics[key]
        precision_rows.append({
            "metric": key,
            "original_fp16": orig_val,
            "fp32": my_val,
            "difference": my_val - orig_val,
        })
    precision_metrics_comparison_df = pd.DataFrame(precision_rows)
    precision_metrics_comparison_df.to_csv(
        FP32_DIR / "precision_metrics_comparison.csv", index=False
    )

    # --- Plots ---
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        all_true,
        all_preds,
        display_labels=["HEM", "ALL"],
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    ax.set_title("ResNet50-SupCon — FP32 Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig(
        FP32_DIR / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    RocCurveDisplay.from_predictions(all_true, all_probs, ax=ax)
    ax.set_title("ResNet50-SupCon — FP32 Test ROC Curve")
    plt.tight_layout()
    plt.savefig(
        FP32_DIR / "roc_curve.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    # --- Console summary ---
    print("=" * 70)
    print("XAI-Guard | FP32 Evaluation Baseline")
    print("=" * 70)
    print(f"Device: {DEVICE} | Precision: FP32 | Autocast: disabled")
    print(f"Checkpoint: checkpoints/resnet50_v2/best_f1.pth (epoch 25)")
    print(f"Test images: {len(test_manifest)} | Subjects: {test_manifest['subject_id'].nunique()}")
    print(f"Batch size: {BATCH_SIZE} | TTA: {TTA_ROTATIONS} | Threshold: {THRESHOLD}")
    print()
    print("--- FP32 Metrics ---")
    for key, val in my_metrics.items():
        print(f"  {key:28s}: {val:.6f}")
    print(f"  {'confusion_matrix':28s}: TN={tn} FP={fp} FN={fn} TP={tp}")
    print()
    print(f"  Average latency: {avg_latency_ms:.2f} ms/image")
    print(f"  Throughput: {throughput:.2f} images/s")
    print()
    print("--- Comparison vs Original FP16 (test_predictions.csv) ---")
    print(f"  Classification agreement: {agreement * 100:.4f}%")
    print(f"  Changed predictions: {len(changed)} / {len(merged)}")
    print(f"  Mean absolute probability difference: {mae:.8f}")
    print(f"  Maximum absolute probability difference: {max_err:.8f}")
    print(f"  RMSE: {rmse:.8f}")
    print(f"  Samples crossing 0.75 threshold: {crossing_count}")
    print(f"  FP change: {my_confusion['FP'] - orig_confusion['FP']:+d}  "
          f"(FP16 {orig_confusion['FP']} -> FP32 {my_confusion['FP']})")
    print(f"  FN change: {my_confusion['FN'] - orig_confusion['FN']:+d}  "
          f"(FP16 {orig_confusion['FN']} -> FP32 {my_confusion['FN']})")
    print()
    print("--- Metric Changes (FP32 - FP16) ---")
    for row in precision_rows:
        print(
            f"  {row['metric']:28s}: "
            f"{row['original_fp16']:.6f} -> {row['fp32']:.6f}  "
            f"(diff {row['difference']:+.6f})"
        )
    print()
    print(f"Artifacts saved to: {FP32_DIR}")


if __name__ == "__main__":
    main()
