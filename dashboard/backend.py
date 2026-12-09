"""Dashboard orchestration over the canonical XAI-Guard research modules."""

from __future__ import annotations

import io
import time
import threading

import numpy as np
from PIL import Image


class Backend:
    def __init__(self):
        import torch

        from xai_guard.config import DEVICE, MEAN, STD, THRESHOLD, synchronize_device
        from xai_guard.inference import InferenceEngine
        from xai_guard.preprocessing import prepare_image

        self.torch = torch
        self.device = DEVICE
        self.threshold = THRESHOLD
        self.engine = InferenceEngine(device=DEVICE)
        self.engine.model.eval()
        self.engine.model.requires_grad_(False)
        self.prepare_image = prepare_image
        self.sync = synchronize_device
        self.mean = torch.tensor(MEAN, device=DEVICE, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=DEVICE, dtype=torch.float32).view(1, 3, 1, 1)
        self.lock = threading.RLock()

    def prepare(self, raw: bytes) -> np.ndarray:
        with Image.open(io.BytesIO(raw)) as image:
            if image.width * image.height > 25_000_000:
                raise ValueError("Image exceeds 25 million pixels.")
            prepared = self.prepare_image(image.convert("RGB"))
        return np.asarray(prepared, dtype=np.float32) / 255.0

    def tensor(self, rgb: np.ndarray):
        arr = np.asarray(rgb, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[None]
        if arr.ndim != 4 or arr.shape[-1] != 3:
            raise ValueError("Expected RGB image batch with shape (N, H, W, 3)")
        tensor = self.torch.from_numpy(
            np.ascontiguousarray(arr.transpose(0, 3, 1, 2))
        ).to(self.device, dtype=self.torch.float32)
        return (tensor - self.mean) / self.std

    def predict(self, rgb: np.ndarray) -> np.ndarray:
        arr = np.asarray(rgb, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[None]
        if arr.ndim != 4 or arr.shape[-1] != 3:
            raise ValueError("Expected RGB image batch with shape (N, H, W, 3)")
        with self.lock, self.torch.inference_mode():
            outputs = [
                self.engine.predict_batch(self.tensor(arr[i : i + 32]), tta=True)
                .detach().cpu().numpy()
                for i in range(0, len(arr), 32)
            ]
        probabilities = np.concatenate(outputs, axis=0)
        if probabilities.shape != (len(arr), 2) or not np.isfinite(probabilities).all():
            raise ValueError("Inference returned invalid probabilities; expected (N, 2)")
        if np.any(probabilities < 0) or np.any(probabilities > 1):
            raise ValueError("Inference returned values outside [0, 1]")
        if not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6, rtol=0):
            raise ValueError("Expected probabilities ordered (HEM, ALL) summing to one")
        return probabilities

    def segment(self, rgb: np.ndarray) -> np.ndarray:
        from xai_guard.explainability.lime import LimeExplainer

        explainer = LimeExplainer(self.engine, num_segments=50, num_samples=1000, random_seed=42)
        return explainer.segment(rgb)

    def explain(
        self,
        method: str,
        rgb: np.ndarray,
        target: int,
        segments: np.ndarray | None,
        budget: int = 1000,
        seed: int = 42,
    ) -> tuple[np.ndarray, dict]:
        with self.lock:
            self.sync()
            started = time.perf_counter()
            info: dict = {}
            if method == "Grad-CAM":
                from xai_guard.explainability.gradcam import GradCAM

                cam = GradCAM(self.engine.model, device=self.device)
                with self.torch.enable_grad():
                    attribution = cam.attribute_tta(self.tensor(rgb), target_class=target)
                attribution = attribution.detach().cpu().numpy().squeeze()
            elif method == "LIME":
                from xai_guard.explainability.lime import LimeExplainer

                if segments is None:
                    raise ValueError("Generate shared SLIC segments before LIME or SHAP")
                explainer = LimeExplainer(
                    self.engine,
                    num_segments=50,
                    num_samples=budget,
                    random_seed=seed,
                    mask_baseline=(0.0, 0.0, 0.0),
                )
                result = explainer.explain(
                    image_rgb=np.asarray(rgb, dtype=np.float32),
                    image_tensor=self.tensor(rgb),
                    dataset_index=-1,
                    subject_id="dashboard-upload",
                    category="live",
                    class_label="HEM" if target == 0 else "ALL",
                    true_label=-1,
                    predicted_label=target,
                    probability_all=float(self.predict(rgb)[0, 1]),
                    segmentation=segments,
                )
                attribution = result.signed_attribution
                info.update(
                    surrogate_r2=result.surrogate_r2,
                    surrogate_target_probability=result.surrogate_target_probability,
                    surrogate_all_probability=result.surrogate_all_probability,
                    surrogate_out_of_range=result.surrogate_out_of_range,
                )
            elif method == "SHAP":
                from xai_guard.explainability.shap import explain_kernel_shap

                if segments is None:
                    raise ValueError("Generate shared SLIC segments before LIME or SHAP")
                shap_result = explain_kernel_shap(
                    self.predict, rgb, segments, target,
                    nsamples=budget, seed=seed, batch_size=32,
                )
                attribution = shap_result["attribution"]
                info.update(
                    base_value=shap_result["base_value"],
                    reconstructed_probability=shap_result["reconstructed_probability"],
                    target_probability=shap_result["target_probability"],
                    additivity_error=shap_result["additivity_error"],
                )
            else:
                raise ValueError(f"Unknown explanation method: {method}")

            self.sync()
            attribution = np.asarray(attribution, dtype=np.float64).squeeze()
            if attribution.shape != np.asarray(rgb).shape[:2] or not np.isfinite(attribution).all():
                raise ValueError("Explanation returned an invalid attribution map")
            positive = np.maximum(attribution, 0)
            foreground = np.any(np.asarray(rgb) != 0, axis=2)
            positive_mass = float(positive.sum())
            info.update(
                runtime_seconds=time.perf_counter() - started,
                foreground_ratio=(float(positive[foreground].sum() / positive_mass) if positive_mass else None),
                degenerate=(positive_mass == 0),
            )
            return attribution, info
