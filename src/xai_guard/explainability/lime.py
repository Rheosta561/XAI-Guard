"""LIME (Local Interpretable Model-agnostic Explanations) for XAI-Guard.

This module wraps :mod:`lime.lime_image.LimeImageExplainer` and provides a
batched FP32 prediction adapter that is consistent with the canonical
ResNet50-SupCon inference pipeline (ImageNet normalization, four-rotation TTA,
threshold-based target class selection, no autocast).

The explainer operates on the resized-and-padded 224x224 RGB image space,
*before* ImageNet normalization, so superpixel segmentation is performed on
the same image representation the classifier receives (up to normalization).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch

from lime.lime_image import LimeImageExplainer
from skimage.segmentation import slic

from xai_guard.config import (
    DEVICE,
    THRESHOLD,
    TTA_ROTATIONS,
    IMAGE_SIZE,
    MEAN,
    STD,
    synchronize_device,
)
from xai_guard.inference import InferenceEngine


@dataclass
class LimeResult:
    """Container for a single LIME explanation."""

    dataset_index: int
    subject_id: object
    category: str
    class_label: str
    true_label: int
    predicted_label: int
    probability_all: float
    target_class: int
    segmentation: np.ndarray
    n_superpixels: int
    superpixel_coefficients: np.ndarray  # shape (n_superpixels,)
    signed_attribution: np.ndarray  # shape (224, 224)
    positive_attribution: np.ndarray  # shape (224, 224)
    surrogate_prediction: int
    surrogate_target_probability: float
    surrogate_all_probability: float
    surrogate_intercept: float
    surrogate_out_of_range: bool
    surrogate_r2: float
    runtime_ms: float
    adapter_tolerance: float
    adapter_probability_all: float
    canonical_probability_all: float
    reference_probability_all: float
    adapter_reference_difference: float
    adapter_canonical_difference: float


class _PredictionAdapter:
    """Batched FP32 prediction adapter for LIME perturbed images.

    Converts perturbed RGB images (N, H, W, 3) in [0, 1] float space into
    normalized tensors, runs four-rotation TTA inference, and returns class
    probabilities ordered (HEM, ALL). No autocast is used; computation stays
    in FP32 on the configured device.
    """

    def __init__(
        self,
        engine: InferenceEngine,
        batch_size: int = 32,
        device=None,
    ):

        self.engine = engine
        self.model = engine.model
        self.device = device if device is not None else DEVICE
        self.batch_size = int(batch_size)
        self.mean = torch.tensor(MEAN, device=self.device, dtype=torch.float32).view(
            1, 3, 1, 1
        )
        self.std = torch.tensor(STD, device=self.device, dtype=torch.float32).view(
            1, 3, 1, 1
        )

    def _preprocess(self, images: np.ndarray) -> torch.Tensor:

        # images: (N, H, W, 3), float [0, 1]
        arr = np.asarray(images, dtype=np.float32)

        # Handle uint8 input [0, 255].
        if arr.dtype == np.uint8 or arr.max() > 1.0:
            arr = arr.astype(np.float32) / 255.0

        arr = np.clip(arr, 0.0, 1.0)

        # (N, H, W, 3) -> (N, 3, H, W)
        tensor = torch.from_numpy(arr.transpose(0, 3, 1, 2)).to(
            self.device, dtype=torch.float32
        )

        # ImageNet normalization (same as canonical preprocessing).
        tensor = (tensor - self.mean) / self.std
        return tensor

    @torch.inference_mode()
    def __call__(self, images: np.ndarray) -> np.ndarray:

        tensor = self._preprocess(images)
        n = tensor.shape[0]
        all_probs = []

        for start in range(0, n, self.batch_size):

            batch = tensor[start : start + self.batch_size]
            probs = self.engine.predict_batch(batch, tta=True)
            all_probs.append(probs.detach().cpu().numpy())

        probs = np.vstack(all_probs)

        if probs.shape != (n, 2):
            raise RuntimeError(f"Prediction adapter returned shape {probs.shape}, expected {(n, 2)}")
        if not np.isfinite(probs).all():
            raise RuntimeError("Prediction adapter returned non-finite probabilities")
        if np.any(probs < 0.0) or np.any(probs > 1.0):
            raise RuntimeError("Prediction adapter returned values outside [0, 1]")
        if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-6, rtol=0.0):
            raise RuntimeError("Adapter class probabilities must sum to one in (HEM, ALL) order")

        # engine.predict_batch returns (N, 2) ordered (HEM, ALL) because
        # CLASS_TO_IDX = {"hem": 0, "all": 1} and softmax(dim=1) column 1
        # is ALL. Return as-is: column 0 = HEM, column 1 = ALL.
        return probs


class LimeExplainer:
    """LIME explainer for the ResNet50-SupCon classifier.

    Parameters
    ----------
    engine:
        An :class:`xai_guard.inference.InferenceEngine` instance (frozen,
        eval mode, FP32).
    batch_size:
        Batch size for the prediction adapter.
    num_segments:
        Requested number of SLIC superpixels.
    compactness:
        SLIC compactness parameter.
    sigma:
        SLIC Gaussian smoothing sigma.
    num_samples:
        Number of perturbed images to generate.
    random_seed:
        Random seed for reproducibility.
    mask_baseline:
        RGB baseline used to mask superpixels; ``(0, 0, 0)`` = black.
    """

    def __init__(
        self,
        engine: InferenceEngine,
        batch_size: int = 32,
        num_segments: int = 50,
        compactness: float = 10.0,
        sigma: float = 1.0,
        num_samples: int = 1000,
        random_seed: int = 42,
        mask_baseline: Sequence[float] = (0.0, 0.0, 0.0),
    ):

        self.engine = engine
        self.device = engine.device
        self.batch_size = int(batch_size)
        self.num_segments = int(num_segments)
        self.compactness = float(compactness)
        self.sigma = float(sigma)
        self.num_samples = int(num_samples)
        self.random_seed = int(random_seed)
        self.mask_baseline = tuple(mask_baseline)

        self.adapter = _PredictionAdapter(
            engine=engine, batch_size=self.batch_size, device=self.device
        )


    # ------------------------------------------------------------------
    # Canonical prediction (target-class selection)
    # ------------------------------------------------------------------
    def canonical_probability(self, image_tensor: torch.Tensor) -> float:

        """Return the canonical FP32 TTA ALL probability for an image tensor.

        image_tensor: (1, 3, 224, 224) already normalized.
        """

        probs = self.engine.predict_batch(image_tensor, tta=True)
        return float(probs[0, 1].item())

    def target_class(self, image_tensor: torch.Tensor) -> int:

        """Target class from canonical probability using threshold 0.75.

        Not argmax; not LIME's default top label.
        """

        prob_all = self.canonical_probability(image_tensor)
        return 1 if prob_all >= THRESHOLD else 0

    # ------------------------------------------------------------------
    # Segmentation
    # ------------------------------------------------------------------
    def segment(self, image_rgb: np.ndarray) -> np.ndarray:

        """SLIC segmentation on the 224x224 RGB image (before normalization).

        image_rgb: (224, 224, 3), float [0, 1] or uint8 [0, 255].
        Returns integer segmentation map of shape (224, 224).
        """

        arr = np.asarray(image_rgb, dtype=np.float32)
        if arr.max() > 1.0:
            arr = arr / 255.0
        arr = np.clip(arr, 0.0, 1.0)

        # Set numpy seed for reproducible SLIC segmentation.
        np.random.seed(self.random_seed)

        segments = slic(
            arr,
            n_segments=self.num_segments,
            compactness=self.compactness,
            sigma=self.sigma,
            channel_axis=-1,
            start_label=0,
        )

        segments = np.asarray(segments, dtype=np.int32)
        return segments

    # ------------------------------------------------------------------
    # Explanation
    # ------------------------------------------------------------------
    def explain(
        self,
        image_rgb: np.ndarray,
        image_tensor: torch.Tensor,
        dataset_index: int,
        subject_id: object,
        category: str,
        class_label: str,
        true_label: int,
        predicted_label: int,
        probability_all: float,
        reference_probability_all: Optional[float] = None,
        segmentation: Optional[np.ndarray] = None,
    ) -> LimeResult:

        """Generate a LIME explanation for a single image.

        Parameters
        ----------
        image_rgb:
            (224, 224, 3) RGB image in [0, 1] float space (resized/padded,
            before normalization), used for segmentation.
        image_tensor:
            (1, 3, 224, 224) normalized tensor, used for target-class
            selection via canonical FP32 inference.
        """

        import time

        target_class = self.target_class(image_tensor)
        if segmentation is None:
            segmentation = self.segment(image_rgb)
        segmentation = np.asarray(segmentation, dtype=np.int32)
        unique_ids = np.unique(segmentation)
        if not np.array_equal(unique_ids, np.arange(len(unique_ids))):
            raise ValueError("Segmentation IDs must be contiguous and start at zero")
        if segmentation.shape != np.asarray(image_rgb).shape[:2]:
            raise ValueError("Segmentation shape must match image height and width")
        n_segments = int(len(unique_ids))

        start = time.perf_counter()

        explainer = LimeImageExplainer(random_state=self.random_seed)
        explanation = explainer.explain_instance(
            image=image_rgb,
            classifier_fn=self.adapter,
            top_labels=None,
            labels=(target_class,),
            segmentation_fn=lambda _image: segmentation.copy(),
            num_features=n_segments,
            hide_color=self.mask_baseline,
            num_samples=self.num_samples,
            batch_size=self.batch_size,
            random_seed=self.random_seed,
        )

        # LIME stores local explanations in explanation.local_exp[label].
        # We explain the target class (threshold-selected, not argmax).
        exp_list = explanation.local_exp.get(target_class, [])

        if not np.array_equal(explanation.segments, segmentation):
            raise RuntimeError("LIME segmentation differs from supplied segmentation")
        coefficients = np.zeros(n_segments, dtype=np.float64)
        for superpixel_id, weight in exp_list:
            coefficients[int(superpixel_id)] = float(weight)

        # Build pixel-level attribution maps.
        segments = explanation.segments.astype(np.int32)
        signed_attribution = coefficients[segments].astype(np.float64)
        positive_attribution = np.maximum(signed_attribution, 0.0)

        # Local surrogate prediction and R².
        # The original image has every superpixel "present" (binary indicator
        # = 1), so the linear surrogate prediction for the target class is
        # intercept + sum of all superpixel coefficients, thresholded at 0.5.
        intercept = float(explanation.intercept.get(target_class, 0.0))
        surrogate_target_probability = float(intercept + coefficients.sum())
        surrogate_all_probability = (
            surrogate_target_probability if target_class == 1
            else 1.0 - surrogate_target_probability
        )
        surrogate_prediction = int(surrogate_all_probability >= THRESHOLD)
        surrogate_out_of_range = not (0.0 <= surrogate_target_probability <= 1.0)
        surrogate_r2 = float(explanation.score)

        elapsed_ms = (time.perf_counter() - start) * 1000.0

        # Adapter tolerance: compare adapter on the single original image
        # against canonical inference.
        adapter_probs = self.adapter(
            np.expand_dims(image_rgb, axis=0)
        )
        canonical_prob = self.canonical_probability(image_tensor)
        if adapter_probs.shape != (1, 2) or not np.isfinite(adapter_probs).all():
            raise RuntimeError("Prediction adapter must return finite probabilities with shape (N, 2)")
        adapter_probability_all = float(adapter_probs[0, 1])
        reference_probability = float(
            probability_all if reference_probability_all is None
            else reference_probability_all
        )
        adapter_canonical_difference = abs(adapter_probability_all - canonical_prob)
        adapter_reference_difference = abs(adapter_probability_all - reference_probability)
        adapter_tolerance = float(adapter_canonical_difference)

        synchronize_device()

        return LimeResult(
            dataset_index=int(dataset_index),
            subject_id=subject_id,
            category=category,
            class_label=class_label,
            true_label=int(true_label),
            predicted_label=int(predicted_label),
            probability_all=float(probability_all),
            target_class=int(target_class),
            segmentation=segments,
            n_superpixels=n_segments,
            superpixel_coefficients=coefficients,
            signed_attribution=signed_attribution,
            positive_attribution=positive_attribution,
            surrogate_prediction=surrogate_prediction,
            surrogate_target_probability=surrogate_target_probability,
            surrogate_all_probability=surrogate_all_probability,
            surrogate_intercept=intercept,
            surrogate_out_of_range=surrogate_out_of_range,
            surrogate_r2=surrogate_r2,
            runtime_ms=elapsed_ms,
            adapter_tolerance=adapter_tolerance,
            adapter_probability_all=adapter_probability_all,
            canonical_probability_all=canonical_prob,
            reference_probability_all=reference_probability,
            adapter_reference_difference=float(adapter_reference_difference),
            adapter_canonical_difference=float(adapter_canonical_difference),
        )
