"""Kernel SHAP for the repository's shared SLIC superpixel representation."""

from __future__ import annotations

import numpy as np


def explain_kernel_shap(
    predict_probabilities,
    image_rgb: np.ndarray,
    segments: np.ndarray,
    target_class: int,
    *,
    nsamples: int = 1000,
    seed: int = 42,
    batch_size: int = 32,
    baseline: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> dict[str, object]:
    """Explain a target-class probability using a black RGB masking baseline.

    ``image_rgb`` is the preprocessed RGB input in [0, 1], and ``segments``
    must be the same contiguous SLIC labels used by any companion LIME result.
    The callable returns probabilities in (HEM, ALL) order.
    """
    import shap

    rgb = np.asarray(image_rgb, dtype=np.float32)
    seg = np.asarray(segments, dtype=np.int32)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or seg.shape != rgb.shape[:2]:
        raise ValueError("Image must be HxWx3 RGB and segmentation must match its spatial shape")
    ids = np.unique(seg)
    if not np.array_equal(ids, np.arange(len(ids))):
        raise ValueError("Segmentation IDs must be contiguous and start at zero")
    if target_class not in (0, 1):
        raise ValueError("target_class must be 0 (HEM) or 1 (ALL)")

    n_segments = len(ids)
    baseline_rgb = np.asarray(baseline, dtype=np.float32).reshape(1, 1, 3)

    def mask_predict(masks: np.ndarray) -> np.ndarray:
        masks = np.atleast_2d(np.asarray(masks, dtype=np.float32))
        if masks.shape[1] != n_segments:
            raise ValueError("SHAP mask width does not match the shared segmentation")
        outputs: list[np.ndarray] = []
        for start in range(0, len(masks), batch_size):
            batch_masks = masks[start : start + batch_size]
            present = batch_masks[:, seg][..., None]
            masked = np.where(present > 0.5, rgb[None, ...], baseline_rgb)
            probabilities = np.asarray(predict_probabilities(masked), dtype=np.float64)
            if probabilities.shape != (len(masked), 2) or not np.isfinite(probabilities).all():
                raise ValueError("Prediction adapter must return finite probabilities of shape (N, 2)")
            outputs.append(probabilities[:, target_class])
        return np.concatenate(outputs)

    background = np.zeros((1, n_segments), dtype=np.float32)
    full = np.ones((1, n_segments), dtype=np.float32)
    rng_state = np.random.get_state()
    try:
        np.random.seed(seed)
        explainer = shap.KernelExplainer(mask_predict, background, link="identity")
        values = explainer.shap_values(
            full, nsamples=nsamples, l1_reg=0.0, silent=True
        )
    finally:
        np.random.set_state(rng_state)

    if isinstance(values, list):
        values = values[0]
    coefficients = np.asarray(values, dtype=np.float64).reshape(-1)
    if coefficients.shape != (n_segments,) or not np.isfinite(coefficients).all():
        raise RuntimeError("Kernel SHAP returned invalid superpixel values")

    base_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    target_probability = float(mask_predict(full)[0])
    reconstructed = base_value + float(coefficients.sum())
    return {
        "coefficients": coefficients,
        "attribution": coefficients[seg],
        "base_value": base_value,
        "target_probability": target_probability,
        "reconstructed_probability": reconstructed,
        "additivity_error": abs(reconstructed - target_probability),
    }
