"""Session report rendering and export helpers."""

from __future__ import annotations

import io
import json
import zipfile

import numpy as np
from PIL import Image


def render_overlay(rgb: np.ndarray, attribution: np.ndarray, signed: bool = False) -> np.ndarray:
    from matplotlib import colormaps

    values = np.asarray(attribution, dtype=np.float64)
    if signed:
        scale = float(np.max(np.abs(values)))
        scaled = values / scale if scale else np.zeros_like(values)
        heat = colormaps["RdBu_r"]((scaled + 1.0) / 2.0)[..., :3]
        alpha = 0.65 * np.abs(scaled)[..., None]
    else:
        values = np.maximum(values, 0)
        scale = float(values.max())
        scaled = values / scale if scale else np.zeros_like(values)
        heat = colormaps["magma"](scaled)[..., :3]
        alpha = 0.60 * scaled[..., None]
    base = np.asarray(rgb, dtype=np.float64)
    if base.max(initial=0) > 1.0:
        base /= 255.0
    return np.uint8(np.clip((base * (1 - alpha) + heat * alpha) * 255, 0, 255))


def build_session_archive(
    rgb: np.ndarray,
    probabilities: np.ndarray,
    target: int,
    device: str,
    inference_ms: float,
    explanations: dict,
    segments: np.ndarray | None,
) -> bytes:
    """Build the dashboard's downloadable prediction and XAI session ZIP."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    metadata = {
        "project": "XAI-Guard",
        "purpose": "Research prototype; not for diagnosis",
        "probability_hem": float(probabilities[0]),
        "probability_all": float(probabilities[1]),
        "target": "ALL" if target else "HEM",
        "threshold": 0.75,
        "device": str(device),
        "precision": "FP32",
        "tta_rotations": [0, 1, 2, 3],
        "inference_ms": float(inference_ms),
        "explanations": {name: info for name, (_, info) in explanations.items()},
    }
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("prediction.json", json.dumps(metadata, indent=2))
        for name, (attribution, _) in explanations.items():
            filename = name.lower().replace("-", "_")
            array_buffer = io.BytesIO()
            np.save(array_buffer, attribution)
            bundle.writestr(f"{filename}_attribution.npy", array_buffer.getvalue())
            preview = Image.fromarray(
                render_overlay(rgb, attribution, signed=name in ("LIME", "SHAP"))
            )
            image_buffer = io.BytesIO()
            preview.save(image_buffer, format="PNG")
            bundle.writestr(f"{filename}_overlay.png", image_buffer.getvalue())
        if segments is not None:
            segment_buffer = io.BytesIO()
            np.save(segment_buffer, segments)
            bundle.writestr("shared_slic_segments.npy", segment_buffer.getvalue())
    return archive.getvalue()
