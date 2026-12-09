"""Reusable visualization utilities for Grad-CAM research.

Provides helpers for overlaying Grad-CAM heatmaps on images, building
multi-panel comparison figures, and saving artifacts. All functions operate
on CPU numpy arrays / PIL images and return matplotlib Figures so they can be
displayed inline in Jupyter or saved to disk.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from PIL import ImageOps


def resized_padded_rgb(image: Image.Image, size: int = 224) -> Image.Image:
    """Return the canonical square RGB view used by model preprocessing."""
    return ImageOps.pad(
        image.convert("RGB"), (size, size), method=Image.Resampling.BILINEAR,
        color=(0, 0, 0),
    )


def normalize_positive_attribution(attribution: np.ndarray) -> np.ndarray:
    """Normalize nonnegative attribution values for display only."""
    values = np.maximum(np.asarray(attribution, dtype=np.float32), 0.0)
    maximum = float(values.max()) if values.size else 0.0
    return values / maximum if maximum > 0 else values


def heatmap_to_uint8(
    heatmap: np.ndarray,
    cmap_name: str = "jet",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> np.ndarray:

    """Convert a normalized [0, 1] heatmap to a uint8 RGB colormap image.

    Parameters
    ----------
    heatmap:
        Array of shape (H, W) with values in [0, 1].
    cmap_name:
        Matplotlib colormap name.
    vmin, vmax:
        Optional clipping bounds applied before colormap.

    Returns
    -------
    np.ndarray
        uint8 array of shape (H, W, 3).
    """

    cmap = plt.get_cmap(cmap_name)
    hm = np.asarray(heatmap, dtype=np.float32)
    if vmin is not None:
        hm = np.clip(hm, vmin, None)
    if vmax is not None:
        hm = np.clip(hm, None, vmax)
    hm = np.clip(hm, 0.0, 1.0)
    rgba = cmap(hm)
    rgb = (rgba[:, :, :3] * 255).astype(np.uint8)
    return rgb


def overlay_heatmap(
    image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.5,
    cmap_name: str = "jet",
) -> Image.Image:

    """Overlay a Grad-CAM heatmap on an image.

    Parameters
    ----------
    image:
        PIL image (RGB) of any size; heatmap is resized to match.
    heatmap:
        Array of shape (H, W) with values in [0, 1].
    alpha:
        Blending factor in [0, 1]. Higher = more heatmap.
    cmap_name:
        Matplotlib colormap name.

    Returns
    -------
    PIL.Image.Image
        Blended RGB image.
    """

    img = image.convert("RGB")
    img_arr = np.asarray(img, dtype=np.float32)

    hm = np.asarray(heatmap, dtype=np.float32)
    if hm.shape[:2] != img_arr.shape[:2]:
        hm_pil = Image.fromarray((np.clip(hm, 0.0, 1.0) * 255).astype(np.uint8))
        hm_pil = hm_pil.resize((img_arr.shape[1], img_arr.shape[0]), Image.BILINEAR)
        hm = np.asarray(hm_pil, dtype=np.float32) / 255.0

    heatmap_rgb = heatmap_to_uint8(hm, cmap_name=cmap_name).astype(np.float32)

    blended = (1.0 - alpha) * img_arr + alpha * heatmap_rgb
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def make_grid(
    images,
    n_cols: int = 4,
    titles: Optional[list] = None,
    figsize_per_cell: Tuple[float, float] = (3.0, 3.0),
    cmap: Optional[str] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> plt.Figure:

    """Build a grid of images with optional titles.

    Parameters
    ----------
    images:
        List of PIL images or numpy arrays.
    n_cols:
        Number of columns.
    titles:
        Optional list of title strings, one per image.
    figsize_per_cell:
        (width, height) in inches per cell.
    cmap:
        Matplotlib colormap for single-channel arrays (e.g. heatmaps).
    vmin, vmax:
        Colormap bounds.

    Returns
    -------
    plt.Figure
    """

    n_images = len(images)
    n_rows = int(np.ceil(n_images / n_cols))
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(n_cols * figsize_per_cell[0], n_rows * figsize_per_cell[1])
    )

    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)

    for idx in range(n_rows * n_cols):
        ax = axes.flat[idx]
        ax.axis("off")

        if idx < n_images:
            img = images[idx]
            if isinstance(img, Image.Image):
                ax.imshow(img.convert("RGB"))
            else:
                arr = np.asarray(img)
                if arr.ndim == 2:
                    ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax)
                else:
                    ax.imshow(arr)

            if titles is not None and idx < len(titles):
                ax.set_title(titles[idx], fontsize=8)
        else:
            ax.set_visible(False)

    fig.tight_layout()
    return fig


def save_figure(fig: plt.Figure, path: Path, dpi: int = 150) -> None:

    """Save a matplotlib figure, creating parent directories as needed."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")


def close_figure(fig: plt.Figure) -> None:

    """Close a matplotlib figure to free memory."""

    plt.close(fig)


def pil_to_numpy(image: Image.Image) -> np.ndarray:

    """Convert a PIL image to a uint8 RGB numpy array."""

    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def numpy_to_pil(arr: np.ndarray) -> Image.Image:

    """Convert a uint8 RGB numpy array to a PIL image."""

    arr = np.asarray(arr)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")
