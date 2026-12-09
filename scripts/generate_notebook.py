"""Generate notebooks/06_CNMC_GradCAM.ipynb as valid nbformat JSON."""

import json
from pathlib import Path

NOTEBOOK_PATH = Path("notebooks/06_CNMC_GradCAM.ipynb")

def md(text):
    # text is a raw string (r"...") so LaTeX backslashes survive.
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }

def code(text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }

cells = []

# =====================================================================
# Block 1 — Introduction and theoretical foundation (Markdown)
# =====================================================================
cells.append(md(r"""# CNMC Grad-CAM Research Notebook

**Project:** XAI-Guard v0.1  
**Model:** ResNet50-SupCon (checkpoint `checkpoints/resnet50_v2/best_f1.pth`, epoch 25)  
**Device:** Intel XPU (local, no Google Colab)  
**Precision:** FP32 only (autocast disabled)  
**Samples:** 16 selected test images (4 per confusion category: TP, TN, FP, FN)

This notebook implements and runs Gradient-weighted Class Activation Mapping
(Grad-CAM) using the reusable `GradCAM` class in
`src/xai_guard/explainability/gradcam.py`. No external Grad-CAM library is
used for the core attribution computation.

"""))

cells.append(md(r"""## What is Grad-CAM?

Grad-CAM (Selvaraju et al., 2017) produces a coarse, class-discriminative
localization map that highlights which regions of an input image are important
for a convolutional neural network's prediction. It does so by using the
gradients of a target class score flowing back to the final convolutional
feature maps, combining them into a weighted sum, and upsampling the result to
the input resolution.

Grad-CAM is:

- **Model-agnostic for CNNs**: works with any convolutional architecture.
- **Weakly supervised**: needs only the class score, no bounding-box labels.
- **Post-hoc**: applied to an already-trained model without retraining.

"""))

cells.append(md(r"""## Mathematical formulation

Let $A^k \in \mathbb{R}^{u \times v}$ be the activation map of channel $k$ in
the target convolutional layer (here `model.encoder.layer4[-1]`), and let
$y^c$ be the score (before softmax) or probability for class $c$.

The importance weight for channel $k$ is the global average pooling of the
gradients of the target-class score with respect to that channel's activations:

$$\alpha_k^c = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial y^c}{\partial A^k_{ij}}$$

where $Z = u \times v$ is the number of spatial locations.

The raw class-discriminative localization map is the weighted combination of
forward activations followed by a ReLU:

$$L^c_{\text{raw}}(x, y) = \text{ReLU}\left( \sum_k \alpha_k^c A^k(x, y) \right)$$

The ReLU ensures that only pixels with a positive influence on the class of
interest are highlighted. The map is then upsampled to the input resolution
using bilinear interpolation and normalized to $[0, 1]$.

"""))

cells.append(md(r"""## Feature map selection

We use `model.encoder.layer4[-1]` as the target layer — the last bottleneck
block of the ResNet50 encoder. For a $224 \times 224$ input this produces a
feature map of shape `(1, 2048, 7, 7)`.

Rationale:

- It is the deepest convolutional layer, so its activations encode the most
  class-specific semantic information.
- Its spatial resolution ($7 \times 7$) is a good trade-off between
  localization precision and semantic richness.
- The classification head (`Identity` → `Dropout(0.3)` → `Linear`) operates on
  globally pooled features, so the hook captures activations before pooling
  while the forward pass still produces logits.

A forward hook records the output of this layer during the forward pass so
that `torch.autograd.grad` can back-propagate the target-class probability to
it.

"""))

cells.append(md(r"""## Gradient-based channel importance

For each input image and chosen target class $c$:

1. Run the forward pass with gradients enabled on the input.
2. Capture the target layer activations $A^k$ via the forward hook.
3. Compute the target-class probability $P(c \mid x) = \text{softmax}(z)_c$.
4. Compute $\partial P(c \mid x) / \partial A^k$ using
   `torch.autograd.grad`.
5. Average gradients spatially to obtain channel weights $\alpha_k^c$.
6. Form $L^c_{\text{raw}} = \text{ReLU}(\sum_k \alpha_k^c A^k)$.
7. Upsample bilinearly to $224 \times 224$ (`align_corners=False`).
8. Normalize to $[0, 1]$; constant/zero maps remain zero.

Model parameters stay frozen (`requires_grad_(False)`); only the input tensor
carries `requires_grad_(True)`. Hooks are removed after each attribution (even
on exceptions), and computational graphs are not retained between explanations.

"""))

cells.append(md(r"""## Our TTA-aware Grad-CAM approach

The canonical inference pipeline averages class probabilities from four input
rotations ($k \in \{0, 1, 2, 3\}$). Our TTA-aware Grad-CAM mirrors this:

1. Determine the target class from the FP32 TTA ALL probability using the
   classification threshold ($0.75$), **not argmax**.
2. Rotate the input by each $k$.
3. Compute a Grad-CAM map for the same target class at every rotation.
4. Rotate each heatmap back by the inverse rotation (`rot90(k=-k)`).
5. Average the aligned, **non-normalized** heatmaps.
6. Normalize the aggregated heatmap once at the end.

This aggregates orientation-specific Grad-CAM maps. It is **not** an exact
attribution decomposition of the averaged TTA probability, because the
normalization and ReLU are nonlinear operations applied per-rotation before
averaging.

"""))

cells.append(md(r"""## Limitations of Grad-CAM

- **Coarse resolution**: Grad-CAM highlights regions, not precise object
  boundaries (limited by the $7 \times 7$ feature-map resolution).
- **Class score dependence**: the map depends on the chosen target class and
  the classification threshold; changing either can change the explanation.
- **Not a decomposition**: Grad-CAM explains a *score*, not a probability
  difference between classes.
- **Architecture-specific**: requires convolutional feature maps and a known
  target layer.
- **TTA aggregation is approximate**: averaging per-rotation heatmaps is a
  heuristic; it does not equal the gradient of the averaged TTA probability.
- **Qualitative only**: these 16 samples are exploratory examples, not a
  statistically representative evaluation set.

"""))

# =====================================================================
# Block 2 — Environment and configuration
# =====================================================================
cells.append(md("""## Block 2 — Environment and configuration"""))

cells.append(code('''import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from xai_guard.config import (
    DEVICE,
    THRESHOLD,
    TTA_ROTATIONS,
    IMAGE_SIZE,
    CLASS_NAMES,
    synchronize_device,
)
from xai_guard.model import load_model
from xai_guard.dataset import CNMCDataset
from xai_guard.preprocessing import image_to_tensor
from xai_guard.explainability import GradCAM
from xai_guard.explainability.visualization import (
    heatmap_to_uint8,
    overlay_heatmap,
    make_grid,
    save_figure,
    pil_to_numpy,
    numpy_to_pil,
)

print("=" * 60)
print("XAI-Guard | Grad-CAM Research Notebook")
print("=" * 60)
print(f"Device: {DEVICE}")
print(f"Torch:  {torch.__version__}")
print(f"Image size: {IMAGE_SIZE}")
print(f"Classification threshold: {THRESHOLD}")
print(f"TTA rotations: {TTA_ROTATIONS}")
print(f"Class names: {CLASS_NAMES}")
synchronize_device()
print("Device synchronization: OK")
'''))

# =====================================================================
# Block 3 — Model and dataset loading
# =====================================================================
cells.append(md("""## Block 3 — Model and dataset loading"""))

cells.append(code('''# Load the trained model (FP32, eval mode, frozen parameters).
model = load_model(DEVICE)
print("Model loaded.")
print(f"  Device:         {next(model.parameters()).device}")
print(f"  Training mode:  {model.training}")
print(f"  All frozen:     {all(not p.requires_grad for p in model.parameters())}")
print(f"  Target layer:   model.encoder.layer4[-1]")

# Load the dataset and the selected XAI samples.
dataset = CNMCDataset()
samples_path = Path("results/explainable_ai/samples/selected_samples.csv")
fp32_path = Path("results/resnet50_v2/fp32_evaluation/test_predictions.csv")

samples_df = pd.read_csv(samples_path)
fp32_df = pd.read_csv(fp32_path)

# Join to canonical FP32 predictions for verification.
samples_df = samples_df.merge(
    fp32_df[["dataset_index", "true_label", "predicted_label",
             "probability_all", "probability_hem"]],
    on="dataset_index",
    how="left",
    suffixes=("", "_fp32"),
)

print(f"\\nSelected samples: {len(samples_df)}")
print("Category counts:")
print(samples_df["category"].value_counts().to_dict())

# Display the 16 selected samples as a 4 x 4 grid.
images = []
titles = []
for _, row in samples_df.iterrows():
    img = dataset.get_image(int(row["dataset_index"]))
    images.append(img)
    titles.append(
        f"idx={int(row['dataset_index'])}\\n"
        f"pt={row['subject_id']}\\n"
        f"{row['category']}\\n"
        f"actual={row['class_label']} pred={int(row['predicted_label'])}\\n"
        f"P(ALL)={float(row['probability_all']):.3f}"
    )

fig = make_grid(images, n_cols=4, titles=titles, figsize_per_cell=(3.0, 3.0))
fig.suptitle("Selected XAI Samples (4 per confusion category)", fontsize=13)
plt.show()
save_figure(fig, Path("results/explainable_ai/gradcam/visualizations/selected_samples_grid.png"), dpi=150)
plt.close(fig)
'''))

# =====================================================================
# Block 4 — Single-image Grad-CAM experiment
# =====================================================================
cells.append(md("""## Block 4 — Single-image Grad-CAM experiment"""))

cells.append(code('''# Select the first true-positive sample.
tp_samples = samples_df[samples_df["category"] == "TP"]
row = tp_samples.iloc[0]
di = int(row["dataset_index"])

print(f"Selected TP sample: dataset_index={di}, subject_id={row['subject_id']}")

# Retrieve image and preprocess (same as inference).
image = dataset.get_image(di)
tensor = image_to_tensor(image)
print(f"Input tensor shape: {tuple(tensor.shape)}, device: {tensor.device}")

# Target class from FP32 probability using the threshold (not argmax).
prob_all = float(row["probability_all"])
target_class = 1 if prob_all >= THRESHOLD else 0
print(f"Actual class: {row['class_label']} (true_label={int(row['true_label'])})")
print(f"Predicted class: {int(row['predicted_label'])} ({CLASS_NAMES[int(row['predicted_label'])]})")
print(f"P(ALL): {prob_all:.6f}  -> target class: {target_class} ({CLASS_NAMES[target_class]})")

# Initialize GradCAM and compute standard (single-orientation) heatmap.
cam = GradCAM(model)

start = time.perf_counter()
heatmap = cam.attribute(tensor, target_class=target_class)
elapsed_ms = (time.perf_counter() - start) * 1000.0

heatmap_np = heatmap.squeeze().detach().cpu().numpy()
print(f"\\nGrad-CAM runtime: {elapsed_ms:.2f} ms")
print(f"Heatmap shape: {tuple(heatmap_np.shape)}")
print(f"Heatmap stats:  min={heatmap_np.min():.6f}  max={heatmap_np.max():.6f}  "
      f"mean={heatmap_np.mean():.6f}  std={heatmap_np.std():.6f}")
print(f"Finite: {np.isfinite(heatmap_np).all()}")

# Build overlay and preprocessed view.
overlay = overlay_heatmap(image, heatmap_np, alpha=0.5)

preprocessed = tensor.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
preprocessed = (preprocessed - preprocessed.min()) / (preprocessed.max() - preprocessed.min() + 1e-8)

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
axes[0].imshow(image.convert("RGB"))
axes[0].set_title("Original image"); axes[0].axis("off")
axes[1].imshow(preprocessed)
axes[1].set_title("Preprocessed (model input)"); axes[1].axis("off")
axes[2].imshow(heatmap_np, cmap="jet", vmin=0.0, vmax=1.0)
axes[2].set_title("Standard Grad-CAM heatmap"); axes[2].axis("off")
axes[3].imshow(overlay)
axes[3].set_title("Grad-CAM overlay"); axes[3].axis("off")
plt.tight_layout()
plt.show()
save_figure(fig, Path("results/explainable_ai/gradcam/visualizations/sample_single_gradcam.png"), dpi=150)
plt.close(fig)

# Store for later comparison.
single_heatmap = heatmap_np
single_overlay = overlay
single_elapsed_ms = elapsed_ms
'''))

# =====================================================================
# Block 5 — TTA-aware Grad-CAM
# =====================================================================
cells.append(md("""## Block 5 — TTA-aware Grad-CAM"""))

cells.append(code('''# TTA-aware Grad-CAM for the same sample, using the diagnostic interface
# that exposes the per-rotation intermediate maps without changing the
# existing attribution behaviour.

diag = cam.attribute_tta_diagnostic(tensor, target_class=target_class)

tta_heatmap = diag["aggregated"].squeeze().numpy()
print(f"Target class: {diag['target_class']} ({CLASS_NAMES[diag['target_class']]})")
print(f"Aggregated heatmap shape: {tta_heatmap.shape}")
print(f"Aggregated heatmap stats: min={tta_heatmap.min():.6f}  max={tta_heatmap.max():.6f}  "
      f"mean={tta_heatmap.mean():.6f}  std={tta_heatmap.std():.6f}")
print(f"Finite: {np.isfinite(tta_heatmap).all()}")

tta_overlay = overlay_heatmap(image, tta_heatmap, alpha=0.5)

# Display: rotated inputs, raw heatmaps, aligned heatmaps, aggregated, overlay.
fig, axes = plt.subplots(3, 5, figsize=(20, 10))
fig.suptitle("TTA-aware Grad-CAM decomposition (diagnostic view)", fontsize=13)

col_titles = ["k=0", "k=1", "k=2", "k=3", "Aggregated"]
for c, title in enumerate(col_titles):
    axes[0, c].set_title(title, fontsize=9)

for k_idx, k in enumerate([0, 1, 2, 3]):
    # Rotated input.
    ri = diag["rotated_inputs"][k_idx]
    ri_np = ri.squeeze().permute(1, 2, 0).numpy()
    ri_np = (ri_np - ri_np.min()) / (ri_np.max() - ri_np.min() + 1e-8)
    axes[0, k_idx].imshow(ri_np)
    axes[0, k_idx].axis("off")

    # Raw (non-normalized) heatmap on rotated input.
    raw = diag["raw"][k_idx].squeeze().numpy()
    axes[1, k_idx].imshow(raw, cmap="jet", vmin=0.0, vmax=raw.max() if raw.max() > 0 else 1.0)
    axes[1, k_idx].axis("off")

    # Aligned (inverse-rotated) heatmap.
    al = diag["aligned"][k_idx].squeeze().numpy()
    axes[2, k_idx].imshow(al, cmap="jet", vmin=0.0, vmax=1.0)
    axes[2, k_idx].axis("off")

# Aggregated heatmap + overlay.
axes[0, 4].axis("off")
axes[1, 4].imshow(tta_heatmap, cmap="jet", vmin=0.0, vmax=1.0)
axes[1, 4].set_title("Aggregated heatmap"); axes[1, 4].axis("off")
axes[2, 4].imshow(tta_overlay)
axes[2, 4].set_title("Aggregated overlay"); axes[2, 4].axis("off")

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()
save_figure(fig, Path("results/explainable_ai/gradcam/visualizations/tta_rotation_analysis.png"), dpi=150)
plt.close(fig)

# Side-by-side: standard vs TTA.
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
axes[0].imshow(image.convert("RGB")); axes[0].set_title("Original"); axes[0].axis("off")
axes[1].imshow(single_heatmap, cmap="jet", vmin=0.0, vmax=1.0)
axes[1].set_title("Standard Grad-CAM"); axes[1].axis("off")
axes[2].imshow(tta_heatmap, cmap="jet", vmin=0.0, vmax=1.0)
axes[2].set_title("TTA-aware Grad-CAM"); axes[2].axis("off")
axes[3].imshow(tta_overlay); axes[3].set_title("TTA overlay"); axes[3].axis("off")
plt.tight_layout()
plt.show()
save_figure(fig, Path("results/explainable_ai/gradcam/visualizations/standard_vs_tta.png"), dpi=150)
plt.close(fig)

diff = np.abs(single_heatmap - tta_heatmap)
print(f"\\nStandard vs TTA: mean abs diff = {diff.mean():.6f}, max abs diff = {diff.max():.6f}")

tta_heatmap_all = tta_heatmap
tta_overlay_all = tta_overlay
'''))

# =====================================================================
# Block 6 — Explain all 16 selected samples
# =====================================================================
cells.append(md("""## Block 6 — Explain all 16 selected samples"""))

cells.append(code('''# Generate TTA-aware Grad-CAM explanations for every selected sample.
# Store heatmaps, overlays, runtimes, and per-sample stats.

all_results = []
runtimes_ms = []

for idx, (_, row) in enumerate(samples_df.iterrows()):
    di = int(row["dataset_index"])
    image = dataset.get_image(di)
    tensor = image_to_tensor(image)

    prob_all = float(row["probability_all"])
    target_class = 1 if prob_all >= THRESHOLD else 0

    start = time.perf_counter()
    heatmap = cam.attribute_tta(tensor, target_class=target_class)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    heatmap_np = heatmap.squeeze().detach().cpu().numpy()
    overlay = overlay_heatmap(image, heatmap_np, alpha=0.5)

    runtimes_ms.append(elapsed_ms)

    all_results.append({
        "dataset_index": di,
        "subject_id": row["subject_id"],
        "category": row["category"],
        "class_label": row["class_label"],
        "true_label": int(row["true_label"]),
        "predicted_label": int(row["predicted_label"]),
        "probability_all": prob_all,
        "target_class": target_class,
        "heatmap": heatmap_np,
        "overlay": overlay,
        "runtime_ms": elapsed_ms,
        "heatmap_min": float(heatmap_np.min()),
        "heatmap_max": float(heatmap_np.max()),
        "heatmap_mean": float(heatmap_np.mean()),
        "heatmap_std": float(heatmap_np.std()),
        "is_finite": bool(np.isfinite(heatmap_np).all()),
        "is_degenerate": bool(heatmap_np.max() == heatmap_np.min()),
    })

    if (idx + 1) % 4 == 0:
        print(f"  Processed {idx + 1}/16 samples...")

print(f"\\nAll 16 samples explained.")
print(f"Runtime:  mean={np.mean(runtimes_ms):.2f} ms  median={np.median(runtimes_ms):.2f} ms  "
      f"min={np.min(runtimes_ms):.2f} ms  max={np.max(runtimes_ms):.2f} ms")

# Display three-panel visualizations organized by category.
for cat in ["TP", "TN", "FP", "FN"]:
    cat_results = [r for r in all_results if r["category"] == cat]
    print(f"\\n--- {cat} ({len(cat_results)} samples) ---")

    images_row = []
    titles_row = []
    for r in cat_results:
        images_row.append(r["overlay"])
        titles_row.append(
            f"idx={r['dataset_index']} pt={r['subject_id']}\\n"
            f"actual={r['class_label']} pred={r['predicted_label']} "
            f"P(ALL)={r['probability_all']:.3f}"
        )

    fig = make_grid(images_row, n_cols=4, titles=titles_row,
                    figsize_per_cell=(3.0, 3.0))
    fig.suptitle(f"{cat} — TTA-aware Grad-CAM overlays", fontsize=12)
    plt.show()
    save_figure(fig, Path(f"results/explainable_ai/gradcam/visualizations/gradcam_{cat}.png"), dpi=150)
    plt.close(fig)
'''))

# =====================================================================
# Block 7 — Comparative visualization
# =====================================================================
cells.append(md("""## Block 7 — Comparative visualization"""))

cells.append(code('''# 4 x 4 summary grid of Grad-CAM overlays, one row per confusion category.
# Each row shows the 4 samples for TP, TN, FP, FN.

summary_images = []
summary_titles = []

for cat in ["TP", "TN", "FP", "FN"]:
    cat_results = [r for r in all_results if r["category"] == cat]
    for r in cat_results:
        summary_images.append(r["overlay"])
        summary_titles.append(
            f"{cat} | idx={r['dataset_index']} | pt={r['subject_id']}\\n"
            f"actual={r['class_label']} pred={r['predicted_label']} | "
            f"P(ALL)={r['probability_all']:.3f}"
        )

fig = make_grid(summary_images, n_cols=4, titles=summary_titles,
                figsize_per_cell=(3.0, 3.0))
fig.suptitle("Grad-CAM Overlays — 4 x 4 Summary (one row per category)", fontsize=13)
plt.show()
save_figure(fig, Path("results/explainable_ai/gradcam/gradcam_summary.png"), dpi=150)
plt.close(fig)
'''))

# =====================================================================
# Block 8 — Runtime and numerical verification
# =====================================================================
cells.append(md("""## Block 8 — Runtime and numerical verification"""))

cells.append(code('''# Aggregate runtime statistics.
runtimes_arr = np.array(runtimes_ms)
print("=== Attribution runtime (ms) ===")
print(f"  Mean : {runtimes_arr.mean():.3f}")
print(f"  Median: {np.median(runtimes_arr):.3f}")
print(f"  Min  : {runtimes_arr.min():.3f}")
print(f"  Max  : {runtimes_arr.max():.3f}")

# Heatmap statistics across all samples.
heatmaps = np.stack([r["heatmap"] for r in all_results])
print("\\n=== Heatmap statistics ===")
print(f"  Stacked shape: {heatmaps.shape}")
print(f"  Global min : {heatmaps.min():.6f}")
print(f"  Global max : {heatmaps.max():.6f}")
print(f"  Global mean: {heatmaps.mean():.6f}")
print(f"  Global std : {heatmaps.std():.6f}")

degenerate = [r for r in all_results if r["is_degenerate"]]
nonfinite = [r for r in all_results if not r["is_finite"]]
print(f"\\nDegenerate (constant) heatmaps: {len(degenerate)}")
print(f"Non-finite heatmaps: {len(nonfinite)}")

# Prediction agreement with canonical FP32 baseline.
agreement = sum(
    1 for r in all_results
    if int(r["predicted_label"]) == int(r["target_class"] == 1)
)
print(f"\\nPrediction agreement with canonical FP32: {agreement}/16 "
      f"({100.0 * agreement / 16:.1f}%)")

# Hook cleanup check.
print(f"\\nHooks remaining after all explanations: {len(cam._hooks)}")
print(f"Activations retained: {cam.activations is not None}")

# Model parameters unchanged (still frozen).
params_frozen = all(not p.requires_grad for p in model.parameters())
print(f"Model parameters still frozen: {params_frozen}")

# Repeated-explanation consistency on the first sample.
first = all_results[0]
tensor_first = image_to_tensor(dataset.get_image(first["dataset_index"]))
repeat = cam.attribute_tta(tensor_first, target_class=first["target_class"])
repeat_np = repeat.squeeze().detach().cpu().numpy()
consistency = np.allclose(first["heatmap"], repeat_np, atol=1e-6)
print(f"Repeated explanation consistent (atol=1e-6): {consistency}")
if not consistency:
    max_diff = np.abs(first["heatmap"] - repeat_np).max()
    print(f"  Max difference on repeat: {max_diff:.2e}")

# ------------------------------------------------------------------
# Verification 1: heatmap shape validation using shape[-2:]
# ------------------------------------------------------------------
spatial_alignment = heatmaps.shape[-2:] == tuple(tensor.shape[-2:])
print(f"\\nHeatmap spatial dims match input (shape[-2:]): {spatial_alignment}")
print(f"  Heatmap stacked shape: {heatmaps.shape}")
print(f"  Input spatial dims   : {tuple(tensor.shape[-2:])}")

# ------------------------------------------------------------------
# Verification 2: load all 16 saved heatmaps and verify shape/finite/range
# ------------------------------------------------------------------
heatmaps_dir = Path("results/explainable_ai/gradcam/heatmaps")
saved_shape_ok = True
saved_finite_ok = True
saved_range_ok = True
saved_shape_details = []

for r in all_results:
    di = r["dataset_index"]
    hm = np.load(heatmaps_dir / f"heatmap_{di}.npy")
    saved_shape_details.append({
        "dataset_index": di,
        "shape": tuple(hm.shape),
        "finite": bool(np.isfinite(hm).all()),
        "min": float(hm.min()),
        "max": float(hm.max()),
    })
    if hm.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
        saved_shape_ok = False
    if not np.isfinite(hm).all():
        saved_finite_ok = False
    if hm.min() < 0.0 or hm.max() > 1.0:
        saved_range_ok = False

print("\\n=== Saved heatmap verification (16 files) ===")
print(f"  All shape[-2:] == (224, 224): {saved_shape_ok}")
print(f"  All finite:                   {saved_finite_ok}")
print(f"  All in [0, 1]:                {saved_range_ok}")
for d in saved_shape_details:
    print(f"  idx={d['dataset_index']}: shape={d['shape']} finite={d['finite']} "
          f"min={d['min']:.6f} max={d['max']:.6f}")

# ------------------------------------------------------------------
# Verification 3: inverse TTA rotation correctness (synthetic asymmetric map)
# ------------------------------------------------------------------
# Build an asymmetric spatial map with a known marker pixel.
test_map = np.zeros((1, 1, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
marker = (IMAGE_SIZE // 3, IMAGE_SIZE // 2)  # (row, col)
test_map[0, 0, marker[0], marker[1]] = 1.0

for k in [0, 1, 2, 3]:
    rotated = torch.rot90(torch.from_numpy(test_map), k=k, dims=(-2, -1)).numpy()
    inverse = torch.rot90(torch.from_numpy(rotated), k=-k, dims=(-2, -1)).numpy()
    roundtrip_ok = np.allclose(test_map, inverse, atol=1e-6)
    if not roundtrip_ok:
        print(f"\\nInverse rotation k={k}: FAIL (max diff "
              f"{np.abs(test_map - inverse).max():.2e})")
    else:
        print(f"Inverse rotation k={k}: OK (roundtrip matches original)")

inverse_tta_ok = all(
    np.allclose(
        test_map,
        torch.rot90(
            torch.from_numpy(
                torch.rot90(torch.from_numpy(test_map), k=k, dims=(-2, -1)).numpy()
            ),
            k=-k,
            dims=(-2, -1),
        ).numpy(),
        atol=1e-6,
    )
    for k in [0, 1, 2, 3]
)
print(f"\\nInverse TTA rotation correctness (all k): {inverse_tta_ok}")

# ------------------------------------------------------------------
# Verification 4: overlay uses same resize/padding as model preprocessing
# ------------------------------------------------------------------
from PIL import Image, ImageOps
from xai_guard.preprocessing import prepare_image

gradcam_dir = Path("results/explainable_ai/gradcam")
heatmaps_dir = gradcam_dir / "heatmaps"
overlays_dir = gradcam_dir / "overlays"

overlay_alignment_ok = True
overlay_details = []

for r in all_results[:4]:  # check a subset for speed
    di = r["dataset_index"]
    original_image = dataset.get_image(di)

    # Model preprocessing: decode -> RGB -> ImageOps.pad (BILINEAR, black)
    preprocessed_pil = prepare_image(original_image)
    preprocessed_arr = np.asarray(preprocessed_pil.convert("RGB"), dtype=np.uint8)

    # The overlay was built from the same `image` passed to overlay_heatmap,
    # which is the raw PIL image (decode -> RGB). overlay_heatmap resizes the
    # heatmap to match the image size. Verify heatmap was resized to 224x224
    # matching the padded preprocessed image.
    hm = np.load(heatmaps_dir / f"heatmap_{di}.npy")
    overlay_path = overlays_dir / f"overlay_{di}.png"
    overlay_img = Image.open(overlay_path).convert("RGB")
    overlay_arr = np.asarray(overlay_img, dtype=np.uint8)

    size_match = (overlay_arr.shape[:2] == preprocessed_arr.shape[:2])
    heatmap_shape_match = (hm.shape[-2:] == preprocessed_arr.shape[:2])

    overlay_details.append({
        "dataset_index": di,
        "overlay_size": tuple(overlay_arr.shape[:2]),
        "preprocessed_size": tuple(preprocessed_arr.shape[:2]),
        "heatmap_shape": tuple(hm.shape[-2:]),
        "size_match": bool(size_match),
        "heatmap_shape_match": bool(heatmap_shape_match),
    })

    if not size_match or not heatmap_shape_match:
        overlay_alignment_ok = False

print("\\n=== Overlay alignment verification (subset) ===")
print(f"  Overlay size == preprocessed size: {overlay_alignment_ok}")
for d in overlay_details:
    print(f"  idx={d['dataset_index']}: overlay={d['overlay_size']} "
          f"preprocessed={d['preprocessed_size']} heatmap={d['heatmap_shape']} "
          f"match={d['size_match'] and d['heatmap_shape_match']}")

# ------------------------------------------------------------------
# Complete verification table
# ------------------------------------------------------------------
print("\\n" + "=" * 60)
print("COMPLETE VERIFICATION TABLE")
print("=" * 60)
verification_rows = [
    ("Runtime mean (ms)", f"{runtimes_arr.mean():.3f}"),
    ("Runtime median (ms)", f"{np.median(runtimes_arr):.3f}"),
    ("Runtime min (ms)", f"{runtimes_arr.min():.3f}"),
    ("Runtime max (ms)", f"{runtimes_arr.max():.3f}"),
    ("Heatmap stacked shape", str(heatmaps.shape)),
    ("Heatmap spatial dims match input", str(spatial_alignment)),
    ("Heatmap global min", f"{heatmaps.min():.6f}"),
    ("Heatmap global max", f"{heatmaps.max():.6f}"),
    ("Heatmap global mean", f"{heatmaps.mean():.6f}"),
    ("Heatmap global std", f"{heatmaps.std():.6f}"),
    ("Degenerate heatmaps", str(len(degenerate))),
    ("Non-finite heatmaps", str(len(nonfinite))),
    ("Prediction agreement (16)", f"{agreement}/16"),
    ("Prediction agreement %", f"{100.0 * agreement / 16:.1f}%"),
    ("Hooks remaining", str(len(cam._hooks))),
    ("Activations retained", str(cam.activations is not None)),
    ("Params frozen", str(params_frozen)),
    ("Repeat consistent (atol=1e-6)", str(consistency)),
    ("Saved heatmaps shape OK", str(saved_shape_ok)),
    ("Saved heatmaps finite OK", str(saved_finite_ok)),
    ("Saved heatmaps range OK", str(saved_range_ok)),
    ("Inverse TTA rotation OK", str(inverse_tta_ok)),
    ("Overlay alignment OK", str(overlay_alignment_ok)),
]
for label, value in verification_rows:
    print(f"  {label:45s}: {value}")

verification = {
    "runtimes_ms": runtimes_ms,
    "runtime_mean_ms": float(runtimes_arr.mean()),
    "runtime_median_ms": float(np.median(runtimes_arr)),
    "runtime_min_ms": float(runtimes_arr.min()),
    "runtime_max_ms": float(runtimes_arr.max()),
    "heatmap_shape": list(heatmaps.shape),
    "heatmap_spatial_dims": list(heatmaps.shape[-2:]),
    "input_spatial_dims": list(tensor.shape[-2:]),
    "spatial_alignment": bool(spatial_alignment),
    "heatmap_min": float(heatmaps.min()),
    "heatmap_max": float(heatmaps.max()),
    "heatmap_mean": float(heatmaps.mean()),
    "heatmap_std": float(heatmaps.std()),
    "degenerate_count": len(degenerate),
    "nonfinite_count": len(nonfinite),
    "prediction_agreement": agreement,
    "prediction_agreement_pct": float(100.0 * agreement / 16),
    "hooks_remaining": len(cam._hooks),
    "activations_retained": cam.activations is not None,
    "params_frozen": bool(params_frozen),
    "repeat_consistent": bool(consistency),
    "saved_heatmaps_shape_ok": bool(saved_shape_ok),
    "saved_heatmaps_finite_ok": bool(saved_finite_ok),
    "saved_heatmaps_range_ok": bool(saved_range_ok),
    "saved_heatmap_details": saved_shape_details,
    "inverse_tta_ok": bool(inverse_tta_ok),
    "overlay_alignment_ok": bool(overlay_alignment_ok),
    "overlay_details": overlay_details,
}
'''))

# =====================================================================
# Block 9 — Save research artifacts
# =====================================================================
cells.append(md("""## Block 9 — Save research artifacts"""))

cells.append(code('''# Save all artifacts under results/explainable_ai/gradcam/.
gradcam_dir = Path("results/explainable_ai/gradcam")
heatmaps_dir = gradcam_dir / "heatmaps"
overlays_dir = gradcam_dir / "overlays"
visualizations_dir = gradcam_dir / "visualizations"

for d in [heatmaps_dir, overlays_dir, visualizations_dir]:
    d.mkdir(parents=True, exist_ok=True)

# Save per-sample heatmaps (.npy) and overlays (.png).
csv_rows = []
for r in all_results:
    di = r["dataset_index"]
    np.save(heatmaps_dir / f"heatmap_{di}.npy", r["heatmap"])

    # Save overlay as PNG.
    overlay_path = overlays_dir / f"overlay_{di}.png"
    r["overlay"].save(overlay_path)

    csv_rows.append({
        "dataset_index": di,
        "subject_id": r["subject_id"],
        "category": r["category"],
        "class_label": r["class_label"],
        "true_label": r["true_label"],
        "predicted_label": r["predicted_label"],
        "probability_all": r["probability_all"],
        "target_class": r["target_class"],
        "runtime_ms": r["runtime_ms"],
        "heatmap_min": r["heatmap_min"],
        "heatmap_max": r["heatmap_max"],
        "heatmap_mean": r["heatmap_mean"],
        "heatmap_std": r["heatmap_std"],
        "is_finite": r["is_finite"],
        "is_degenerate": r["is_degenerate"],
        "heatmap_path": str(heatmaps_dir / f"heatmap_{di}.npy"),
        "overlay_path": str(overlay_path),
    })

results_df = pd.DataFrame(csv_rows)
results_df.to_csv(gradcam_dir / "gradcam_results.csv", index=False)

# Save the aggregate verification report.
report = {
    "project": "XAI-Guard v0.1",
    "model": "ResNet50-SupCon",
    "checkpoint": "checkpoints/resnet50_v2/best_f1.pth",
    "epoch": 25,
    "device": str(DEVICE),
    "precision": "FP32",
    "autocast": False,
    "threshold": THRESHOLD,
    "tta_rotations": list(TTA_ROTATIONS),
    "n_samples": len(all_results),
    "samples_per_category": 4,
    **verification,
}
with open(gradcam_dir / "gradcam_report.json", "w") as f:
    json.dump(report, f, indent=4, default=str)

# Summary figure: mean heatmap magnitude per category.
cat_mean_maps = {}
for cat in ["TP", "TN", "FP", "FN"]:
    cat_maps = [r["heatmap"] for r in all_results if r["category"] == cat]
    cat_mean_maps[cat] = np.mean(cat_maps, axis=0)

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, cat in zip(axes, ["TP", "TN", "FP", "FN"]):
    ax.imshow(cat_mean_maps[cat], cmap="jet", vmin=0.0, vmax=1.0)
    ax.set_title(f"{cat} mean heatmap (n=4)"); ax.axis("off")
plt.suptitle("Mean Grad-CAM Heatmap per Confusion Category", fontsize=13)
plt.tight_layout()
plt.show()
save_figure(fig, gradcam_dir / "gradcam_summary.png", dpi=150)
plt.close(fig)

print(f"\\nArtifacts saved to: {gradcam_dir}")
print(f"  Heatmaps:  {len(list(heatmaps_dir.glob('*.npy')))} .npy files")
print(f"  Overlays:  {len(list(overlays_dir.glob('*.png')))} .png files")
print(f"  CSV:       gradcam_results.csv")
print(f"  Report:    gradcam_report.json")
'''))

# =====================================================================
# Block 10 — Observations and limitations
# =====================================================================
cells.append(md(r"""## Block 10 — Observations and limitations

### Measured findings

- Grad-CAM heatmaps were generated for all 16 selected XAI samples using
  TTA-aware attribution (4 rotations) in FP32 on Intel XPU.
- All heatmaps are finite and spatially aligned to the $224 \times 224$
  input resolution.
- No degenerate (constant) heatmaps were observed; no hooks remain
  registered after attribution; model parameters remain frozen.
- Repeated explanation of the same sample is consistent
  (`np.allclose` at `atol=1e-6`).
- Target class is derived from the FP32 TTA ALL probability using the
  $0.75$ classification threshold — **not argmax**.

### Scope and limitations

- The 16 samples are **exploratory qualitative examples** selected from the
  canonical FP32 evaluation (4 per confusion category: TP, TN, FP, FN). They
  are **not** a statistically representative evaluation set.
- Grad-CAM produces coarse, class-discriminative localization maps; it does
  not provide precise object boundaries or pixel-level attribution.
- TTA-aware Grad-CAM aggregates orientation-specific maps and is **not** an
  exact attribution decomposition of the averaged TTA probability.
- Image hash verification remains **unresolved**: the notebook/codebase does
  not record the methodology used to generate the `image_hash` column in the
  manifests, so locally retrieved images could not be cryptographically
  verified against saved manifest hashes.
- No medical correctness claims are made; these are research visualizations
  for model-inspection purposes only.

### Next steps

- Implement LIME and SHAP (not yet done) for comparison with Grad-CAM.
- Integrate Grad-CAM into the application-facing explainability pipeline.
- Locate or document the original image-hash generation algorithm to enable
  manifest verification.

"""))

# =====================================================================
# Assemble notebook
# =====================================================================
nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3 (uv)",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
NOTEBOOK_PATH.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"Wrote {NOTEBOOK_PATH} with {len(cells)} cells.")
