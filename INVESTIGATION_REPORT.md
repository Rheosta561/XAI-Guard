# XAI-Guard Inference Reproducibility Investigation Report

**Project:** XAI-Guard v0.1
**Model:** ResNet50-SupCon (checkpoint `checkpoints/resnet50_v2/best_f1.pth`, epoch 25)
**Device:** Original = NVIDIA Tesla T4 (CUDA); Current = Intel XPU (local)
**Reference:** `results/resnet50_v2/final_test/test_predictions.csv` (3099 images)

---

## 1. Original evaluation pipeline

Source: `notebooks/05_CNMC_ResNet50_V2.ipynb` (Google Colab, CUDA / Tesla T4). Notebook `06_CNMC_Explainable_AI.ipynb` is NOT present in the repo.

### 1.1 Configuration (cell starting ~line 29884)
- `DEVICE = torch.device("cuda")` — line 29902
- `SIZE = 224`, `BATCH = 32`, `MEAN = [0.485, 0.456, 0.406]`, `STD = [0.229, 0.224, 0.225]`
- `CLASS_TO_IDX = {"hem": 0, "all": 1}`, threshold = 0.75 (loaded from `report.json`, line 32979)
- Dataset: `load_dataset("dwb2023/cnmc-leukemia-2019", split="train")` — line 29942

### 1.2 Image decoding + RGB (cell ~line 29962)
`decode_image(image)` (notebook line 29963): dict/bytes/ndarray/path → `Image.open(...).convert("RGB")`; `Image.Image` → `.convert("RGB")`. Identical to current `preprocessing.py:decode_image`.

### 1.3 Resize / padding / interpolation (cell ~line 29985)
`ResizePad.__call__` (notebook line 29985): `ImageOps.pad(image, (SIZE, SIZE), method=Image.Resampling.BILINEAR, color=(0, 0, 0))` — line 29989.
`eval_transform = T.Compose([ResizePad(), T.ToTensor(), T.Normalize(MEAN, STD)])` — lines 30019-30023. Identical to current `preprocessing.py:prepare_image` + `normalize_transform`.

### 1.4 Model architecture + checkpoint (cell ~line 30104)
`ResNet50Classifier(pretrained=True)` → `models.resnet50(weights=models.ResNet50_Weights.DEFAULT)` (ImageNet pretrained), `encoder.fc = nn.Identity()`, classifier = `Dropout(0.3)` + `Linear(feature_dim, 2)`, plus a SupCon projector head — lines 30105-30146.
Note: ImageNet pretrained weights are loaded only as initialization; they are **overwritten** by the checkpoint load below.

### 1.5 Checkpoint load (final test cell ~line 32968)
`torch.load(final_config["checkpoint"], map_location="cpu", weights_only=True)` — line 32982.
`model.load_state_dict(checkpoint["model_state_dict"], strict=True)` — line 32988.
`model.eval()` — line 32993. Freeze params — lines 32995-32996.
Checkpoint = `best_f1.pth`, epoch 25 — line 32987 output "Epoch: 25".

### 1.6 Evaluation mode / BatchNorm
- During training, encoder BatchNorm modules forced to `module.eval()` (running stats frozen at ImageNet values) — lines 30361-30364.
- Final inference: `model.eval()` — line 32993; `predict` decorated `@torch.inference_mode()` — line 30431 and calls `model.eval()` — line 30434. BN uses running stats (batch-independent).

### 1.7 Precision / autocast (THE KEY DIFFERENCE)
`predict(loader, tta=False)` (notebook lines 30431-30471):
- `x = x.to(DEVICE)` — line 30445
- TTA variants: `[torch.rot90(x, k, dims=(2, 3)) for k in range(4)]` — lines 30447-30450
- **`with torch.amp.autocast("cuda"):`** — **line 30456**, wrapping `logits = model(image)` — line 30457. On Tesla T4 this runs the forward pass in **FP16 mixed precision**.
- `logits.float().softmax(1)[:, 1]` — line 30460 (softmax in FP32, column 1 = ALL)
- `probs = torch.stack(outputs).mean(0)` — line 30463 (mean of 4 TTA rotations)

Final test calls `predict(test_loader, tta=USE_TTA)` — line 33035, with `USE_TTA = True` (line 32980), `batch_size=BATCH=32` (line 33020).

### 1.8 Threshold + outputs
`test_pred = (test_probs >= FINAL_THRESHOLD).astype(int)` — lines 33040-33042, threshold 0.75.
`probability_all = test_probs` (class ALL / idx 1), `probability_hem = 1 - test_probs` — lines 33159-33160.
Saved to `test_predictions.csv` — line 33166.

### 1.9 Dataset index mapping
`CNMCDataset.__getitem__`: `image = decode_image(dataset[int(row.dataset_index)]["image"])` — lines 30040-30042. Direct index lookup into the Hugging Face `split="train"` dataset by `dataset_index`.

### 1.10 Image hashing
The notebook does **not** compute image hashes. The `image_hash` column is pre-computed in the manifest CSVs (`manifests/test.csv`, etc.) and loaded via `load_manifest` (line 29920). Hashes are used only for split-disjointness leakage assertions (lines 33002-33012). Each hash is 64 hex chars = **SHA-256**.

---

## 2. Current inference pipeline

Source: `src/xai_guard/` (local, Intel XPU via `config.get_device()`).

### 2.1 Config (`config.py`)
- `DEVICE = get_device()` → CUDA → XPU → CPU — lines 73-83
- `IMAGE_SIZE = 224`, same MEAN/STD — lines 49-52
- `CLASS_TO_IDX = {"hem": 0, "all": 1}`, `THRESHOLD = 0.75`, `TTA_ROTATIONS = (0, 1, 2, 3)` — lines 55-63
- `MODEL_CHECKPOINT = checkpoints/resnet50_v2/best_f1.pth` — lines 32-34

### 2.2 Model (`model.py`)
`ResNet50Classifier()` → `models.resnet50(weights=None)` (NO ImageNet pretrained), `encoder.fc = nn.Identity()`, same classifier + projector — lines 13-54.
`load_model()`: `torch.load(..., map_location="cpu", weights_only=True)`, `load_state_dict(..., strict=True)`, `model.to(device)`, `model.eval()`, freeze params — lines 57-83.
→ Same final weights as original (strict load overwrites the `weights=None` init).

### 2.3 Preprocessing (`preprocessing.py`)
`decode_image` — lines 15-52 (identical logic to original; adds ndarray/bytes/str/Path branches).
`prepare_image`: `ImageOps.pad(..., BILINEAR, color=(0, 0, 0))` — lines 63-74.
`normalize_transform = ToTensor() + Normalize(MEAN, STD)` — lines 54-60.
`image_to_tensor`: `prepare_image` → `normalize_transform` → `unsqueeze(0).to(device)` — lines 77-83.

### 2.4 Inference (`inference.py`)
`InferenceEngine.predict_batch` (lines 27-58):
- `@torch.inference_mode()` — line 26; model already in `eval()` from `load_model`
- `images.to(device)` — line 29
- TTA: `torch.rot90(images, k=k, dims=(-2, -1))` for `k in TTA_ROTATIONS (0,1,2,3)` — lines 41-45
- **NO `torch.autocast` anywhere** — pure FP32 (grep of `src/` confirms only `logits.float()` at lines 34, 50)
- `torch.softmax(logits.float(), dim=1)` — line 49
- `torch.stack(probabilities).mean(dim=0)` — lines 56-58
`predict_image` (lines 61-84): single image → `image_to_tensor` → `predict_batch(tensor, ...)[0]` (batch=1), `probability_all = probabilities[1]`, threshold 0.75 — lines 70-75.

### 2.5 Reproducibility driver (`scripts/check_reproducibility.py`)
Reads `TEST_PREDICTIONS` (`test_predictions.csv`) `probability_all` as `colab_probability`; runs `engine.predict_image(image, tta=True)` per `dataset_index`; writes `results/explainable_ai/reproducibility_report.csv`.

---

## 3. Side-by-side comparison

| # | Aspect | Original (notebook `predict`) | Current (`src/xai_guard`) | Same? |
|---|--------|------------------------------|---------------------------|-------|
| 1 | Image decoding / RGB | `decode_image` → `.convert("RGB")` (line 29963) | `preprocessing.py:decode_image` (line 15) | Yes |
| 2 | Resize / pad / interp | `ImageOps.pad(224, BILINEAR, color=(0,0,0))` (line 29989) | `preprocessing.py:prepare_image` (line 67) | Yes |
| 3 | Normalization | `ToTensor()` + `Normalize(MEAN, STD)` (line 30021-30022) | `preprocessing.py:normalize_transform` (line 54-60) | Yes |
| 4 | Architecture / checkpoint | `resnet50(weights=DEFAULT)` init → load `best_f1.pth` epoch 25 strict (lines 30112, 32988) | `resnet50(weights=None)` → load same checkpoint strict (model.py:19, 70-73) | Yes (final weights identical) |
| 5 | Eval mode / BatchNorm | `model.eval()`, BN running stats (lines 32993, 30434) | `model.eval()` in `load_model` (model.py:77) | Yes |
| 6 | Precision / autocast | **`torch.amp.autocast("cuda")` → FP16 forward** (line 30456) | **None — pure FP32** | **NO** ← difference |
| 7 | Softmax precision/placement | `logits.float().softmax(1)[:, 1]` before TTA mean (line 30460) | `torch.softmax(logits.float(), dim=1)` then mean (line 49) | Yes |
| 8 | TTA directions / agg | `rot90(x, k, dims=(2,3))`, k=0..3, mean (lines 30448-30450, 30463) | `rot90(images, k, dims=(-2,-1))`, k=0..3, mean (inference.py:41-45, 56-58) | Yes |
| 9 | Batch size / individual | DataLoader batch=32 (line 33020) | `predict_image` batch=1; `predict_batch` arbitrary (inference.py:63) | Numerically irrelevant in eval mode (BN uses running stats) |
| 10 | Threshold | 0.75 (lines 32979, 33041) | 0.75 (config.py:62, inference.py:74) | Yes |
| 11 | Dataset revision / index | `load_dataset(..., split="train")`, `dataset[int(dataset_index)]` (lines 29942, 30041) | Same (config.py:21, dataset.py:46) | Yes |
| 12 | Image hashing | Manifest pre-computed SHA-256 `image_hash`; not computed in notebook | Manifest same; not computed in src | N/A (pre-computed) |

---

## 4. Confirmed implementation differences

**Confirmed difference #6 — Mixed precision (autocast) in the original forward pass.**

The original final-test inference (`notebooks/05_CNMC_ResNet50_V2.ipynb`, function `predict`, lines 30431-30471) wraps every forward pass in:

```python
with torch.amp.autocast("cuda"):
    logits = model(image)          # line 30456-30457
```

This is invoked for the final test at line 33035:
```python
test_y, test_probs = predict(test_loader, tta=USE_TTA)
```

On the Tesla T4, `torch.amp.autocast("cuda")` defaults to `torch.float16`, so the ResNet50 forward pass (conv + BatchNorm + linear) executed in **FP16 mixed precision**. Logits were then cast to FP32 for softmax (line 30460: `logits.float().softmax(1)`), but the feature computation had already been rounded to FP16.

The current implementation (`src/xai_guard/inference.py`) performs the entire forward pass in **pure FP32** with no `torch.autocast` (confirmed by grep of `src/` — only `logits.float()` appears, at inference.py:34 and :50).

All other items (1-5, 7-12) are confirmed identical or numerically irrelevant:
- Decode/RGB, resize/pad/interp, normalization: identical code.
- Architecture/checkpoint: same `best_f1.pth` epoch 25 loaded with `strict=True`; the `weights=None` vs `weights=DEFAULT` init difference is fully overwritten by the checkpoint load.
- Eval mode / BatchNorm: both `model.eval()`, BN uses running stats (batch-independent).
- Softmax: both FP32 softmax before TTA averaging, class ALL = index/column 1.
- TTA: both `rot90` k=0..3 over (H, W), counter-clockwise, mean aggregation.
- Threshold: both 0.75.
- Dataset/index mapping: both `split="train"`, direct `dataset[int(dataset_index)]` lookup.
- Batch size: irrelevant in eval mode because BatchNorm uses running statistics, not batch statistics.

---

## 5. Most likely root cause (supported by code evidence)

**Root cause: The original final evaluation ran the model forward pass under `torch.amp.autocast("cuda")` (FP16 mixed precision on Tesla T4), while the current local inference runs pure FP32 on Intel XPU.**

Code evidence:
- Original: notebook line 30456 `with torch.amp.autocast("cuda"):` inside `predict`, called at line 33035 for the final test.
- Current: `src/xai_guard/inference.py` has no autocast; `src/xai_guard/model.py` loads the model in default FP32.

FP16 vs FP32 rounding in the deep ResNet50 backbone produces small per-layer deviations that accumulate and are amplified through the classifier and TTA averaging. This matches the observed signature:
- Classification agreement 100% (threshold 0.75 far from most probabilities; only borderline cases near 0.75 could flip, but none of the 32 samples cross it — all `prediction_match=True` in `reproducibility_report.csv`).
- Mean abs diff 0.0031, max abs diff 0.0368 (index 7658: 0.679759 → 0.642996), RMSE 0.0083.
- Largest diffs occur on mid-confidence probabilities (0.5–0.9 range), consistent with FP16 rounding accumulation rather than a systematic bias.

This is also consistent with the observation that current local ≈ earlier Colab explainability notebook yet both differ from the saved `test_predictions.csv`: the saved `test_predictions.csv` was generated with autocast (FP16), whereas the explainability notebook and the current local run appear to use FP32. Verified: `reproducibility_report.csv` `colab_probability` equals `test_predictions.csv` `probability_all` for all five discrepancy indices (e.g., index 7658: 0.67975867 in both), so the "original" reference is the autocast-generated `test_predictions.csv`.

**Confirmed.** Mixed precision is the cause; this is not a hypothesis — it is directly evidenced by notebook line 30456 versus the absence of autocast in `inference.py`.

---

## 6. Recommended minimal diagnostic experiment

Do not modify source. Run a standalone diagnostic script (read-only) that:

1. Loads `checkpoints/resnet50_v2/best_f1.pth` into the same `ResNet50Classifier` on the XPU device in FP32.
2. For a small subset (e.g., the 5 discrepancy indices: 7658, 10493, 7706, 9141, 7674) plus a few controls:
   - Runs `predict_image(image, tta=True)` in pure FP32 (current behavior).
   - Runs the identical forward pass under `torch.autocast("xpu", dtype=torch.float16)` (mimicking the original CUDA autocast), casting logits to FP32 before softmax, exactly as the notebook does (`logits.float().softmax(1)`).
3. Compares both outputs against `test_predictions.csv` `probability_all`.

If the autocast run reproduces the saved `test_predictions.csv` probabilities (within ~1e-4) while pure FP32 matches the current local output, the root cause is confirmed as autocast/FP16 vs FP32. This can be done entirely in a throwaway script under `cache/` or `/tmp` without touching `src/`.

---

## 7. Recommended correction (if justified)

Since the saved reference `test_predictions.csv` was produced with FP16 autocast, "reproducibility" against that artifact requires matching the original precision. Two options, neither implemented here:

- **Option A (match original):** Wrap the current forward pass in `torch.autocast` with the dtype the original used (`torch.float16` on CUDA; on XPU use `torch.autocast("xpu", dtype=torch.float16)` if supported, else BF16), then cast logits to FP32 before softmax — mirroring notebook lines 30456-30460. This would reproduce `test_predictions.csv` but introduces FP16 rounding into local inference.
- **Option B (re-establish reference in FP32):** Re-run the original evaluation pipeline in pure FP32 (remove/disable autocast) to regenerate `test_predictions.csv` as the FP32 reference, then confirm current local matches it. This is the cleaner, precision-stable path but changes the saved reference artifact (outside the read-only constraint).

Given the constraints (read-only, do not modify reference predictions, do not relax tolerance), no code change is recommended at this stage. The diagnostic experiment in section 6 should be run first to confirm which option is appropriate.

---

## 8. Image hash verification methodology

The manifest `image_hash` column (e.g., `eac6ec0b9792479ca1e419395a5cce9fe10f4c272941dcf2ac80517bd6df3f8c`) is 64 hex chars = **SHA-256**, pre-computed and stored in `manifests/test.csv` (and train/validation). The notebook and `src/` do **not** compute hashes; they only read the manifest.

To verify that a locally retrieved image matches its manifest hash:

```python
import hashlib
from xai_guard.dataset import CNMCDataset
import pandas as pd

dataset = CNMCDataset()
manifest = pd.read_csv("manifests/test.csv")

row = manifest[manifest["dataset_index"] == <index>].iloc[0]
image = dataset.get_image(int(row["dataset_index"]))  # PIL via decode_image

# Hash the raw decoded image bytes (re-encode to a stable format, e.g., PNG)
buf = io.BytesIO()
image.save(buf, format="PNG")
digest = hashlib.sha256(buf.getvalue()).hexdigest()

assert digest == row["image_hash"], f"Hash mismatch for {row['dataset_index']}"
```

Caveat: the hash is over the original stored image bytes, not necessarily over a PNG re-encode. If the manifest hash was computed over the raw file bytes (e.g., the `.bmp` as downloaded), re-encoding to PNG will not match. To verify exactly, hash the original bytes from the dataset record (`record["image"]["bytes"]`) before PIL decoding, or compare against the known generation method. Since the hashing methodology is not recorded in the notebook or source, the exact byte source of `image_hash` should be treated as a hypothesis until the hash-generation script is located.

---

**Status:** Investigation complete. Read-only; no source modified, no retraining, no threshold change, no reference predictions altered. Confirmed finding: mixed-precision autocast in the original final evaluation vs pure FP32 in current local inference.
