# XAI-Guard v0.1

### Explainable Artificial Intelligence for Acute Lymphoblastic Leukemia Detection

**B.Tech Research Project | Delhi Technological University (DTU)**

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C)
![XAI](https://img.shields.io/badge/Domain-Explainable%20AI-purple)
![Healthcare](https://img.shields.io/badge/Application-Healthcare-green)
![Status](https://img.shields.io/badge/Status-Active%20Development-orange)
![uv](https://img.shields.io/badge/Package%20Manager-uv-blueviolet)

---

## Contents

| Section | Section | Section |
|---|---|---|
| [Overview](#1-overview) | [Dataset](#5-dataset) | [Experimental Results](#12-experimental-results) |
| [Methodology](#7-research-methodology) | [Explainable AI](#14-explainable-ai-framework) | [Quantitative XAI Results](#15-explanation-evaluation-strategy) |
| [Technology Stack](#16-technology-stack) | [Repository Structure](#17-repository-structure) | [Setup](#18-local-development-setup) |
| [Dashboard](#20-streamlit-research-dashboard) | [Limitations](#24-research-limitations) | [References](#26-references) |

## Project Highlights

| Area | Current v0.1 result |
|---|---|
| Cleaned dataset | 10,103 images from 72 subjects; patient-disjoint splits |
| Classifier | ResNet50 with supervised contrastive learning (ResNet50-SupCon) |
| Validation accuracy | 90.40% |
| Canonical FP32 test accuracy | 85.12% (3,099 images from 30 subjects; threshold 0.75; four-rotation TTA) |
| Explainability | Grad-CAM, LIME, and Kernel SHAP |
| Research evaluation | 256 faithfulness runs, 224 stability runs, and 48 each for localization and cross-method comparison; 16 exploratory images from 14 unique subjects |
| Interactive prototype | Streamlit classification and explanation dashboard |

The XAI comparisons are exploratory rather than population-level evidence. Their protocols and caveats are summarized in [Explanation Evaluation Strategy](#15-explanation-evaluation-strategy).

## 1. Overview

**XAI-Guard** is a research-oriented deep learning and Explainable Artificial Intelligence (XAI) framework for Acute Lymphoblastic Leukemia (ALL) cell classification using microscopic peripheral blood cell images.

The project investigates the intersection of medical image classification, model generalization, and artificial intelligence interpretability.

Rather than focusing exclusively on classification accuracy, XAI-Guard aims to understand how deep learning models arrive at their predictions, identify potential model biases, and investigate the reliability of generated explanations.

The current version establishes a patient-disjoint classification pipeline incorporating:

- Transfer learning using pretrained convolutional neural networks.
- Supervised contrastive learning.
- Class imbalance-aware training.
- Classification threshold optimization.
- Test-time augmentation.
- Patient-disjoint model evaluation.
- Systematic analysis of classification errors.

The explainability phase focuses on integrating Grad-CAM, LIME, and SHAP into a unified framework for visualizing and comparing model explanations.

---

## 2. Background and Motivation

Acute Lymphoblastic Leukemia (ALL) is a hematological malignancy characterized by the uncontrolled proliferation of immature lymphoid cells.

Microscopic examination of blood cell morphology is one of the techniques used in leukemia assessment. However, distinguishing malignant cells from normal cells can be challenging due to morphological similarities, staining variations, and inter-patient heterogeneity.

Deep learning models can learn complex visual representations from microscopic images. Nevertheless, their decision-making processes are often difficult to interpret.

This creates several challenges:

- Limited transparency in model predictions.
- Potential reliance on irrelevant image features.
- Reduced generalization across previously unseen patients.
- Sensitivity to staining and image acquisition variations.
- Difficulty in understanding incorrect predictions.
- Limited confidence in the reliability of generated explanations.

XAI-Guard investigates these challenges through a combination of deep learning, controlled evaluation, and explainable AI.

---

## 3. Problem Statement

Develop an interpretable deep learning framework capable of classifying microscopic blood cell images into malignant and non-malignant categories while investigating the visual features influencing its predictions.

The framework aims to address the following fundamental research question:

> Can a deep learning model achieve reliable leukemia cell classification while providing meaningful and consistent explanations for its predictions?

The long-term objective extends beyond generating explanations toward evaluating whether those explanations are stable, faithful, and reliable.

---

## 4. Project Objectives

### Classification

- Develop a binary image classification pipeline for ALL and HEM cells.
- Investigate multiple CNN architectures and training strategies.
- Address class imbalance and patient-level heterogeneity.
- Improve classification performance through controlled experimentation.
- Evaluate model generalization on patients excluded from training.

### Explainability

- Integrate Gradient-weighted Class Activation Mapping (Grad-CAM).
- Implement Local Interpretable Model-agnostic Explanations (LIME).
- Implement SHapley Additive exPlanations (SHAP).
- Visualize image regions influencing model predictions.
- Investigate explanations for both correct and incorrect predictions.

### Evaluation

- Compare classification models using multiple performance metrics.
- Compare explainability methods using visual and quantitative evaluation.
- Investigate explanation sensitivity to input perturbations.
- Analyze potential reliance on irrelevant image regions.
- Document limitations and failure cases.

### Deployment

- Develop an interactive Streamlit-based research prototype.
- Enable image-based classification and explanation visualization.
- Establish a modular and reproducible Python codebase.

---

## 5. Dataset

### C-NMC 2019 Leukemia Dataset

The project utilizes a Hugging Face distribution of the C-NMC 2019 leukemia dataset containing microscopic blood cell images.

**Dataset source:** [C-NMC Leukemia 2019 — Hugging Face](https://huggingface.co/datasets/dwb2023/cnmc-leukemia-2019)

The classification task consists of two categories:

| Class | Description | Label |
|---|---|---:|
| HEM | Non-malignant hematogone cells | 0 |
| ALL | Malignant lymphoblast cells | 1 |

### Original Dataset Distribution

| Category | Images |
|---|---:|
| ALL | 7,272 |
| HEM | 3,389 |
| Total | 10,661 |
| Subjects | 73 |

The dataset exhibits class imbalance, with malignant cell images substantially outnumbering non-malignant cell images.

Additionally, multiple images originate from the same subject, making conventional random image-level splitting unsuitable for evaluating patient-level generalization.

---

## 6. Dataset Engineering and Preprocessing

A controlled dataset preparation pipeline was established before model experimentation.

### Data Quality Assessment

The dataset was inspected for:

- Invalid and completely black images.
- Exact duplicate images.
- Class distribution.
- Subject distribution.
- Image-level and subject-level overlap.
- Potential data leakage across dataset splits.

### Dataset Cleaning

| Operation | Images |
|---|---:|
| Original dataset | 10,661 |
| Invalid black images removed | 350 |
| Duplicate images removed | 208 |
| Final cleaned dataset | 10,103 |

### Cleaned Dataset Distribution

| Category | Images |
|---|---:|
| ALL | 6,738 |
| HEM | 3,365 |
| Total | 10,103 |
| Subjects | 72 |

### Patient-Disjoint Dataset Splitting

The dataset was divided using subject information rather than random image-level sampling.

| Split | ALL | HEM | Total Images | Subjects |
|---|---:|---:|---:|---:|
| Training | 4,214 | 1,321 | 5,535 | 33 |
| Validation | 509 | 960 | 1,469 | 9 |
| Testing | 2,015 | 1,084 | 3,099 | 30 |
| Total | 6,738 | 3,365 | 10,103 | 72 |

The dataset preparation process checked for overlap across:

- Subject identifiers.
- Dataset indices.
- Exact image hashes.

This evaluation protocol reduces the risk of inflated performance caused by images from the same patient appearing in both training and evaluation datasets.

### Image Preprocessing

The final classification pipeline incorporates:

- RGB image conversion.
- Aspect-ratio-preserving image resizing.
- Padding to a fixed spatial resolution.
- Input resolution of 224 × 224 pixels.
- ImageNet-based normalization.

### Data Augmentation

Training-time augmentation includes:

- Random horizontal flipping.
- Random vertical flipping.
- Random image rotation.
- Brightness adjustment.
- Contrast adjustment.
- Saturation adjustment.

These transformations are intended to improve robustness against visual variations in microscopic images.

---

## 7. Research Methodology

The project follows a systematic experimental workflow:

**Dataset Acquisition → Data Quality Assessment → Dataset Cleaning → Patient-Disjoint Splitting → CNN Experimentation → Model Optimization → Classification Evaluation → Explainability Integration → Explanation Evaluation → Research Prototype**

The methodology separates classifier development from explanation generation so that explainability experiments can be performed using a frozen classification model.

---

## 8. Model Experimentation

Multiple architectures and optimization strategies were investigated during classifier development.

### EfficientNet-B3

Initial experiments explored EfficientNet-B3 as a transfer learning-based classification architecture.

Subsequent experiments investigated:

- Adaptive region-of-interest cropping.
- Patient-balanced sampling.
- Progressive fine-tuning.
- Dynamic learning rate reduction.
- Best-weight restoration.
- Classification threshold optimization.

These experiments helped identify challenges associated with inter-patient variability and model generalization.

### ResNet-18

ResNet-18 was investigated as a computationally efficient baseline architecture.

The model demonstrated improved validation performance compared with the investigated EfficientNet-B3 configurations.

### ResNet-50

ResNet-50 was subsequently investigated to explore whether a deeper residual architecture could learn more discriminative morphological representations.

The initial configuration incorporated:

- Transfer learning.
- Differential learning rates.
- Weighted cross-entropy loss.
- Label smoothing.
- Stronger image augmentation.
- Learning rate scheduling.

### ResNet50-SupCon

The final selected architecture incorporates ResNet-50 with supervised contrastive learning and test-time augmentation.

This configuration achieved the strongest overall validation classification performance among the investigated models.

---

## 9. Final Model Architecture

### ResNet50-SupCon

The selected architecture uses a pretrained ResNet-50 backbone with two separate output branches.

**Feature Extraction Backbone**

- Architecture: ResNet-50.
- Initialization: ImageNet pretrained weights.
- Feature representation: 2,048 dimensions.
- Input resolution: 224 × 224 × 3.

**Classification Head**

- Dropout: 0.3.
- Fully connected layer: 2,048 → 2.
- Output classes: HEM and ALL.

**Contrastive Projection Head**

- Fully connected layer: 2,048 → 512.
- ReLU activation.
- Fully connected layer: 512 → 128.
- L2 feature normalization.

The classification head predicts cell categories, while the projection head supports supervised contrastive representation learning during training.

### Architectural Flow

    Input Microscopic Image
              |
              v
      Image Preprocessing
              |
              v
      ResNet-50 Backbone
              |
              v
      2048-D Feature Vector
          /           \
         /             \
        v               v
    Classification    Projection
         Head            Head
          |               |
          v               v
      HEM / ALL      128-D Embedding
          |               |
          v               v
    Classification    Supervised
         Loss       Contrastive Loss
          \              /
           \            /
            Combined Loss

The projection head is used during training and is not required for ordinary classification inference.

---

## 10. Training and Optimization Strategy

### Transfer Learning

The ResNet-50 backbone is initialized using ImageNet pretrained weights.

Transfer learning allows the model to reuse previously learned visual representations rather than learning all image features from randomly initialized parameters.

### Supervised Contrastive Learning

Supervised contrastive learning is incorporated to encourage images belonging to the same class to develop similar feature representations while separating representations belonging to different classes.

Two independently augmented views of each training image are generated during training.

The contrastive projection head learns normalized feature embeddings using class-label information.

### Combined Training Objective

The final training objective combines weighted classification loss and supervised contrastive loss:

**Total Loss = Weighted Cross-Entropy Loss + 0.1 × Supervised Contrastive Loss**

The objective aims to improve both classification performance and feature representation learning.

### Class Imbalance Handling

Class weights are derived using the square root of inverse class frequencies.

This strategy reduces the influence of class imbalance without applying excessively large weights to the minority class.

### Training Configuration

| Parameter | Configuration |
|---|---|
| Architecture | ResNet50-SupCon |
| Pretrained weights | ImageNet |
| Input size | 224 × 224 |
| Batch size | 32 |
| Augmented views per image | 2 |
| Maximum epochs | 25 |
| Selected epoch | 25 |
| Optimizer | AdamW |
| Backbone learning rate | 0.00003 |
| Head learning rate | 0.0003 |
| Weight decay | 0.001 |
| Dropout | 0.3 |
| Label smoothing | 0.05 |
| Contrastive temperature | 0.1 |
| Contrastive loss weight | 0.1 |
| Learning rate scheduler | ReduceLROnPlateau |
| Random seed | 42 |

Additional training strategies include gradient clipping, mixed-precision training, and frozen Batch Normalization running statistics.

---

## 11. Inference Optimization

### Classification Threshold Optimization

Instead of relying exclusively on the conventional classification threshold of 0.5, the project evaluates alternative decision thresholds using validation predictions.

The threshold is selected by maximizing validation Macro F1-score.

The selected threshold is subsequently frozen before test evaluation.

**Final classification threshold: 0.75**

No threshold optimization is performed using the final test predictions.

### Test-Time Augmentation

The final inference pipeline incorporates four image orientations:

- Original orientation.
- 90-degree rotation.
- 180-degree rotation.
- 270-degree rotation.

The predicted class probabilities from all four orientations are averaged to obtain the final classification score.

This approach is intended to reduce sensitivity to cell orientation.

---

## 12. Experimental Results

### Validation Performance Across Investigated Models

| Model | Accuracy | Macro F1 | ROC-AUC |
|---|---:|---:|---:|
| EfficientNet-B3 — controlled configuration | 84.41% | 83.18% | 92.04% |
| EfficientNet-B3 — literature-inspired configuration | 84.68% | 83.35% | 92.10% |
| ResNet-18 — optimized threshold | 88.36% | 87.31% | 94.26% |
| ResNet50-SupCon + TTA | **90.40%** | **89.72%** | **95.43%** |

These results summarize selected experimental configurations. They are not intended as an exhaustive or strictly controlled architectural ablation, because training and inference strategies differ across experiments.

### Final Model Performance

**Selected architecture: ResNet50-SupCon**

| Metric | Validation | Test |
|---|---:|---:|
| Accuracy | 90.40% | 85.09% |
| Macro F1-score | 89.72% | 83.50% |
| Weighted F1-score | 90.53% | 85.04% |
| ROC-AUC | 95.43% | 88.83% |
| Balanced accuracy | 91.09% | 83.27% |
| Sensitivity | 93.32% | 89.33% |
| Specificity | 88.85% | 77.21% |

### Additional Test Metrics

| Metric | Result |
|---|---:|
| Precision — ALL | 87.93% |
| F1-score — ALL | 88.63% |
| Average precision | 89.61% |
| Mean patient-wise image accuracy | 77.91% |
| Test images | 3,099 |
| Test subjects | 30 |

The mean patient-wise image accuracy represents the average classification accuracy across individual subjects. It is not a patient-level diagnostic accuracy measurement.

### Test Classification Report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| HEM | 79.56% | 77.21% | 78.37% | 1,084 |
| ALL | 87.93% | 89.33% | 88.63% | 2,015 |
| Macro Average | 83.75% | 83.27% | 83.50% | 3,099 |
| Weighted Average | 85.01% | 85.09% | 85.04% | 3,099 |

### Test Confusion Matrix

| Actual / Predicted | HEM | ALL |
|---|---:|---:|
| HEM | 837 | 247 |
| ALL | 215 | 1,800 |

- True positives: 1,800.
- True negatives: 837.
- False positives: 247.
- False negatives: 215.
- Correct classifications: 2,637.
- Incorrect classifications: 462.

### Comparison Against ResNet-18 Baseline

| Metric | ResNet-18 | ResNet50-SupCon |
|---|---:|---:|
| Test accuracy | 81.96% | 85.09% |
| Test Macro F1 | 80.34% | 83.50% |
| Test sensitivity | 85.11% | 89.33% |
| Test specificity | 76.11% | 77.21% |
| Test ROC-AUC | 88.80% | 88.83% |

The selected ResNet50-SupCon configuration improves test classification accuracy by approximately 3.13 percentage points and sensitivity by approximately 4.22 percentage points over the ResNet-18 baseline.

The ROC-AUC remains comparable, suggesting that the observed improvements primarily concern classification performance at the selected operating thresholds rather than a substantial improvement in overall ranking performance.

---

## 13. Interpretation of Results

The classification results demonstrate the feasibility of learning discriminative visual representations from microscopic blood cell images under a patient-disjoint evaluation protocol.

Several factors make this classification problem challenging:

- Class imbalance.
- Morphological similarities between malignant and non-malignant cells.
- Inter-patient variability.
- Staining and image acquisition variations.
- Limited numbers of independent subjects.
- Differences in class distribution between dataset splits.

The final model achieves over 90% validation accuracy and approximately 85% test accuracy.

However, the difference between validation and test performance indicates that generalization remains an important research challenge.

The lower specificity relative to sensitivity also highlights the need to investigate false-positive classifications.

These limitations motivate the subsequent explainability phase, where model predictions and potential failure mechanisms will be examined using visual attribution methods.

### Evaluation Transparency

The test cohort is patient-disjoint from the training and validation cohorts.

However, it was previously evaluated during ResNet-18 baseline experimentation. Therefore, it should not be described as a completely untouched external evaluation dataset for the final architecture.

The reported results represent internal research evaluation rather than clinical validation.

---

## 14. Explainable AI Framework

The explainability modules investigate which regions influence predictions from the frozen ResNet50-SupCon classifier. The repository implements Grad-CAM, LIME, and Kernel SHAP, with shared image preprocessing and visualization utilities.

### Grad-CAM

Gradient-weighted Class Activation Mapping uses gradients flowing into convolutional feature maps to generate class-specific spatial attribution heatmaps.

The implementation extracts gradients and feature maps from the final ResNet-50 convolutional block and produces class-specific maps for the selected target. The inference path uses four-rotation TTA; the dashboard exposes on-demand explanations for uploaded images.

Grad-CAM provides a computationally efficient approach for investigating spatial model attention.

### LIME

Local Interpretable Model-agnostic Explanations approximates a model's local prediction behavior using an interpretable surrogate model.

The implementation uses SLIC superpixels and perturbed samples to fit a local surrogate, reporting segment weights and surrogate fidelity. In comparative experiments, the shared masking baseline is black RGB.

LIME provides a model-agnostic perspective on individual predictions.

### SHAP

SHapley Additive exPlanations is based on cooperative game theory and estimates feature contributions to model predictions.

The implementation uses Kernel SHAP over SLIC superpixels with a black RGB masking baseline. It retains signed contributions, renders positive and negative evidence, and checks the additive reconstruction residual.

### Explainability Comparison

| Property | Grad-CAM | LIME | SHAP |
|---|---|---|---|
| Approach | Gradient-based | Local surrogate | Shapley attribution |
| Model dependency | Model-specific | Model-agnostic | Explainer-dependent |
| Typical output | Spatial heatmap | Superpixel importance | Feature attribution |
| Computational cost | Relatively low | Moderate to high | Explainer-dependent |
| Implementation status | Implemented | Implemented | Implemented |

---

## 15. Explanation Evaluation Strategy

Visually plausible heatmaps alone do not establish explanation reliability. The current exploratory evaluation compares explanations under fixed perturbation protocols and reports the following metrics.

### Qualitative Evaluation

- Visual localization of influential image regions.
- Comparison of explanations across methods.
- Analysis of nucleus and cytoplasm attribution patterns.
- Identification of background and padding-related attribution.
- Examination of incorrect model predictions.

### Quantitative Evaluation

- Deletion and insertion AUC, using the original predicted class and black masking of shared SLIC superpixels.
- Stability measured with SSIM, Spearman rank correlation, and top-k IoU under brightness, contrast, Gaussian noise, rotation, and random-seed changes.
- Foreground attribution ratio and foreground enrichment, using approximate non-black foreground masks rather than expert annotations.
- Runtime, no-op attribution ratio, negative attribution support, and cross-method agreement.

### Comparative Results

The saved comparison contains 48 method-image evaluations (16 images × 3 methods). Runtime values are preliminary measurements from the saved run and are hardware-dependent. A lower deletion AUC and higher insertion AUC indicate stronger ranking under this particular masking protocol; neither is a universal measure of explanation quality.

| Method | Runtime (s) | Deletion AUC ↓ | Insertion AUC ↑ | Overall stability SSIM ↑ | Rotation-excluded SSIM ↑ | Noise SSIM ↑ | Foreground / background attribution | Enrichment | No-op attribution | Negative attribution | Agreement (mean Spearman with other methods) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Grad-CAM | **0.086** | 0.609 | 0.610 | **0.991** | **0.988** | **0.962** | 72.5% / 27.5% | **4.52×** | 6.6% | No | 0.076 |
| LIME | 37.374 | 0.556 | **0.732** | 0.940 | 0.918 | 0.622 | 68.2% / 31.8% | 4.39× | 25.4% | Yes | **0.462** |
| SHAP | 39.136 | **0.548** | 0.721 | 0.948 | 0.930 | 0.685 | 69.5% / 30.5% | 4.51× | 25.7% | Yes | 0.429 |

Stability columns are mean SSIM; rotation-excluded SSIM omits rotation comparisons. Agreement is the average Spearman correlation against the other two methods, averaged over the three saved method-pair summaries. Foreground ratios use the experiment's approximate foreground proxy. These aggregate values must not be interpreted as clinical localization performance.

### Research Findings and Scope

- Grad-CAM had the lowest measured runtime and strongest stability in these runs; its deletion/insertion results were weaker than the perturbation explainers under this protocol.
- LIME had the highest insertion AUC, while SHAP had the lowest deletion AUC. No method led every dimension.
- LIME and SHAP stability dropped under Gaussian noise and alternate seeds. On the same 16-image evaluation, classifier predictions also changed for half of the noisy inputs (mean probability difference 0.327).
- Grad-CAM and either perturbation explainer had low mean cross-method rank agreement (Spearman 0.110 for Grad-CAM/LIME; 0.043 for Grad-CAM/SHAP). LIME and SHAP agreed more in this comparison (0.815).
- Saved SHAP records include non-zero values for some no-op superpixels despite small additive reconstruction residuals. Additivity alone does not establish that each attribution is reliable.

These are observations from 16 exploratory images belonging to 14 unique subjects, not 576 independent samples. The 576 total comprises 256 faithfulness runs, 224 stability runs, 48 localization evaluations, and 48 cross-method evaluations. The evaluations are not independent research subjects and do not establish statistical significance.

### Classification Error Analysis

Representative samples will be selected from four prediction categories:

| Category | Description |
|---|---|
| True Positive | Malignant cell correctly classified |
| True Negative | Non-malignant cell correctly classified |
| False Positive | Non-malignant cell incorrectly classified |
| False Negative | Malignant cell incorrectly classified |

This approach avoids restricting explanation analysis to correctly classified examples.

Visual attribution patterns will be treated as hypotheses about model behavior rather than definitive medical evidence.

---

## 16. Technology Stack

| Category | Technologies |
|---|---|
| Programming language | Python 3.12 |
| Deep learning | PyTorch, TorchVision |
| Dataset management | Hugging Face Datasets |
| Numerical computing | NumPy |
| Data analysis | Pandas |
| Machine learning evaluation | Scikit-learn |
| Image processing | Pillow, OpenCV, Scikit-image |
| Visualization | Matplotlib, Seaborn, Plotly |
| Explainable AI | Grad-CAM, LIME, SHAP |
| Interactive prototype | Streamlit |
| Experimentation | JupyterLab |
| Package management | uv |
| Version control | Git, GitHub |
| Hardware acceleration | CUDA, Intel XPU |
| Development environment | VS Code, Google Colab |

---

## 17. Repository Structure

```text
XAI-Guard/
├── dashboard/                 # Streamlit app, inference backend, and exports
├── notebooks/                 # Seven notebooks currently present in this checkout
├── scripts/                   # Evaluation, device, notebook, and utility scripts
├── src/xai_guard/              # Configuration, model, preprocessing, inference
│   └── explainability/         # Grad-CAM, LIME, SHAP, and visualization modules
├── .streamlit/config.toml      # Streamlit configuration
├── pyproject.toml              # Dependencies and Windows XPU source configuration
├── uv.lock                     # Locked dependency versions
└── README.md
```

The `data/`, `manifests/`, `checkpoints/`, and `results/` directories are local artifacts excluded from Git by `.gitignore`. The saved research reports and model checkpoint therefore need to be obtained or generated separately. No research visualization image is currently tracked, so this README does not embed local image links.

---

## 18. Local Development Setup

### Prerequisites

- Python 3.12.
- Git.
- uv package manager.
- Windows x64 for the current dependency configuration.
- Compatible Intel graphics drivers for XPU acceleration.
- Sufficient local storage for dependencies, dataset caching, and model checkpoints.

### Install uv

For Windows PowerShell:

    irm https://astral.sh/uv/install.ps1 | iex

Verify installation:

    uv --version

### Clone the Repository

    git clone https://github.com/YOUR_USERNAME/XAI-Guard.git
    cd XAI-Guard

Replace YOUR_USERNAME with the repository owner's GitHub username.

### Install Python

    uv python install 3.12

### Synchronize Dependencies

    uv sync

The uv package manager creates and manages the project's virtual environment and installs dependencies according to the project configuration and lockfile.

### Verify Python

    uv run python --version

### Verify PyTorch and Intel XPU

    uv run python -c "import torch; print(torch.__version__); print(torch.xpu.is_available())"

The current local development environment uses Intel XPU-enabled PyTorch.

### Verify GPU Device

    uv run python -c "import torch; print(torch.xpu.get_device_name(0) if torch.xpu.is_available() else 'GPU unavailable')"

### Register the Jupyter Kernel

    uv run python -m ipykernel install --user --name xai-guard --display-name "Python (XAI-Guard)"

### Launch JupyterLab

    uv run jupyter lab

Alternatively, open the repository in VS Code and select the XAI-Guard Python environment as the notebook kernel.

### Configure Notebook Output Stripping

    uv run nbstripout --install

This prevents generated notebook outputs from unnecessarily increasing repository size. Notebook source cells must still be reviewed for sensitive information before committing.

### Dependency Management

Add a dependency:

    uv add package-name

Add a development dependency:

    uv add --dev package-name

Remove a dependency:

    uv remove package-name

Synchronize the environment:

    uv sync

The pyproject.toml and uv.lock files should be committed to maintain reproducibility.

### Platform Compatibility

The current dependency configuration deliberately targets Windows x64 and Python 3.12 with Intel XPU-enabled PyTorch.

Linux, macOS, CPU-only, and NVIDIA CUDA installations may require alternative PyTorch dependency configurations.

Cross-platform dependency support is planned.

---

## 19. Model Checkpoint Configuration

The trained model checkpoint is not included in the Git repository.

The selected checkpoint should be placed at:

    checkpoints/resnet50_v2/best_f1.pth

The corresponding model configuration should be placed at:

    results/resnet50_v2/report.json

The final test evaluation artifacts should be placed under:

    results/resnet50_v2/final_test/

### Selected Model Configuration

| Parameter | Value |
|---|---|
| Architecture | ResNet50-SupCon |
| Checkpoint | best_f1.pth |
| Selected epoch | 25 |
| Image resolution | 224 × 224 |
| Classification threshold | 0.75 |
| Inference method | Four-orientation TTA |
| HEM class index | 0 |
| ALL class index | 1 |

Model weights must be obtained separately from the project maintainer, subject to applicable dataset and research usage restrictions.

---

## 20. Streamlit Research Dashboard

The repository includes a Streamlit application that uses the existing inference and explainability modules. Research Analytics reads the canonical files in `results/`; it does not rerun saved experiments. Live Grad-CAM, LIME, and Kernel SHAP are generated only after the user requests them. The dashboard does not train or modify the classifier.

### Launch

From the repository root, with the existing Windows x64 `uv` environment and its configured PyTorch XPU index:

```powershell
uv sync
uv run streamlit run dashboard/app.py
```

Streamlit and SHAP are already declared in the root `pyproject.toml` and locked in `uv.lock`. The dashboard shares that dependency configuration and environment; it has no separate requirements file or Python project.

### Dashboard sections

- **Overview:** project configuration and saved model/research metrics.
- **Classification:** uploads an isolated image, applies canonical padding and normalization, and runs frozen FP32 four-rotation TTA inference.
- **Explainability Studio:** on-demand Grad-CAM, LIME, and Kernel SHAP for the selected image. LIME and SHAP use a shared 50-request SLIC map, black RGB masking baseline, seed 42, and 1,000 samples.
- **Research Analytics:** loads saved classifier evaluation, comparative, faithfulness, stability, localization, and agreement results directly from `results/`.
- **Report Export:** downloads saved comparative reports and the current session's prediction, raw attribution arrays, overlays, and shared segmentation.

### Requirements and limitations

The configured checkpoint must exist at `checkpoints/resnet50_v2/best_f1.pth`. Live inference uses the configured device selection (CUDA, then Intel XPU, then CPU); explanation runtimes depend on hardware. Research analytics can be reviewed without loading the model, provided the existing `results/` artifacts are present. Dataset downloads are not required for uploaded-image inference. The optional selected-dataset-sample picker is not included because the dashboard does not assume that private dataset images are locally available.

The dashboard is a research prototype, not a clinically validated diagnostic tool. Probabilities are not presented as calibrated clinical confidence. Foreground analysis uses a non-black-pixel proxy rather than expert annotations. Uploaded image bytes are held in the Streamlit session and are not saved to disk by the app.

### Integrated structure

```text
.streamlit/config.toml
dashboard/app.py
dashboard/backend.py
dashboard/exports.py
src/xai_guard/{config,model,preprocessing,inference}.py
src/xai_guard/explainability/{gradcam,lime,shap,visualization}.py
results/                         # canonical saved research artifacts
```

---

## 21. Research Notebook Index

The repository currently contains the following seven notebooks. The task brief refers to eleven; four notebooks were not present in the inspected `notebooks/` directory, so they are not described here.

| Notebook | Purpose and methodology | Principal output / finding |
|---|---|---|
| [`05_CNMC_ResNet50_V2.ipynb`](notebooks/05_CNMC_ResNet50_V2.ipynb) | Train and evaluate the ResNet50-SupCon classifier with patient-level splits and TTA | Final model evaluation; canonical FP32 metrics are saved under `results/resnet50_v2/` when available |
| [`06_CNMC_GradCAM.ipynb`](notebooks/06_CNMC_GradCAM.ipynb) | Generate gradient-based class activation maps | Grad-CAM maps and run report |
| [`07_CNMC_LIME.ipynb`](notebooks/07_CNMC_LIME.ipynb) | Generate local surrogate explanations over SLIC superpixels | LIME segment weights, overlays, and fidelity report |
| [`08_08_CNMC_SHAP.ipynb`](notebooks/08_08_CNMC_SHAP.ipynb) | Estimate signed Kernel SHAP superpixel attributions | SHAP attribution and additivity artifacts |
| [`09_XAI_Faithfulness.ipynb`](notebooks/09_XAI_Faithfulness.ipynb) | Compare ranked deletion/insertion curves against controls | 256 exploratory faithfulness runs |
| [`10_XAI_Stability.ipynb`](notebooks/10_XAI_Stability.ipynb) | Compare attribution maps under image perturbations and alternate seeds | 224 exploratory stability runs |
| [`11_XAI_Comparative_Analysis.ipynb`](notebooks/11_XAI_Comparative_Analysis.ipynb) | Aggregate faithfulness, stability, localization, runtime, and method agreement | Final cross-method comparison; saved tables/reports under `results/explainable_ai/comparative_analysis/` when available |

Notebook outputs and research artifacts are not tracked by Git in the current configuration. The paths above link to notebook source only; result paths describe their expected local locations.

---

## 22. Minor Project Scope — XAI-Guard v0.1

The current B.Tech minor project focuses on establishing a complete foundation for explainable medical image classification.

Its primary deliverables include:

- A cleaned and structured medical imaging dataset.
- A patient-disjoint classification pipeline.
- Comparative CNN experimentation.
- A trained and evaluated ResNet50-SupCon classifier.
- Integration of established explainable AI methods.
- Comparative analysis of generated explanations.
- An interactive research demonstration.

The minor project emphasizes implementation, experimental evaluation, interpretability, and reproducibility.

It does not claim the development of a novel explainability algorithm.

---

## 23. Major Project Vision — XAI-Guard v1.0

The long-term research direction focuses on moving from explanation generation toward explanation reliability assessment.

A model can produce a correct classification while generating an unstable or potentially misleading explanation.

This motivates the following research question:

> How can the reliability of explanations generated by medical image classification models be systematically measured and improved?

### Proposed Research Directions

- Explanation stability under clinically relevant image perturbations.
- Attribution faithfulness assessment.
- Detection of unreliable explanations.
- Investigation of disagreement between explainability methods.
- Uncertainty-aware explanation evaluation.
- Stability-aware attribution generation.
- Explanation reliability scoring.
- Investigation of reliability-aware improvements to existing XAI methods.

The objective is to investigate a framework capable of assessing whether generated explanations are sufficiently reliable for their intended research use.

These directions are research hypotheses and require systematic literature review, controlled experimentation, and statistical validation before any originality or publication claims can be established.

---

## 24. Research Limitations

The current framework has several limitations:

- The dataset contains a limited number of independent subjects.
- Class distributions differ across training, validation, and test splits.
- Patient-disjoint evaluation does not establish generalization across hospitals or imaging equipment.
- The test cohort was previously evaluated during baseline experimentation.
- Validation-based threshold and checkpoint selection may produce optimistic validation estimates.
- The classification model exhibits a measurable validation-to-test performance gap.
- Predicted probability scores have not been established as clinically calibrated probabilities.
- Explainability methods do not automatically establish causal reasoning.
- Visual explanations have not been clinically validated.
- External multi-center evaluation has not been conducted.
- The current dependency configuration is platform-specific.

These limitations provide important directions for subsequent research.

---

## 25. Reproducibility and Research Integrity

XAI-Guard emphasizes transparent experimental reporting and responsible research practices.

The project incorporates:

- Fixed random seeds.
- Explicit dataset split manifests.
- Patient-disjoint evaluation.
- Exact duplicate detection.
- Documented model configurations.
- Saved model checkpoints.
- Validation-based model selection.
- Frozen test evaluation thresholds.
- Multiple classification performance metrics.
- Explicit reporting of limitations.
- Dependency version management using uv.

The local inference pipeline is undergoing numerical consistency verification against the original Google Colab evaluation environment.

Exact numerical reproducibility across different hardware platforms is not guaranteed.

---

## 26. References

### Dataset

1. [C-NMC Leukemia 2019 Dataset — Hugging Face Distribution](https://huggingface.co/datasets/dwb2023/cnmc-leukemia-2019)

### Deep Learning

2. He, K., Zhang, X., Ren, S., and Sun, J. (2016). **Deep Residual Learning for Image Recognition.** IEEE Conference on Computer Vision and Pattern Recognition.  
https://arxiv.org/abs/1512.03385

3. Tan, M., and Le, Q. V. (2019). **EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.** International Conference on Machine Learning.  
https://arxiv.org/abs/1905.11946

4. Khosla, P., et al. (2020). **Supervised Contrastive Learning.** Advances in Neural Information Processing Systems.  
https://arxiv.org/abs/2004.11362

### Explainable Artificial Intelligence

5. Selvaraju, R. R., et al. (2017). **Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.** IEEE International Conference on Computer Vision.  
https://arxiv.org/abs/1610.02391

6. Ribeiro, M. T., Singh, S., and Guestrin, C. (2016). **Why Should I Trust You? Explaining the Predictions of Any Classifier.** ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.  
https://arxiv.org/abs/1602.04938

7. Lundberg, S. M., and Lee, S. I. (2017). **A Unified Approach to Interpreting Model Predictions.** Advances in Neural Information Processing Systems.  
https://arxiv.org/abs/1705.07874

### Explanation Reliability

8. Adebayo, J., et al. (2018). **Sanity Checks for Saliency Maps.** Advances in Neural Information Processing Systems.  
https://arxiv.org/abs/1810.03292

9. Alvarez-Melis, D., and Jaakkola, T. S. (2018). **On the Robustness of Interpretability Methods.**  
https://arxiv.org/abs/1806.08049

### Technical Documentation

- [PyTorch Documentation](https://docs.pytorch.org/)
- [PyTorch Intel GPU Support](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html)
- [Hugging Face Datasets](https://huggingface.co/docs/datasets/)
- [SHAP Documentation](https://shap.readthedocs.io/)
- [LIME Repository](https://github.com/marcotcr/lime)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [uv Documentation](https://docs.astral.sh/uv/)

---

## 27. Author

**Project group:** Anubhav Mishra and Aayush Kumar

B.Tech — Software Engineering  
Delhi Technological University (DTU)  
2023–2027

Research Areas:

- Deep Learning
- Explainable Artificial Intelligence
- Medical Image Analysis
- Trustworthy Artificial Intelligence
- Software Engineering

---

## 28. Acknowledgements

This project is being developed as part of the B.Tech academic research curriculum at Delhi Technological University.

Acknowledgement is extended to the researchers and open-source communities behind the C-NMC dataset, PyTorch, ResNet, EfficientNet, supervised contrastive learning, Grad-CAM, LIME, and SHAP.

---

## 29. License and Dataset Usage

A project license has not yet been finalized.

The underlying medical imaging dataset remains subject to its original ownership, licensing, and usage conditions.

Raw dataset images, patient-level information, and trained model checkpoints are not distributed through this repository.

Users are responsible for obtaining the dataset through appropriate channels and complying with applicable usage restrictions.

---

## 30. Medical Disclaimer

XAI-Guard is developed exclusively for academic research and educational purposes.

The framework is not a clinically validated medical device and must not be used as a substitute for professional medical diagnosis, treatment, or clinical decision-making.

Classification predictions and generated explanations are experimental outputs and require further scientific and clinical validation.

---

**XAI-Guard — Beyond Classification, Towards Explainable and Trustworthy AI.**
