from pathlib import Path
import torch

# Project information
PROJECT_NAME = "XAI-Guard"
VERSION = "0.1.0"
SEED = 42

# Project directories
ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"
MANIFEST_DIR = ROOT / "manifests"
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"

# Hugging Face dataset
DATASET_NAME = "dwb2023/cnmc-leukemia-2019"
DATASET_SPLIT = "train"
HF_CACHE_DIR = CACHE_DIR / "huggingface"

# Dataset manifests
TRAIN_MANIFEST = MANIFEST_DIR / "train.csv"
VAL_MANIFEST = MANIFEST_DIR / "validation.csv"
TEST_MANIFEST = MANIFEST_DIR / "test.csv"

# Final model configuration
MODEL_NAME = "ResNet50-SupCon"

MODEL_CHECKPOINT = (
    CHECKPOINT_DIR / "resnet50_v2" / "best_f1.pth"
)

MODEL_REPORT = (
    RESULTS_DIR / "resnet50_v2" / "report.json"
)

FINAL_TEST_DIR = (
    RESULTS_DIR / "resnet50_v2" / "final_test"
)

TEST_PREDICTIONS = (
    FINAL_TEST_DIR / "test_predictions.csv"
)

# Image preprocessing
IMAGE_SIZE = 224

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Classification configuration
CLASS_TO_IDX = {
    "hem": 0,
    "all": 1
}

CLASS_NAMES = ["HEM", "ALL"]

THRESHOLD = 0.75
TTA_ROTATIONS = (0, 1, 2, 3)

# Explainability directories
XAI_DIR = RESULTS_DIR / "explainable_ai"

GRADCAM_DIR = XAI_DIR / "gradcam"
LIME_DIR = XAI_DIR / "lime"
SHAP_DIR = XAI_DIR / "shap"

# Hardware selection
def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")

    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")

    return torch.device("cpu")


DEVICE = get_device()


def synchronize_device():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    elif DEVICE.type == "xpu":
        torch.xpu.synchronize()