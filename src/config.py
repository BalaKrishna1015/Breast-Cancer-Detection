"""Configuration constants, paths, and hyperparameters."""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"
PLOTS_DIR = RESULTS_DIR / "plots"
LOGS_DIR = RESULTS_DIR / "logs"
ZIP_PATH = PROJECT_ROOT / "Breast Thermography.zip"
DIAGNOSTICS_PATH = RAW_DATA_DIR / "Diagnostics.xlsx"

for directory in (RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, PLOTS_DIR, LOGS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

# Dataset settings
CLASS_NAMES = ["benign", "malignant"]
NUM_CLASSES = 2
IMAGE_VIEWS = ["anterior", "oblleft", "oblright"]
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.70, 0.15, 0.15
RANDOM_SEED = 42

# Image preprocessing (ImageNet statistics for pretrained ViT)
IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Training data augmentation
AUGMENTATION = {
    "random_horizontal_flip": 0.5,
    "random_rotation_degrees": 15,
    "color_jitter": {"brightness": 0.2, "contrast": 0.2, "saturation": 0.1, "hue": 0.05},
    "random_affine": {"degrees": 10, "translate": (0.05, 0.05), "scale": (0.95, 1.05)},
}

# ViT model settings
MODEL_NAME = "vit_base_patch16_224"
PRETRAINED = True
FREEZE_BACKBONE = False
DROP_RATE = 0.1

# Optimization and scheduling
BATCH_SIZE = 16
NUM_EPOCHS = 15
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01
OPTIMIZER = "adamw"

SCHEDULER = "cosine"
SCHEDULER_PARAMS = {
    "cosine": {"T_max": 15, "eta_min": 1e-6},
    "step": {"step_size": 5, "gamma": 0.5},
    "plateau": {"factor": 0.5, "patience": 3, "min_lr": 1e-6},
}

EARLY_STOPPING_PATIENCE = 15
EARLY_STOPPING_METRIC = "val_f1"
USE_AMP = True
CLASS_WEIGHTS = None

# Logging and DataLoader workers
LOG_INTERVAL = 5
SAVE_BEST_ONLY = True
CHECKPOINT_NAME = "best_vit_model.pth"
NUM_WORKERS = 4
PIN_MEMORY = True
