"""Shared utilities: metrics, logging, checkpoints, early stopping, and plotting."""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB, plt, sns = False, None, None

try:
    from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import LOGS_DIR, PLOTS_DIR, MODELS_DIR, RESULTS_DIR, CLASS_NAMES, CHECKPOINT_NAME, IMAGENET_MEAN, IMAGENET_STD


def compute_metrics_numpy(y_true, y_pred, y_prob=None):
    """Compute accuracy, weighted precision/recall/F1, sensitivity, specificity, and optional AUC."""
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    total = len(y_true)
    accuracy = float((y_true == y_pred).mean()) if total > 0 else 0.0

    tp = float(((y_true == 1) & (y_pred == 1)).sum())
    fp = float(((y_true == 0) & (y_pred == 1)).sum())
    fn = float(((y_true == 1) & (y_pred == 0)).sum())
    tn = float(((y_true == 0) & (y_pred == 0)).sum())

    prec_1 = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec_1 = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_1 = 2 * prec_1 * rec_1 / (prec_1 + rec_1) if (prec_1 + rec_1) > 0 else 0.0

    prec_0 = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    rec_0 = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1_0 = 2 * prec_0 * rec_0 / (prec_0 + rec_0) if (prec_0 + rec_0) > 0 else 0.0

    n_pos, n_neg = float((y_true == 1).sum()), float((y_true == 0).sum())
    metrics = {
        "accuracy": accuracy,
        "precision": (prec_1 * n_pos + prec_0 * n_neg) / total if total > 0 else 0.0,
        "recall": (rec_1 * n_pos + rec_0 * n_neg) / total if total > 0 else 0.0,
        "f1": (f1_1 * n_pos + f1_0 * n_neg) / total if total > 0 else 0.0,
        "sensitivity": rec_1,
        "specificity": rec_0,
    }

    if y_prob is not None:
        y_prob = np.asarray(y_prob)
        pos, neg = y_prob[y_true == 1], y_prob[y_true == 0]
        if len(pos) > 0 and len(neg) > 0:
            u = np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])
            metrics["auc"] = float(u / (len(pos) * len(neg)))
        else:
            metrics["auc"] = 0.5
    return metrics


def setup_logger(name="breast_cancer_vit"):
    """Initialize logger writing to stdout and results/logs/."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers = []
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    log_file = LOGS_DIR / f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)
    return logger


def save_checkpoint(model, optimizer, epoch, metrics, filename=None):
    """Persist model and optimizer state to results/models/."""
    checkpoint_path = MODELS_DIR / (filename or CHECKPOINT_NAME)
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
        "timestamp": datetime.now().isoformat(),
    }, checkpoint_path)
    return checkpoint_path


def load_checkpoint(model, optimizer=None, filename=None):
    """Load model (and optional optimizer) weights from results/models/."""
    checkpoint_path = MODELS_DIR / (filename or CHECKPOINT_NAME)
    if not checkpoint_path.exists():
        print(f"[WARNING] Checkpoint not found: {checkpoint_path}")
        return None
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    print(f"[INFO] Loaded checkpoint from epoch {checkpoint['epoch']}")
    return checkpoint


def calc_confusion_matrix(y_true, y_pred):
    """Compute 2x2 confusion matrix [[TN, FP], [FN, TP]]."""
    if HAS_SKLEARN:
        return confusion_matrix(y_true, y_pred)
    yt, yp = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    return np.array([
        [int(((yt == 0) & (yp == 0)).sum()), int(((yt == 0) & (yp == 1)).sum())],
        [int(((yt == 1) & (yp == 0)).sum()), int(((yt == 1) & (yp == 1)).sum())],
    ])


def plot_training_history(history, save_path=None):
    """Plot 2x2 grid of loss, accuracy, F1, and learning-rate curves."""
    if not HAS_MATPLOTLIB:
        return
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    panels = [("loss", "Loss"), ("acc", "Accuracy"), ("f1", "F1 Score")]
    for ax, (key, title) in zip(axes.flat[:3], panels):
        ax.plot(history[f"train_{key}"], label=f"Train {title}", color="#2196F3", linewidth=2)
        ax.plot(history[f"val_{key}"], label=f"Val {title}", color="#FF5722", linewidth=2)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(True, alpha=0.3)

    if "lr" in history:
        axes[1, 1].plot(history["lr"], color="#4CAF50", linewidth=2)
        axes[1, 1].set_title("Learning Rate Schedule")
        axes[1, 1].set_xlabel("Epoch")
        axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path or (PLOTS_DIR / "training_history.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix(y_true, y_pred, save_path=None):
    """Plot and return the 2x2 confusion matrix."""
    cm = calc_confusion_matrix(y_true, y_pred)
    if not HAS_MATPLOTLIB:
        return cm
    fig, ax = plt.subplots(figsize=(7, 5))
    labels = [c.capitalize() for c in CLASS_NAMES]
    if sns is not None:
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    else:
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path or (PLOTS_DIR / "confusion_matrix.png"), dpi=150, bbox_inches="tight")
    plt.close()
    return cm


def plot_roc_curve(y_true, y_scores, save_path=None):
    """Plot ROC curve and return AUC-ROC."""
    if not HAS_MATPLOTLIB or not HAS_SKLEARN:
        return 0.5
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, color="#2196F3", linewidth=2, label=f"ROC (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path or (PLOTS_DIR / "roc_curve.png"), dpi=150, bbox_inches="tight")
    plt.close()
    return roc_auc


def plot_precision_recall_curve(y_true, y_scores, save_path=None):
    """Plot Precision-Recall curve and return PR-AUC."""
    if not HAS_MATPLOTLIB or not HAS_SKLEARN:
        return 0.5
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    pr_auc = auc(recall, precision)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recall, precision, color="#4CAF50", linewidth=2, label=f"PR Curve (AUC = {pr_auc:.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path or (PLOTS_DIR / "precision_recall_curve.png"), dpi=150, bbox_inches="tight")
    plt.close()
    return pr_auc


def plot_sample_images(dataloader, num_samples=8, save_path=None):
    """Save a grid of denormalized sample training images."""
    if not HAS_MATPLOTLIB:
        return
    images, labels = next(iter(dataloader))
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    n = min(num_samples, len(images))
    fig, axes = plt.subplots(2, n // 2, figsize=(3 * (n // 2), 7))
    for i, ax in enumerate(axes.flat):
        if i >= n:
            ax.axis("off")
            continue
        img = np.clip((images[i] * std + mean).permute(1, 2, 0).numpy(), 0, 1)
        ax.imshow(img)
        ax.set_title(CLASS_NAMES[labels[i].item()].capitalize(), fontweight="bold")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path or (PLOTS_DIR / "sample_images.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_class_distribution(train_counts, val_counts, test_counts, save_path=None):
    """Plot class counts across train, validation, and test splits."""
    if not HAS_MATPLOTLIB:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    x, width = np.arange(len(CLASS_NAMES)), 0.25
    for i, (counts, label, color) in enumerate(zip(
        (train_counts, val_counts, test_counts), ("Train", "Validation", "Test"), ("#2196F3", "#FF9800", "#4CAF50")
    )):
        ax.bar(x + (i - 1) * width, [counts.get(c, 0) for c in range(len(CLASS_NAMES))], width, label=label, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels([c.capitalize() for c in CLASS_NAMES])
    ax.set_ylabel("Number of Images")
    ax.set_title("Class Distribution Across Splits")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(save_path or (PLOTS_DIR / "class_distribution.png"), dpi=150, bbox_inches="tight")
    plt.close()


class EarlyStopping:
    """Stop training when a monitored validation metric stops improving."""

    def __init__(self, patience=7, min_delta=0.001, mode="max"):
        self.patience, self.min_delta, self.mode = patience, min_delta, mode
        self.counter, self.best_score, self.should_stop = 0, None, False

    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
            return False
        improved = score > self.best_score + self.min_delta if self.mode == "max" else score < self.best_score - self.min_delta
        if improved:
            self.best_score, self.counter = score, 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                return True
        return False


def save_training_results(history, test_metrics, save_path=None):
    """Save training history and summary metrics to JSON."""
    target = Path(save_path or (RESULTS_DIR / "training_results.json"))
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w") as f:
        json.dump({"training_history": history, "test_metrics": test_metrics, "timestamp": datetime.now().isoformat()}, f, indent=2, default=str)
