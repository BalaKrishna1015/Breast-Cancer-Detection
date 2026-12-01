"""Test-set evaluation and visualization for the trained ViT classifier."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.cuda.amp import autocast

try:
    from sklearn.metrics import classification_report
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import CLASS_NAMES, USE_AMP, RESULTS_DIR
from src.utils import (
    load_checkpoint, plot_confusion_matrix, plot_roc_curve,
    plot_precision_recall_curve, compute_metrics_numpy
)


@torch.no_grad()
def evaluate_model(model=None, test_loader=None, device=None):
    """Run test inference, compute metrics/curves, and save results/test_metrics.json."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if model is None:
        from src.model import build_model
        model = build_model(pretrained=False)
        load_checkpoint(model)

    model = model.to(device).eval()
    if test_loader is None:
        from src.dataset import get_dataloaders
        _, _, test_loader, _ = get_dataloaders()

    all_preds, all_labels, all_probs = [], [], []
    for images, labels in test_loader:
        with autocast(enabled=USE_AMP):
            outputs = model(images.to(device))
        probs = torch.softmax(outputs, dim=1)
        all_preds.extend(torch.argmax(probs, dim=1).cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs[:, 1].cpu().numpy())

    all_preds, all_labels, all_probs = np.array(all_preds), np.array(all_labels), np.array(all_probs)
    m = compute_metrics_numpy(all_labels, all_preds, all_probs)

    if HAS_SKLEARN:
        report = classification_report(all_labels, all_preds, target_names=[c.capitalize() for c in CLASS_NAMES], digits=4)
    else:
        report = f"Accuracy={m['accuracy']:.4f}, F1={m['f1']:.4f}, Sens={m['sensitivity']:.4f}, Spec={m['specificity']:.4f}"
    print(report)

    cm = plot_confusion_matrix(all_labels, all_preds)
    plot_roc_curve(all_labels, all_probs)
    pr_auc = plot_precision_recall_curve(all_labels, all_probs)

    metrics = {
        "accuracy": float(m["accuracy"]), "precision": float(m["precision"]), "recall": float(m["recall"]),
        "f1_score": float(m["f1"]), "sensitivity": float(m["sensitivity"]), "specificity": float(m["specificity"]),
        "auc_roc": float(m.get("auc", 0.5)), "pr_auc": float(pr_auc), "confusion_matrix": cm.tolist(),
        "classification_report": report, "total_test_samples": len(all_labels),
        "benign_count": int((all_labels == 0).sum()), "malignant_count": int((all_labels == 1).sum()),
        "true_labels": all_labels.tolist(), "predicted_labels": all_preds.tolist(),
        "predicted_probabilities": all_probs.tolist(),
    }
    metrics_path = RESULTS_DIR / "test_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[INFO] Test metrics saved to: {metrics_path}")
    return metrics


if __name__ == "__main__":
    evaluate_model()
