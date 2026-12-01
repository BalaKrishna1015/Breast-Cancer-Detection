"""Training and evaluation script for Hybrid Quantum-Classical (CNN-QML / ViT-QML) models."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import MODELS_DIR, RESULTS_DIR
from src.dataset import get_dataloaders
from src.qml_model import build_qml_model
from src.utils import compute_metrics_numpy


def train_qml_epoch(model, dataloader, criterion, optimizer, device):
    """Run a single training epoch for a hybrid quantum-classical model."""
    model.train()
    running_loss, all_preds, all_targets = 0.0, [], []

    for images, targets in dataloader:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        all_preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
        all_targets.extend(targets.cpu().numpy())

    metrics = compute_metrics_numpy(np.array(all_targets), np.array(all_preds))
    metrics["loss"] = running_loss / len(dataloader.dataset)
    return metrics


@torch.no_grad()
def evaluate_qml(model, dataloader, criterion, device):
    """Evaluate a hybrid QML model and return metrics plus raw predictions."""
    model.eval()
    running_loss, all_preds, all_targets, all_probs = 0.0, [], [], []

    for images, targets in dataloader:
        images, targets = images.to(device), targets.to(device)
        outputs = model(images)
        loss = criterion(outputs, targets)

        running_loss += loss.item() * images.size(0)
        all_probs.extend(torch.softmax(outputs, dim=1)[:, 1].cpu().numpy())
        all_preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
        all_targets.extend(targets.cpu().numpy())

    y_true, y_pred, y_prob = np.array(all_targets), np.array(all_preds), np.array(all_probs)
    metrics = compute_metrics_numpy(y_true, y_pred, y_prob)
    metrics["loss"] = running_loss / len(dataloader.dataset)
    return metrics, y_true, y_pred, y_prob


def run_qml_experiment(model_type="cnn", n_qubits=4, n_layers=2, epochs=15, lr=1e-3):
    """Train a hybrid QML model, reload its best validation checkpoint, and evaluate on test."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nHYBRID QML TRAINING ({model_type.upper()}-QML) | Device: {device} | Qubits: {n_qubits}, Layers: {n_layers}")

    train_loader, val_loader, test_loader, weights = get_dataloaders()
    vit_ckpt = MODELS_DIR / "best_vit_model.pth"
    vit_path = str(vit_ckpt) if vit_ckpt.exists() else None

    model = build_qml_model(
        model_type=model_type, n_qubits=n_qubits, n_layers=n_layers, num_classes=2, vit_weights_path=vit_path
    ).to(device)
    print(f"[MODEL] Trainable Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    criterion = nn.CrossEntropyLoss(weight=weights.to(device)) if weights is not None else nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    qml_results_dir = RESULTS_DIR / "qml_results"
    qml_models_dir = qml_results_dir / "models"
    qml_models_dir.mkdir(parents=True, exist_ok=True)
    save_path = qml_models_dir / f"best_{model_type}_qml_model.pth"

    best_val_f1, best_epoch, history = -1.0, 0, []
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        train_m = train_qml_epoch(model, train_loader, criterion, optimizer, device)
        val_m, _, _, _ = evaluate_qml(model, val_loader, criterion, device)
        scheduler.step()

        saved_flag = ""
        if val_m["f1"] > best_val_f1:
            best_val_f1, best_epoch = val_m["f1"], epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_metrics": val_m,
                "model_type": model_type,
                "n_qubits": n_qubits,
                "n_layers": n_layers,
            }, save_path)
            saved_flag = " [BEST SAVED]"

        print(f"Epoch [{epoch:2d}/{epochs:2d}] ({time.time() - ep_start:.1f}s) | "
              f"Train Loss: {train_m['loss']:.4f} Acc: {train_m['accuracy']:.4f} | "
              f"Val Loss: {val_m['loss']:.4f} Acc: {val_m['accuracy']:.4f} F1: {val_m['f1']:.4f}{saved_flag}")
        history.append({"epoch": epoch, "train": train_m, "val": val_m})

    print(f"\n[DONE] Total time: {time.time() - start_time:.1f}s | Best Val F1: {best_val_f1:.4f} (Epoch {best_epoch})")

    if save_path.exists():
        chk = torch.load(save_path, map_location=device, weights_only=False)
        model.load_state_dict(chk["model_state_dict"])

    test_m, y_true, y_pred, _ = evaluate_qml(model, test_loader, criterion, device)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    cm = [[tn, fp], [fn, tp]]

    print(f"TEST -> Acc: {test_m['accuracy']:.4f} | F1: {test_m['f1']:.4f} | "
          f"Sens: {test_m['sensitivity']:.4f} | Spec: {test_m['specificity']:.4f} | CM: {cm}")

    out_file = qml_results_dir / f"{model_type}_qml_test_metrics.json"
    with open(out_file, "w") as f:
        json.dump({
            "model_type": f"{model_type}_qml", "n_qubits": n_qubits, "n_layers": n_layers,
            "best_val_f1": best_val_f1, "best_epoch": best_epoch,
            "test_metrics": test_m, "confusion_matrix": cm, "history": history,
        }, f, indent=2)
    print(f"[SAVED] Metrics written to {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Hybrid Quantum-Classical Classifier")
    parser.add_argument("--model", type=str, default="cnn", choices=["cnn", "vit"])
    parser.add_argument("--qubits", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    run_qml_experiment(args.model, args.qubits, args.layers, args.epochs, args.lr)
