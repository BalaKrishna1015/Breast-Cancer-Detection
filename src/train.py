"""Training loop for the ViT-Base/16 breast cancer classifier."""

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import (
    NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY, USE_AMP,
    EARLY_STOPPING_PATIENCE, SCHEDULER, SCHEDULER_PARAMS, CLASS_WEIGHTS
)
from src.dataset import get_dataloaders
from src.model import build_model
from src.utils import (
    setup_logger, save_checkpoint, EarlyStopping, plot_training_history,
    plot_sample_images, plot_class_distribution, save_training_results, compute_metrics_numpy
)


def compute_metrics(y_true, y_pred):
    """Compute classification metrics using NumPy."""
    return compute_metrics_numpy(y_true, y_pred)


def train_one_epoch(model, dataloader, criterion, optimizer, scaler, device):
    """Run one training epoch with optional mixed precision."""
    model.train()
    running_loss, all_preds, all_labels = 0.0, [], []

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        with autocast(enabled=USE_AMP):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        all_preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    metrics = compute_metrics(all_labels, all_preds)
    metrics["loss"] = running_loss / len(dataloader)
    return metrics


@torch.no_grad()
def validate(model, dataloader, criterion, device):
    """Evaluate model on a validation/test DataLoader."""
    model.eval()
    running_loss, all_preds, all_labels, all_probs = 0.0, [], [], []

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        with autocast(enabled=USE_AMP):
            outputs = model(images)
            loss = criterion(outputs, labels)

        probs = torch.softmax(outputs, dim=1)
        running_loss += loss.item()
        all_preds.extend(torch.argmax(probs, dim=1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs[:, 1].cpu().numpy())

    metrics = compute_metrics(all_labels, all_preds)
    metrics["loss"] = running_loss / len(dataloader)
    return metrics, np.array(all_labels), np.array(all_preds), np.array(all_probs)


def get_scheduler(optimizer):
    """Build learning-rate scheduler configured in src/config.py."""
    if SCHEDULER == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, **SCHEDULER_PARAMS["cosine"])
    if SCHEDULER == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, **SCHEDULER_PARAMS["step"])
    if SCHEDULER == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", **SCHEDULER_PARAMS["plateau"])
    return None


def train():
    """Execute full ViT training pipeline and checkpoint best validation F1."""
    logger = setup_logger()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    if device.type == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

    train_loader, val_loader, test_loader, class_weights = get_dataloaders()
    plot_sample_images(train_loader)
    plot_class_distribution(
        train_loader.dataset.class_counts, val_loader.dataset.class_counts, test_loader.dataset.class_counts
    )

    model = build_model().to(device)
    weights = (torch.FloatTensor(CLASS_WEIGHTS) if CLASS_WEIGHTS is not None else class_weights).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = get_scheduler(optimizer)
    scaler = GradScaler(enabled=USE_AMP)
    early_stopping = EarlyStopping(patience=EARLY_STOPPING_PATIENCE, mode="max")

    history = {k: [] for k in (
        "train_loss", "val_loss", "train_acc", "val_acc",
        "train_f1", "val_f1", "train_sens", "val_sens", "train_spec", "val_spec", "lr"
    )}
    best_val_f1, best_epoch = 0.0, 0
    start_time = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        ep_start = time.time()
        train_m = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_m, _, _, _ = validate(model, val_loader, criterion, device)

        current_lr = optimizer.param_groups[0]["lr"]
        if scheduler:
            scheduler.step(val_m["f1"]) if SCHEDULER == "plateau" else scheduler.step()

        for split, m in (("train", train_m), ("val", val_m)):
            history[f"{split}_loss"].append(m["loss"])
            history[f"{split}_acc"].append(m["accuracy"])
            history[f"{split}_f1"].append(m["f1"])
            history[f"{split}_sens"].append(m.get("sensitivity", 0.0))
            history[f"{split}_spec"].append(m.get("specificity", 0.0))
        history["lr"].append(current_lr)

        logger.info(
            f"Epoch [{epoch:2d}/{NUM_EPOCHS}] ({time.time() - ep_start:.1f}s) | "
            f"Train Loss: {train_m['loss']:.4f} F1: {train_m['f1']:.4f} | "
            f"Val Loss: {val_m['loss']:.4f} Acc: {val_m['accuracy']:.4f} F1: {val_m['f1']:.4f} | "
            f"Sens: {val_m['sensitivity']:.4f} Spec: {val_m['specificity']:.4f}"
        )

        if val_m["f1"] > best_val_f1:
            best_val_f1, best_epoch = val_m["f1"], epoch
            save_checkpoint(model, optimizer, epoch, val_m)
            logger.info(f"  Saved best model (Epoch {best_epoch}, Val F1={best_val_f1:.4f})")

        save_training_results(history, {"best_val_f1": best_val_f1, "best_epoch": best_epoch, "current_epoch": epoch})
        if early_stopping(val_m["f1"]):
            logger.info(f"[EARLY STOPPING] Halted at epoch {epoch}.")
            break

    logger.info(f"Training complete in {(time.time() - start_time) / 60:.1f} min | Best Val F1: {best_val_f1:.4f}")
    plot_training_history(history)
    save_training_results(history, {"best_val_f1": best_val_f1, "best_epoch": best_epoch})
    return model, history, test_loader


if __name__ == "__main__":
    trained_model, _, test_loader = train()
    from src.evaluate import evaluate_model
    evaluate_model(trained_model, test_loader)
