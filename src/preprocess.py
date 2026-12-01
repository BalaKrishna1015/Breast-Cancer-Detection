"""Preprocessing pipeline for the legacy IIR Breast Thermography ZIP dataset."""

import json
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import (
    ZIP_PATH, RAW_DATA_DIR, PROCESSED_DATA_DIR,
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO, RANDOM_SEED, CLASS_NAMES
)


def extract_dataset():
    """Extract the ZIP dataset into data/raw/."""
    if (RAW_DATA_DIR / "Benign").exists() and (RAW_DATA_DIR / "Malignant").exists():
        print("[INFO] Dataset already extracted. Skipping extraction.")
        return

    print(f"[INFO] Extracting dataset from {ZIP_PATH}...")
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        z.extractall(RAW_DATA_DIR.parent)

    extracted_dir = RAW_DATA_DIR.parent / "Breast Thermography"
    if extracted_dir.exists():
        for item in extracted_dir.iterdir():
            dest = RAW_DATA_DIR / item.name
            if dest.exists():
                shutil.rmtree(dest) if dest.is_dir() else dest.unlink()
            shutil.move(str(item), str(dest))
        extracted_dir.rmdir()
    print(f"[INFO] Dataset extracted to {RAW_DATA_DIR}")


def read_diagnostics():
    """Load Diagnostics.xlsx metadata if available."""
    diag_path = RAW_DATA_DIR / "Diagnostics.xlsx"
    if not diag_path.exists():
        print("[WARNING] Diagnostics.xlsx not found. Using folder structure for labels.")
        return None
    df = pd.read_excel(diag_path)
    print(f"[INFO] Diagnostics shape: {df.shape}, columns: {list(df.columns)}")
    return df


def get_patient_data():
    """Collect image paths grouped by patient ID to prevent cross-split leakage."""
    patients = []
    for label in CLASS_NAMES:
        label_dir = RAW_DATA_DIR / label.capitalize()
        if not label_dir.exists():
            label_dir = RAW_DATA_DIR / ("Benign" if label == "benign" else "Malignant")
        if not label_dir.exists():
            print(f"[ERROR] Directory not found: {label_dir}")
            continue

        for patient_dir in sorted(label_dir.iterdir()):
            if not patient_dir.is_dir():
                continue
            images = sorted(
                f for f in patient_dir.iterdir()
                if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
            )
            patients.append({
                "patient_id": patient_dir.name,
                "label": label,
                "images": images,
                "num_images": len(images),
            })
    return patients


def patient_level_split(patients):
    """Perform stratified train/val/test splitting at the patient level."""
    labels = [p["label"] for p in patients]
    train_val_idx, test_idx = train_test_split(
        range(len(patients)), test_size=TEST_RATIO, stratify=labels, random_state=RANDOM_SEED
    )
    train_val_labels = [labels[i] for i in train_val_idx]
    val_ratio_adj = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=val_ratio_adj, stratify=train_val_labels, random_state=RANDOM_SEED
    )
    return (
        [patients[i] for i in train_idx],
        [patients[i] for i in val_idx],
        [patients[i] for i in test_idx],
    )


def copy_to_processed(patients, split_name):
    """Copy patient images into data/processed/<split>/<class>/."""
    split_dir = PROCESSED_DATA_DIR / split_name
    count = 0
    for patient in patients:
        dest_dir = split_dir / patient["label"]
        dest_dir.mkdir(parents=True, exist_ok=True)
        for img_path in patient["images"]:
            shutil.copy2(str(img_path), str(dest_dir / img_path.name))
            count += 1
    print(f"  [{split_name.upper()}] Copied {count} images from {len(patients)} patients")
    return count


def compute_dataset_statistics():
    """Print per-split class counts."""
    stats = {}
    for split in ("train", "val", "test"):
        split_dir = PROCESSED_DATA_DIR / split
        split_stats = {
            lbl: len(list((split_dir / lbl).glob("*.jpg"))) if (split_dir / lbl).exists() else 0
            for lbl in CLASS_NAMES
        }
        split_stats["total"] = sum(split_stats.values())
        stats[split] = split_stats
    return stats


def compute_image_stats():
    """Compute RGB channel mean and standard deviation on the training split."""
    train_dir = PROCESSED_DATA_DIR / "train"
    means, stds, sizes = [], [], []
    for img_path in train_dir.rglob("*.jpg"):
        img = Image.open(img_path).convert("RGB")
        arr = np.array(img, dtype=np.float32) / 255.0
        means.append(arr.mean(axis=(0, 1)))
        stds.append(arr.std(axis=(0, 1)))
        sizes.append(img.size)

    mean, std = np.mean(means, axis=0), np.mean(stds, axis=0)
    print(f"  Dataset Mean (RGB): {mean.round(4).tolist()} | Std: {std.round(4).tolist()}")
    return mean.tolist(), std.tolist()


def run_preprocessing():
    """Run extraction, patient-level splitting, copying, and summary logging."""
    extract_dataset()
    read_diagnostics()
    patients = get_patient_data()
    print(f"[INFO] Found {len(patients)} patients: {dict(Counter(p['label'] for p in patients))}")

    train_p, val_p, test_p = patient_level_split(patients)
    for split in ("train", "val", "test"):
        split_dir = PROCESSED_DATA_DIR / split
        if split_dir.exists():
            shutil.rmtree(split_dir)
        split_dir.mkdir(parents=True)

    copy_to_processed(train_p, "train")
    copy_to_processed(val_p, "val")
    copy_to_processed(test_p, "test")

    stats = compute_dataset_statistics()
    compute_image_stats()

    split_info = {
        "train": [p["patient_id"] for p in train_p],
        "val": [p["patient_id"] for p in val_p],
        "test": [p["patient_id"] for p in test_p],
    }
    with open(PROCESSED_DATA_DIR / "split_info.json", "w") as f:
        json.dump(split_info, f, indent=2)
    return stats


if __name__ == "__main__":
    run_preprocessing()
