"""Exploratory Data Analysis (EDA) visualizations for breast thermography splits."""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import RAW_DATA_DIR, PROCESSED_DATA_DIR, PLOTS_DIR, CLASS_NAMES


def _iter_images(directory):
    return sorted(p for p in directory.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")) if directory.exists() else []


def plot_class_distribution():
    """Plot per-split bar chart and overall class balance pie chart."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    splits_data = {
        split: {lbl: len(_iter_images(PROCESSED_DATA_DIR / split / lbl)) for lbl in CLASS_NAMES}
        for split in ("train", "val", "test")
    }

    x, width = np.arange(len(CLASS_NAMES)), 0.25
    for i, (split, color) in enumerate(zip(("train", "val", "test"), ("#2196F3", "#FF9800", "#4CAF50"))):
        vals = [splits_data[split][c] for c in CLASS_NAMES]
        bars = axes[0].bar(x + (i - 1) * width, vals, width, label=split.capitalize(), color=color, alpha=0.85)
        for bar in bars:
            h = bar.get_height()
            axes[0].annotate(f"{int(h)}", (bar.get_x() + bar.get_width() / 2, h),
                             xytext=(0, 3), textcoords="offset points", ha="center", fontweight="bold")

    axes[0].set_title("Class Distribution Across Splits", fontsize=13, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([c.capitalize() for c in CLASS_NAMES])
    axes[0].set_ylabel("Number of Images")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis="y")

    total_b = sum(s["benign"] for s in splits_data.values())
    total_m = sum(s["malignant"] for s in splits_data.values())
    axes[1].pie([total_b, total_m], labels=["Benign", "Malignant"], autopct="%1.1f%%",
                colors=["#4CAF50", "#F44336"], startangle=90, explode=(0, 0.05))
    axes[1].set_title(f"Overall Class Balance ({total_b + total_m} images)", fontsize=13, fontweight="bold")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "class_distribution.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()


def plot_sample_images():
    """Plot a 2x6 sample grid of benign and malignant training thermograms."""
    fig, axes = plt.subplots(2, 6, figsize=(18, 7))
    for row, label in enumerate(CLASS_NAMES):
        for col, img_path in enumerate(_iter_images(PROCESSED_DATA_DIR / "train" / label)[:6]):
            axes[row, col].imshow(Image.open(img_path))
            axes[row, col].set_title(img_path.stem, fontsize=8)
            axes[row, col].axis("off")
        axes[row, 0].set_ylabel(label.capitalize(), fontsize=13, fontweight="bold")

    fig.suptitle("Sample Breast Thermography Images", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "sample_images.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()


def plot_pixel_intensity_distribution():
    """Plot grayscale pixel intensity histograms for both classes."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for idx, label in enumerate(CLASS_NAMES):
        pixels = []
        for img_path in _iter_images(PROCESSED_DATA_DIR / "train" / label)[:30]:
            pixels.extend(np.array(Image.open(img_path).convert("L")).flatten())
        color = "#4CAF50" if label == "benign" else "#F44336"
        axes[idx].hist(pixels, bins=50, color=color, alpha=0.7, edgecolor="white", density=True)
        axes[idx].set_title(f"{label.capitalize()} Pixel Intensity", fontsize=12, fontweight="bold")
        axes[idx].set_xlabel("Pixel Intensity")
        axes[idx].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "pixel_intensity.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()


def plot_patient_metadata():
    """Plot patient age, temperature, and weight distributions from Diagnostics.xlsx."""
    diag_path = RAW_DATA_DIR / "Diagnostics.xlsx"
    if not diag_path.exists():
        print("[EDA] Diagnostics.xlsx not found, skipping metadata analysis.")
        return

    df = pd.read_excel(diag_path)
    benign_ids = {d.name for d in (RAW_DATA_DIR / "Benign").iterdir() if d.is_dir()} if (RAW_DATA_DIR / "Benign").exists() else set()
    malig_ids = {d.name for d in (RAW_DATA_DIR / "Malignant").iterdir() if d.is_dir()} if (RAW_DATA_DIR / "Malignant").exists() else set()
    df["Class"] = df["Image"].apply(lambda x: "Malignant" if x in malig_ids else ("Benign" if x in benign_ids else "Unknown"))
    df = df[df["Class"] != "Unknown"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    cols = [("Age(years)", "Age (years)"), (next((c for c in df.columns if "Temp" in c), None), "Temperature (C)"),
            (next((c for c in df.columns if "Weight" in c), None), "Weight (Kg)")]
    for ax, (col, xlabel) in zip(axes, cols):
        if col and col in df.columns:
            for cls, color in (("Benign", "#4CAF50"), ("Malignant", "#F44336")):
                ax.hist(df[df["Class"] == cls][col].dropna(), bins=15, color=color, alpha=0.6, label=cls)
            ax.set_xlabel(xlabel)
            ax.legend()
            ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "patient_metadata.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()


def run_eda():
    """Generate all exploratory data analysis figures in results/plots/."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_class_distribution()
    plot_sample_images()
    plot_pixel_intensity_distribution()
    plot_patient_metadata()
    print(f"[EDA] Plots saved to {PLOTS_DIR}")


if __name__ == "__main__":
    run_eda()
