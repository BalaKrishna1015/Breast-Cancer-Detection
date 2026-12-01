"""PyTorch Dataset and DataLoader utilities for breast thermography images."""

import sys
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import (
    PROCESSED_DATA_DIR, CLASS_NAMES, NUM_CLASSES, IMAGE_SIZE,
    IMAGENET_MEAN, IMAGENET_STD, AUGMENTATION, BATCH_SIZE, NUM_WORKERS, PIN_MEMORY
)


class BreastThermographyDataset(Dataset):
    """Dataset reading images from processed/<split>/<class_name>/."""

    def __init__(self, split="train", transform=None):
        self.split = split
        self.split_dir = PROCESSED_DATA_DIR / split
        self.transform = transform
        self.class_to_idx = {name: idx for idx, name in enumerate(CLASS_NAMES)}
        self.idx_to_class = {idx: name for name, idx in self.class_to_idx.items()}

        self.samples = []
        for class_name in CLASS_NAMES:
            class_dir = self.split_dir / class_name
            if not class_dir.exists():
                continue
            for img_path in sorted(class_dir.iterdir()):
                if img_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                    self.samples.append((img_path, self.class_to_idx[class_name]))

        self.labels = [s[1] for s in self.samples]
        self.class_counts = Counter(self.labels)
        print(f"  [{split.upper()}] Loaded {len(self.samples)} images: "
              f"benign={self.class_counts.get(0, 0)}, malignant={self.class_counts.get(1, 0)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

    def get_class_weights(self):
        """Compute inverse-frequency class weights for CrossEntropyLoss."""
        total = len(self.labels)
        weights = torch.FloatTensor([total / (NUM_CLASSES * self.class_counts.get(i, 1)) for i in range(NUM_CLASSES)])
        print(f"  Class weights: {weights.tolist()}")
        return weights

    def get_sample_weights(self):
        """Return per-sample weights for WeightedRandomSampler."""
        class_weights = self.get_class_weights()
        return [class_weights[label].item() for label in self.labels]


def get_train_transforms():
    """Image transforms with data augmentation for training."""
    aug = AUGMENTATION
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=aug["random_horizontal_flip"]),
        transforms.RandomRotation(degrees=aug["random_rotation_degrees"]),
        transforms.ColorJitter(**aug["color_jitter"]),
        transforms.RandomAffine(**aug["random_affine"]),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_val_transforms():
    """Deterministic transforms for validation and test evaluation."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_dataloaders():
    """Build train, val, and test DataLoaders along with inverse-frequency class weights."""
    print("\n[INFO] Creating datasets and dataloaders...")
    train_dataset = BreastThermographyDataset("train", get_train_transforms())
    val_dataset = BreastThermographyDataset("val", get_val_transforms())
    test_dataset = BreastThermographyDataset("test", get_val_transforms())

    class_weights = train_dataset.get_class_weights()
    sample_weights = train_dataset.get_sample_weights()
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, sampler=sampler,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY
    )

    print(f"\n  DataLoader summary: Train={len(train_loader)} batches (bs={BATCH_SIZE}), "
          f"Val={len(val_loader)}, Test={len(test_loader)}")
    return train_loader, val_loader, test_loader, class_weights


if __name__ == "__main__":
    train_loader, val_loader, test_loader, class_weights = get_dataloaders()
    images, labels = next(iter(train_loader))
    print(f"Sample batch -> shape: {images.shape}, distribution: {Counter(labels.tolist())}")
