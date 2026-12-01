"""Preprocessing pipeline for the DMR-IR breast thermography archive (archive.zip)."""

import io
import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
ZIP_PATH = PROJECT_ROOT / "archive.zip"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def preprocess_dmr_dataset(seed=42):
    """Extract segmented DMR-IR PNGs, convert to RGB, and build patient-level splits."""
    random.seed(seed)
    if not ZIP_PATH.exists():
        raise FileNotFoundError(f"Archive not found: {ZIP_PATH}")

    print(f"[INFO] Opening DMR-IR archive: {ZIP_PATH.name} ({ZIP_PATH.stat().st_size / 1e6:.1f} MB)...")
    z = zipfile.ZipFile(ZIP_PATH, "r")

    for split in ("train", "val", "test"):
        for cls_name in ("benign", "malignant"):
            d = PROCESSED_DIR / split / cls_name
            d.mkdir(parents=True, exist_ok=True)
            for f in d.glob("*.png"):
                f.unlink()

    png_paths = [p for p in z.namelist() if p.endswith(".png") and "/Segmentadas/" in p]
    print(f"[INFO] Found {len(png_paths)} segmented PNG images in archive.")

    dev_patients = defaultdict(list)
    test_images = defaultdict(list)

    for p in png_paths:
        match = re.search(r"/(DOENTES|SAUDA[^/]+)/([^/]+)/", p)
        if not match:
            continue
        cat_str, pat_id = match.group(1), match.group(2)
        cls_name = "malignant" if "DOENTES" in cat_str else "benign"

        if "12 Novos Casos" in p:
            test_images[cls_name].append((pat_id, p))
        else:
            dev_patients[(cls_name, pat_id)].append(p)

    # Patient-level 80/20 train/val split prevents data leakage across views
    train_images, val_images = defaultdict(list), defaultdict(list)
    split_patients = {
        "train": [],
        "val": [],
        "test": sorted({pat for items in test_images.values() for pat, _ in items}),
    }

    for cls_name in ("benign", "malignant"):
        pats = sorted(pat for (c, pat) in dev_patients if c == cls_name)
        random.shuffle(pats)
        n_val = max(1, int(len(pats) * 0.20))
        val_pats, train_pats = set(pats[:n_val]), set(pats[n_val:])

        split_patients["val"].extend(sorted(val_pats))
        split_patients["train"].extend(sorted(train_pats))

        for pat in pats:
            target = val_images if pat in val_pats else train_images
            target[cls_name].extend((pat, p) for p in dev_patients[(cls_name, pat)])

    all_splits = {"train": train_images, "val": val_images, "test": test_images}
    counts = defaultdict(Counter)
    total_saved = 0

    print("\n[INFO] Extracting and converting images to 3-channel RGB...")
    for split_name, cls_dict in all_splits.items():
        for cls_name, items in cls_dict.items():
            dest_dir = PROCESSED_DIR / split_name / cls_name
            for pat_id, zip_entry in items:
                dest_path = dest_dir / f"pat_{pat_id}_{Path(zip_entry).name}"
                img_bytes = z.read(zip_entry)
                with Image.open(io.BytesIO(img_bytes)) as img:
                    img.convert("RGB").save(dest_path, format="PNG")

                counts[split_name][cls_name] += 1
                total_saved += 1
                if total_saved % 200 == 0 or total_saved == len(png_paths):
                    print(f"  Processed {total_saved}/{len(png_paths)} images...")

    z.close()

    split_summary = {
        "dataset_name": "DMR-IR (Thiago Alves Elias da Silva / UFF)",
        "total_images": total_saved,
        "splits": {s: dict(counts[s]) for s in ("train", "val", "test")},
        "patient_splits": split_patients,
    }
    info_path = PROCESSED_DIR / "split_info.json"
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(split_summary, f, indent=2)

    print(f"\n[DONE] Total processed images: {total_saved} -> {info_path}")
    for s in ("train", "val", "test"):
        c = counts[s]
        print(f"  [{s.upper():5s}] Total: {sum(c.values()):4d} | Benign: {c['benign']:4d} | Malignant: {c['malignant']:4d}")
    return split_summary


if __name__ == "__main__":
    preprocess_dmr_dataset()
