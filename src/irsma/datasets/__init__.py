"""Dataset loaders for MVTec AD 2 (primary) and VisA (separate generalization benchmark)."""

from dataclasses import dataclass
from pathlib import Path
import csv
import random
import numpy as np
from PIL import Image
import torch
import torchvision.transforms.functional as TF

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class SampleItem:
    image_path: str
    mask_path: str | None
    label: int  # 0 = normal, 1 = anomalous
    defect_type: str


def normalize_imagenet(x: torch.Tensor) -> torch.Tensor:
    """Normalize (B, 3, H, W) tensor in [0, 1] for DINOv2."""
    mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


def load_image_tensor(path: str | Path, input_size: int = 336) -> torch.Tensor:
    """Load RGB image as (1, 3, H, W) float32 tensor in [0, 1]."""
    img = Image.open(path).convert("RGB")
    img = img.resize((input_size, input_size), Image.Resampling.BILINEAR)
    return TF.to_tensor(img).unsqueeze(0)


def load_mask_array(path: str | None, input_size: int = 336) -> np.ndarray:
    """Load binary ground-truth mask as (H, W) uint8 array."""
    if path is None:
        return np.zeros((input_size, input_size), dtype=np.uint8)
    mask = Image.open(path).convert("L")
    mask = mask.resize((input_size, input_size), Image.Resampling.NEAREST)
    arr = np.asarray(mask, dtype=np.uint8)
    return (arr > 0).astype(np.uint8)


def list_mvtec_ad2_categories(root: str | Path) -> list[str]:
    """List available MVTec AD 2 category directories."""
    p = Path(root)
    if not p.exists():
        return []
    return sorted([d.name for d in p.iterdir() if d.is_dir() and (d / "train" / "good").exists()])


def load_mvtec_ad2_category(
    root: str | Path,
    category: str,
    test_split: str = "test_public",
) -> tuple[list[SampleItem], list[SampleItem]]:
    """Load train/good and test_public items for one MVTec AD 2 category."""
    cat_dir = Path(root) / category
    train_dir = cat_dir / "train" / "good"
    if not train_dir.exists():
        raise FileNotFoundError(f"MVTec AD 2 train/good not found: {train_dir}")

    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    train_items = [
        SampleItem(str(p), None, 0, "good")
        for p in sorted(train_dir.iterdir())
        if p.suffix.lower() in exts
    ]

    test_dir = cat_dir / test_split
    if not test_dir.exists():
        raise FileNotFoundError(f"MVTec AD 2 split not found: {test_dir}")

    test_items: list[SampleItem] = []
    gt_root = test_dir / "ground_truth"
    for sub in sorted(test_dir.iterdir()):
        if not sub.is_dir() or sub.name == "ground_truth":
            continue
        is_good = sub.name == "good"
        for img_p in sorted(sub.iterdir()):
            if img_p.suffix.lower() not in exts:
                continue
            mask_p: str | None = None
            if not is_good and gt_root.exists():
                cand1 = gt_root / sub.name / f"{img_p.stem}_mask.png"
                cand2 = gt_root / sub.name / f"{img_p.stem}.png"
                if cand1.exists():
                    mask_p = str(cand1)
                elif cand2.exists():
                    mask_p = str(cand2)
            test_items.append(SampleItem(str(img_p), mask_p, 0 if is_good else 1, sub.name))

    return train_items, test_items


def list_visa_categories(root: str | Path) -> list[str]:
    """List available VisA category directories."""
    p = Path(root)
    if not p.exists():
        return []
    return sorted([
        d.name for d in p.iterdir()
        if d.is_dir() and (d / "Data" / "Images" / "Normal").exists()
    ])


def load_visa_category(
    root: str | Path,
    category: str,
    train_fraction: float = 0.5,
    split_seed: int = 42,
) -> tuple[list[SampleItem], list[SampleItem]]:
    """Load VisA category using split_csv/1cls.csv if present, else deterministic 50/50 normal split."""
    root_p = Path(root)
    csv_path = root_p / "split_csv" / "1cls.csv"
    if csv_path.exists():
        train_items: list[SampleItem] = []
        test_items: list[SampleItem] = []
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["object"] != category:
                    continue
                img_p = str(root_p / row["image"])
                mask_rel = row.get("mask", "")
                mask_p = str(root_p / mask_rel) if mask_rel else None
                label = 0 if row["label"].lower() == "normal" else 1
                item = SampleItem(img_p, mask_p, label, row["label"])
                if row["split"] == "train":
                    train_items.append(item)
                else:
                    test_items.append(item)
        if train_items and test_items:
            return train_items, test_items

    cat_dir = root_p / category
    norm_dir = cat_dir / "Data" / "Images" / "Normal"
    anom_dir = cat_dir / "Data" / "Images" / "Anomaly"
    mask_dir = cat_dir / "Data" / "Masks" / "Anomaly"
    exts = {".png", ".jpg", ".jpeg", ".bmp"}

    norm_imgs = [p for p in sorted(norm_dir.iterdir()) if p.suffix.lower() in exts]
    rng = random.Random(split_seed)
    rng.shuffle(norm_imgs)
    n_train = max(1, int(len(norm_imgs) * train_fraction))
    train_items = [SampleItem(str(p), None, 0, "normal") for p in norm_imgs[:n_train]]
    test_items = [SampleItem(str(p), None, 0, "normal") for p in norm_imgs[n_train:]]

    if anom_dir.exists():
        for p in sorted(anom_dir.iterdir()):
            if p.suffix.lower() not in exts:
                continue
            cand = mask_dir / f"{p.stem}.png"
            test_items.append(SampleItem(str(p), str(cand) if cand.exists() else None, 1, "anomaly"))

    return train_items, test_items


def sample_support_items(train_items: list[SampleItem], k_shot: int, seed: int) -> list[SampleItem]:
    """Deterministically sample K normal-only support images."""
    if k_shot > len(train_items):
        raise ValueError(f"Requested k_shot={k_shot} > available train_items={len(train_items)}")
    rng = random.Random(seed)
    return rng.sample(train_items, k_shot)
