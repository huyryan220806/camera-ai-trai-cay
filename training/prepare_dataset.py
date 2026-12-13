"""Gộp bộ Kaggle (fresh/rotten) + ảnh webcam tự chụp thành thư mục train/val cho YOLO-cls.

    python -m training.prepare_dataset --kaggle <thư mục giải nén> --webcam data/webcam --out cls_data
"""
import argparse
import random
import shutil
from pathlib import Path

from fruitcam.config import CLASS_NAMES

KAGGLE_DIR_TO_CLASS: dict[str, str] = {
    "freshapples": "apple_fresh", "rottenapples": "apple_rotten",
    "freshbanana": "banana_fresh", "rottenbanana": "banana_rotten",
    "freshoranges": "orange_fresh", "rottenoranges": "orange_rotten",
}
_SPLIT = {"train": "train", "test": "val"}
_IMG_EXT = {".jpg", ".jpeg", ".png"}


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in _IMG_EXT)


def _find_kaggle_dirs(kaggle_root: Path) -> dict[tuple[str, str], Path]:
    """{(split, class): thư mục} — zip Kaggle có bản trùng lồng nhau, chỉ lấy bản đầu tiên."""
    found: dict[tuple[str, str], Path] = {}
    for d in sorted(p for p in Path(kaggle_root).rglob("*") if p.is_dir()):
        cls, split = KAGGLE_DIR_TO_CLASS.get(d.name.lower()), _SPLIT.get(d.parent.name.lower())
        if cls and split and (split, cls) not in found:
            found[(split, cls)] = d
    return found


def prepare(kaggle_root: Path, webcam_root: Path | None, out_root: Path,
            webcam_repeat: int = 5, webcam_val_ratio: float = 0.2,
            seed: int = 0) -> dict[str, dict[str, int]]:
    found = _find_kaggle_dirs(kaggle_root)
    if not found:
        raise FileNotFoundError(
            f"Không tìm thấy thư mục Kaggle (train/freshapples, test/rottenbanana, ...) trong {kaggle_root}")

    out_root = Path(out_root)
    shutil.rmtree(out_root, ignore_errors=True)  # chạy lại → làm sạch, không giữ ảnh cũ đã xóa
    counts = {split: {c: 0 for c in CLASS_NAMES} for split in ("train", "val")}
    for split in counts:
        for c in CLASS_NAMES:
            (out_root / split / c).mkdir(parents=True, exist_ok=True)

    for (split, cls), d in found.items():
        for img in _images(d):
            shutil.copy2(img, out_root / split / cls / f"k_{img.name}")
            counts[split][cls] += 1

    if webcam_root is not None and Path(webcam_root).is_dir():
        rng = random.Random(seed)
        for cls in CLASS_NAMES:
            folder = Path(webcam_root) / cls
            if not folder.is_dir():
                continue
            imgs = _images(folder)
            rng.shuffle(imgs)
            n_val = round(len(imgs) * webcam_val_ratio)
            for img in imgs[:n_val]:
                shutil.copy2(img, out_root / "val" / cls / f"w_{img.name}")
                counts["val"][cls] += 1
            for img in imgs[n_val:]:
                for k in range(webcam_repeat):
                    shutil.copy2(img, out_root / "train" / cls / f"w_{img.stem}_r{k}{img.suffix}")
                    counts["train"][cls] += 1
    return counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Chuẩn bị dữ liệu phân loại trái tươi/hư")
    ap.add_argument("--kaggle", required=True, type=Path)
    ap.add_argument("--webcam", type=Path, default=None)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--repeat", type=int, default=5)
    a = ap.parse_args()
    for split, per_class in prepare(a.kaggle, a.webcam, a.out, a.repeat).items():
        print(split, per_class)
