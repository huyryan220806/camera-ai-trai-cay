"""Bước 2: phân loại từng trái đã cắt ra — loại trái + tươi/hư."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fruitcam.config import CLS_IMGSZ, CROP_PAD_RATIO
from fruitcam.detect import Box


@dataclass(frozen=True)
class Prediction:
    fruit: str
    state: str  # "fresh" | "rotten"
    conf: float


def parse_class_name(name: str) -> tuple[str, str]:
    fruit, state = name.rsplit("_", 1)
    return fruit, state


def _span(lo: int, hi: int, pad: int, limit: int) -> tuple[int, int]:
    a, b = max(0, lo - pad), min(limit, hi + pad)
    if b <= a:  # box rỗng / nằm ngoài ảnh → nới tối thiểu 1 px trong biên
        a = min(max(0, lo), limit - 1)
        b = a + 1
    return a, b


def crop_with_padding(frame: np.ndarray, box: Box, pad_ratio: float = CROP_PAD_RATIO) -> np.ndarray:
    h, w = frame.shape[:2]
    px = int(pad_ratio * (box.x2 - box.x1))
    py = int(pad_ratio * (box.y2 - box.y1))
    x1, x2 = _span(box.x1, box.x2, px, w)
    y1, y2 = _span(box.y1, box.y2, py, h)
    return frame[y1:y2, x1:x2]


class FreshnessClassifier:
    def __init__(self, model):
        self.model = model

    def predict(self, crops: list[np.ndarray]) -> list[Prediction]:
        if not crops:
            return []
        results = self.model.predict(crops, imgsz=CLS_IMGSZ, verbose=False)
        preds = []
        for r in results:
            fruit, state = parse_class_name(r.names[int(r.probs.top1)])
            preds.append(Prediction(fruit, state, float(r.probs.top1conf)))
        return preds


def load_classifier(weights: Path) -> FreshnessClassifier | None:
    if not Path(weights).exists():
        return None
    from ultralytics import YOLO

    return FreshnessClassifier(YOLO(str(weights)))
