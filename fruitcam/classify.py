"""Bước 2: phân loại từng trái đã cắt ra — loại trái + tươi/hư."""
from dataclasses import dataclass
from pathlib import Path

import cv2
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


def to_square(img: np.ndarray) -> np.ndarray:
    """Đệm viền xám cho ảnh thành hình vuông — để bước CenterCrop của YOLO-cls không cắt mất
    hai đầu trái chuối (ảnh dài)."""
    h, w = img.shape[:2]
    if h == w:
        return img
    d = abs(h - w)
    top, left = (d // 2, 0) if h < w else (0, d // 2)
    bottom, right = (d - d // 2, 0) if h < w else (0, d - d // 2)
    return cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))


def _to_numpy(a) -> np.ndarray:
    if hasattr(a, "cpu"):
        a = a.cpu().numpy()
    return np.asarray(a, dtype=float)


class FreshnessClassifier:
    def __init__(self, model):
        self.model = model

    def predict(self, crops: list[np.ndarray]) -> list[Prediction]:
        if not crops:
            return []
        results = self.model.predict([to_square(c) for c in crops], imgsz=CLS_IMGSZ, verbose=False)
        preds = []
        for r in results:
            fruit, _ = parse_class_name(r.names[int(r.probs.top1)])
            # độ tin cậy tươi/hư = tổng xác suất của trạng thái đó trên cả 3 loại trái
            state_prob = {"fresh": 0.0, "rotten": 0.0}
            for idx, p in enumerate(_to_numpy(r.probs.data)):
                state_prob[parse_class_name(r.names[idx])[1]] += float(p)
            state = max(state_prob, key=state_prob.get)
            preds.append(Prediction(fruit, state, state_prob[state]))
        return preds


def load_classifier(weights: Path) -> FreshnessClassifier | None:
    if not Path(weights).exists():
        return None
    from ultralytics import YOLO

    try:
        model = YOLO(str(weights))
    except Exception as e:  # file tải dở / hỏng
        raise ValueError(f"File mô hình {weights} bị hỏng hoặc tải chưa xong: {e}") from e
    if getattr(model, "task", None) != "classify":
        raise ValueError(f"File {weights} không phải mô hình phân loại (task={model.task}).")
    return FreshnessClassifier(model)
