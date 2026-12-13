"""Bước 1: tìm vị trí trái cây trong khung hình."""
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from fruitcam.config import COCO_FRUIT_IDS, DEFAULT_DET_CONF


@dataclass(frozen=True)
class Box:
    x1: int
    y1: int
    x2: int
    y2: int
    fruit: str | None
    det_conf: float | None


Detector = Callable[[np.ndarray], list[Box]]

_KERNEL = np.ones((5, 5), np.uint8)


def detect_by_background(frame: np.ndarray, min_area_ratio: float = 0.005,
                         max_area_ratio: float = 0.5) -> list[Box]:
    """Tách vật thể khỏi nền trơn (trắng/xám): vùng có màu đậm HOẶC tối là trái cây."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    sat, val = hsv[:, :, 1], hsv[:, :, 2]
    otsu_t, _ = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    sat_t = otsu_t if otsu_t >= 40 else 60
    mask = ((sat > sat_t) | (val < 80)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _KERNEL)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    frame_area = frame.shape[0] * frame.shape[1]
    lo, hi = min_area_ratio * frame_area, max_area_ratio * frame_area
    boxes = []
    for c in contours:
        if lo <= cv2.contourArea(c) <= hi:
            x, y, w, h = cv2.boundingRect(c)
            boxes.append(Box(x, y, x + w, y + h, None, None))
    return boxes


def _to_numpy(a) -> np.ndarray:
    if hasattr(a, "cpu"):
        a = a.cpu().numpy()
    return np.asarray(a)


class YoloFruitDetector:
    """Bọc YOLO COCO có sẵn, chỉ giữ táo / chuối / cam."""

    def __init__(self, model, conf: float = DEFAULT_DET_CONF):
        self.model = model
        self.conf = conf

    def __call__(self, frame: np.ndarray) -> list[Box]:
        results = self.model.predict(frame, classes=list(COCO_FRUIT_IDS), conf=self.conf,
                                     verbose=False)
        b = results[0].boxes
        boxes = []
        for (x1, y1, x2, y2), cls, conf in zip(_to_numpy(b.xyxy), _to_numpy(b.cls),
                                               _to_numpy(b.conf)):
            fruit = COCO_FRUIT_IDS.get(int(cls))
            if fruit is not None:
                boxes.append(Box(int(x1), int(y1), int(x2), int(y2), fruit, float(conf)))
        return boxes


def load_yolo_detector(weights: Path) -> YoloFruitDetector:
    from ultralytics import YOLO

    return YoloFruitDetector(YOLO(str(weights)))
