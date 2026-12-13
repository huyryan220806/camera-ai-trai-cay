"""Lưu ảnh trái cây cắt từ webcam để train thêm."""
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from fruitcam.classify import crop_with_padding, to_square
from fruitcam.config import CLASS_NAMES, WEBCAM_DATA_DIR
from fruitcam.detect import Box


def save_crops(frame: np.ndarray, boxes: list[Box], class_name: str,
               out_root: Path = WEBCAM_DATA_DIR) -> list[Path]:
    if class_name not in CLASS_NAMES:
        raise ValueError(f"Lớp không hợp lệ: {class_name!r}. Chọn một trong {CLASS_NAMES}")
    out_dir = Path(out_root) / class_name
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    paths = []
    for i, box in enumerate(boxes):
        path = out_dir / f"{stamp}_{i}.jpg"
        ok, buf = cv2.imencode(".jpg", to_square(crop_with_padding(frame, box)))
        if ok:
            buf.tofile(str(path))  # tofile chịu được đường dẫn có dấu trên Windows
            paths.append(path)
    return paths
