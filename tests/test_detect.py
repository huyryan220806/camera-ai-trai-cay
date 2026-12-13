import cv2
import numpy as np
from types import SimpleNamespace

from fruitcam.detect import Box, YoloFruitDetector, detect_by_background


def _white(h=240, w=320):
    return np.full((h, w, 3), 235, np.uint8)


def test_background_finds_colored_and_dark_fruit():
    img = _white()
    cv2.circle(img, (80, 120), 30, (0, 0, 200), -1)    # trái đỏ (tươi)
    cv2.circle(img, (230, 120), 30, (30, 30, 40), -1)  # trái đen (hư)
    boxes = detect_by_background(img)
    assert len(boxes) == 2
    assert all(b.fruit is None for b in boxes)


def test_background_empty_frame_returns_nothing():
    assert detect_by_background(_white()) == []


def test_background_ignores_tiny_noise():
    img = _white()
    cv2.circle(img, (50, 50), 2, (0, 0, 200), -1)
    assert detect_by_background(img) == []


def test_yolo_detector_maps_coco_ids_and_ignores_others():
    fake_boxes = SimpleNamespace(
        xyxy=np.array([[10, 20, 50, 60], [5, 5, 9, 9]], float),
        cls=np.array([47.0, 0.0]), conf=np.array([0.9, 0.8]))
    fake_model = SimpleNamespace(predict=lambda *a, **k: [SimpleNamespace(boxes=fake_boxes)])
    boxes = YoloFruitDetector(fake_model)(_white())
    assert boxes == [Box(10, 20, 50, 60, "apple", 0.9)]
