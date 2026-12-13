"""Mở và đọc webcam USB."""
import sys

import cv2
import numpy as np


def open_camera(index: int, opener=cv2.VideoCapture):
    """Trả về VideoCapture đã mở, hoặc None nếu không mở được."""
    cap = opener(index, cv2.CAP_DSHOW) if sys.platform == "win32" else opener(index)
    if not cap.isOpened():
        cap.release()
        return None
    return cap


def read_frame(cap) -> np.ndarray | None:
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    return frame
