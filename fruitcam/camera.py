"""Mở và đọc webcam USB."""
import sys
import threading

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


def read_frame_tolerant(cap, max_failures: int = 10) -> np.ndarray | None:
    """Webcam cũ hay rớt vài khung hình: thử lại, chỉ trả None khi hỏng liên tiếp max_failures lần."""
    for _ in range(max_failures):
        frame = read_frame(cap)
        if frame is not None:
            return frame
    return None


class CameraManager:
    """Giữ MỘT webcam cho cả server Streamlit (mọi tab dùng chung).

    Tab nào bấm Bật sau cùng thì làm chủ camera; vòng lặp của tab cũ thấy mình không còn là
    chủ thì tự dừng — tránh hai tab tranh nhau mở cùng một webcam.
    """

    def __init__(self, opener=cv2.VideoCapture):
        self._opener = opener
        self._lock = threading.Lock()
        self._cap = None
        self._index: int | None = None
        self._owner: str | None = None

    def acquire(self, index: int, owner: str):
        with self._lock:
            if self._cap is None or self._index != index:
                self._release_locked()
                self._cap = open_camera(index, self._opener)
                self._index = index if self._cap is not None else None
            self._owner = owner if self._cap is not None else None
            return self._cap

    def is_owner(self, owner: str) -> bool:
        with self._lock:
            return self._cap is not None and self._owner == owner

    def release(self, owner: str) -> None:
        with self._lock:
            if self._owner == owner:
                self._release_locked()

    def _release_locked(self) -> None:
        if self._cap is not None:
            self._cap.release()
        self._cap, self._index, self._owner = None, None, None
