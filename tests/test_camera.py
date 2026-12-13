import numpy as np
from types import SimpleNamespace

from fruitcam.camera import open_camera, read_frame


def test_read_frame_returns_none_when_capture_fails():
    assert read_frame(SimpleNamespace(read=lambda: (False, None))) is None


def test_read_frame_returns_frame():
    f = np.zeros((2, 2, 3), np.uint8)
    assert read_frame(SimpleNamespace(read=lambda: (True, f))) is f


def test_open_camera_returns_none_when_not_opened():
    released = []
    fake = SimpleNamespace(isOpened=lambda: False, release=lambda: released.append(1))
    assert open_camera(3, opener=lambda *a: fake) is None and released == [1]
