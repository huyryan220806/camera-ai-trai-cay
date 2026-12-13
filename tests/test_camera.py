import numpy as np
from types import SimpleNamespace

from fruitcam.camera import CameraManager, open_camera, read_frame, read_frame_tolerant


def test_read_frame_returns_none_when_capture_fails():
    assert read_frame(SimpleNamespace(read=lambda: (False, None))) is None


def test_read_frame_returns_frame():
    f = np.zeros((2, 2, 3), np.uint8)
    assert read_frame(SimpleNamespace(read=lambda: (True, f))) is f


def test_open_camera_returns_none_when_not_opened():
    released = []
    fake = SimpleNamespace(isOpened=lambda: False, release=lambda: released.append(1))
    assert open_camera(3, opener=lambda *a: fake) is None and released == [1]


def _reader(seq):
    it = iter(seq)
    calls = []
    def read():
        calls.append(1)
        return next(it)
    return SimpleNamespace(read=read), calls


def test_read_frame_tolerant_survives_a_few_dropped_frames():
    f = np.zeros((2, 2, 3), np.uint8)
    cap, _ = _reader([(False, None)] * 3 + [(True, f)])
    assert read_frame_tolerant(cap, max_failures=10) is f


def test_read_frame_tolerant_gives_up_after_max_failures():
    cap, calls = _reader([(False, None)] * 20)
    assert read_frame_tolerant(cap, max_failures=10) is None and len(calls) == 10


class FakeCap:
    def __init__(self, ok=True):
        self.ok, self.released = ok, False
    def isOpened(self):
        return self.ok
    def release(self):
        self.released = True


def test_camera_manager_reuses_open_camera_and_moves_ownership():
    opened = []
    m = CameraManager(opener=lambda *a: opened.append(FakeCap()) or opened[-1])
    a = m.acquire(0, "tab-a")
    b = m.acquire(0, "tab-b")
    assert a is b and len(opened) == 1
    assert m.is_owner("tab-b") and not m.is_owner("tab-a")


def test_camera_manager_switching_index_releases_old():
    opened = []
    m = CameraManager(opener=lambda *a: opened.append(FakeCap()) or opened[-1])
    m.acquire(0, "s")
    m.acquire(1, "s")
    assert opened[0].released and len(opened) == 2


def test_camera_manager_failed_open_returns_none():
    m = CameraManager(opener=lambda *a: FakeCap(ok=False))
    assert m.acquire(3, "s") is None and not m.is_owner("s")


def test_camera_manager_release_only_by_owner():
    cap = FakeCap()
    m = CameraManager(opener=lambda *a: cap)
    m.acquire(0, "a")
    m.acquire(0, "b")
    m.release("a")
    assert not cap.released
    m.release("b")
    assert cap.released and not m.is_owner("b")
