from pathlib import Path

import numpy as np

from fruitcam.classify import Prediction
from fruitcam.detect import Box
from fruitcam.pipeline import (Result, count_results, decide_status, draw_results,
                               format_label, process_frame)

B = Box(10, 10, 60, 60, "apple", 0.9)


def test_decide_status():
    assert decide_status(None, 0.6) == "unsure"
    assert decide_status(Prediction("apple", "rotten", 0.5), 0.6) == "unsure"
    assert decide_status(Prediction("apple", "rotten", 0.9), 0.6) == "rotten"


class FakeCls:
    def predict(self, crops):
        return [Prediction("orange", "fresh", 0.95) for _ in crops]


def test_process_frame_classifier_wins_on_fruit_name():
    r = process_frame(np.zeros((100, 100, 3), np.uint8), lambda f: [B], FakeCls(), 0.6)
    assert r == [Result(B, "orange", "fresh", 0.95)]


def test_process_frame_without_classifier_marks_unsure():
    r = process_frame(np.zeros((100, 100, 3), np.uint8), lambda f: [B], None, 0.6)
    assert r == [Result(B, "apple", "unsure", None)]


def test_count_results_empty_has_all_keys():
    assert count_results([]) == {"total": 0, "fresh": 0, "rotten": 0, "unsure": 0}


def test_format_label():
    assert format_label(Result(B, "apple", "fresh", 0.92)) == "Táo · Tươi 92%"
    assert format_label(Result(B, None, "unsure", None)) == "Trái cây · Chưa chắc"


def test_draw_results_vietnamese_label_changes_pixels():
    frame = np.zeros((120, 160, 3), np.uint8)
    out = draw_results(frame, [Result(B, "banana", "rotten", 0.88)])
    assert out.shape == frame.shape and out.any() and not frame.any()
    assert (out[60, 30] == (0, 0, 255)).all()   # cạnh dưới của box màu đỏ


def test_draw_results_missing_font_falls_back():
    out = draw_results(np.zeros((120, 160, 3), np.uint8),
                       [Result(B, "banana", "rotten", 0.88)], Path("Z:/no_font.ttf"))
    assert out.any()


def test_draw_results_label_shifted_left_to_stay_inside_frame():
    frame = np.full((240, 420, 3), 230, np.uint8)
    box = Box(300, 80, 410, 220, None, None)
    out = draw_results(frame, [Result(box, None, "unsure", None)])
    # nhãn "Trái cây · Chưa chắc" rộng hơn 110px → phải dời sang trái, nền vàng phủ tới x=270
    assert (out[53, 270] == (0, 215, 255)).all()  # hàng đệm phía trên chữ


class UnsureCls:
    def predict(self, crops):
        return [Prediction("orange", "rotten", 0.4) for _ in crops]


def test_process_frame_unsure_keeps_detector_fruit_name():
    r = process_frame(np.zeros((100, 100, 3), np.uint8), lambda f: [B], UnsureCls(), 0.6)
    assert r == [Result(B, "apple", "unsure", 0.4)]
