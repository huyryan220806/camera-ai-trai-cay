import numpy as np
from types import SimpleNamespace

from fruitcam.classify import (FreshnessClassifier, Prediction, crop_with_padding,
                               load_classifier, parse_class_name)
from fruitcam.detect import Box


def test_parse_class_name():
    assert parse_class_name("banana_rotten") == ("banana", "rotten")


def test_crop_with_padding_clamps_at_edges():
    frame = np.zeros((100, 200, 3), np.uint8)
    crop = crop_with_padding(frame, Box(0, 0, 50, 40, None, None), 0.2)
    assert crop.shape == (48, 60, 3)   # chỉ nới ra phía dưới/phải: 40+8, 50+10


def test_crop_with_padding_never_empty():
    frame = np.zeros((100, 200, 3), np.uint8)
    assert crop_with_padding(frame, Box(199, 99, 199, 99, None, None)).size > 0


def test_classifier_maps_top1_to_prediction():
    names = {0: "apple_fresh", 1: "apple_rotten"}
    res = SimpleNamespace(names=names, probs=SimpleNamespace(top1=1, top1conf=0.87))
    model = SimpleNamespace(predict=lambda *a, **k: [res])
    assert FreshnessClassifier(model).predict([np.zeros((10, 10, 3), np.uint8)]) == \
        [Prediction("apple", "rotten", 0.87)]


def test_classifier_empty_input_skips_model():
    model = SimpleNamespace(predict=lambda *a, **k: 1 / 0)
    assert FreshnessClassifier(model).predict([]) == []


def test_load_classifier_missing_file_returns_none(tmp_path):
    assert load_classifier(tmp_path / "nope.pt") is None
