import numpy as np
from types import SimpleNamespace

import pytest

from fruitcam.classify import (FreshnessClassifier, Prediction, crop_with_padding,
                               load_classifier, parse_class_name, to_square)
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
    res = SimpleNamespace(names=names, probs=SimpleNamespace(top1=1, top1conf=0.87,
                                                             data=np.array([0.13, 0.87])))
    model = SimpleNamespace(predict=lambda *a, **k: [res])
    assert FreshnessClassifier(model).predict([np.zeros((10, 10, 3), np.uint8)]) == \
        [Prediction("apple", "rotten", 0.87)]


def test_classifier_empty_input_skips_model():
    model = SimpleNamespace(predict=lambda *a, **k: 1 / 0)
    assert FreshnessClassifier(model).predict([]) == []


def test_load_classifier_missing_file_returns_none(tmp_path):
    assert load_classifier(tmp_path / "nope.pt") is None


def test_classifier_state_confidence_sums_over_fruits():
    # quả nhũn: táo hư 0.30 / cam hư 0.60 → vẫn chắc chắn là HƯ (0.90), không bị chia nhỏ
    names = dict(enumerate(["apple_fresh", "apple_rotten", "banana_fresh",
                            "banana_rotten", "orange_fresh", "orange_rotten"]))
    probs = np.array([0.05, 0.30, 0.0, 0.0, 0.05, 0.60])
    res = SimpleNamespace(names=names, probs=SimpleNamespace(top1=5, top1conf=0.60, data=probs))
    model = SimpleNamespace(predict=lambda *a, **k: [res])
    [p] = FreshnessClassifier(model).predict([np.zeros((10, 10, 3), np.uint8)])
    assert (p.fruit, p.state) == ("orange", "rotten") and p.conf == pytest.approx(0.90)


def test_to_square_keeps_whole_elongated_fruit():
    img = np.full((10, 30, 3), 7, np.uint8)
    sq = to_square(img)
    assert sq.shape == (30, 30, 3)
    assert (sq[10:20] == 7).all() and not (sq[:10] == 7).any()


def test_classifier_feeds_square_crops_to_model():
    seen = []
    res = SimpleNamespace(names={0: "apple_fresh", 1: "apple_rotten"},
                          probs=SimpleNamespace(top1=0, top1conf=0.9, data=np.array([0.9, 0.1])))
    model = SimpleNamespace(predict=lambda crops, **k: seen.extend(c.shape for c in crops) or [res])
    FreshnessClassifier(model).predict([np.zeros((10, 40, 3), np.uint8)])
    assert seen == [(40, 40, 3)]


def test_load_classifier_corrupt_file_raises_value_error(tmp_path):
    bad = tmp_path / "fruit_cls.pt"
    bad.write_bytes(b"not a model")
    with pytest.raises(ValueError):
        load_classifier(bad)
