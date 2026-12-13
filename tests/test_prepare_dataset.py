import cv2
import numpy as np
import pytest

from training.prepare_dataset import prepare


def _img(p):
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), np.zeros((8, 8, 3), np.uint8))


def test_prepare_finds_nested_kaggle_layout(tmp_path):
    k = tmp_path / "zip" / "dataset" / "dataset"
    _img(k / "train" / "freshapples" / "a.png")
    _img(k / "test" / "rottenbanana" / "b.png")
    counts = prepare(tmp_path / "zip", None, tmp_path / "out")
    assert counts["train"]["apple_fresh"] == 1 and counts["val"]["banana_rotten"] == 1
    assert (tmp_path / "out" / "train" / "apple_fresh").is_dir()


def test_prepare_repeats_webcam_train_images(tmp_path):
    _img(tmp_path / "k" / "train" / "freshoranges" / "x.png")
    for i in range(10):
        _img(tmp_path / "w" / "orange_fresh" / f"{i}.jpg")
    counts = prepare(tmp_path / "k", tmp_path / "w", tmp_path / "out",
                     webcam_repeat=5, webcam_val_ratio=0.2)
    assert counts["train"]["orange_fresh"] == 1 + 8 * 5
    assert counts["val"]["orange_fresh"] == 2


def test_prepare_raises_when_no_kaggle_dirs(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        prepare(tmp_path / "empty", None, tmp_path / "out")


def test_prepare_rerun_drops_images_deleted_from_source(tmp_path):
    _img(tmp_path / "k" / "train" / "freshoranges" / "x.png")
    for i in range(10):
        _img(tmp_path / "w" / "orange_fresh" / f"{i}.jpg")
    prepare(tmp_path / "k", tmp_path / "w", tmp_path / "out")
    for i in range(5):
        (tmp_path / "w" / "orange_fresh" / f"{i}.jpg").unlink()
    counts = prepare(tmp_path / "k", tmp_path / "w", tmp_path / "out", webcam_repeat=5)
    on_disk = len(list((tmp_path / "out" / "train" / "orange_fresh").iterdir()))
    assert counts["train"]["orange_fresh"] == on_disk == 1 + 4 * 5
