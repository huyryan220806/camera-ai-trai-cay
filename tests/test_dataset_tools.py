import numpy as np
import pytest

from fruitcam.dataset_tools import save_crops
from fruitcam.detect import Box


def test_save_crops_writes_one_file_per_box(tmp_path):
    frame = np.full((100, 100, 3), 128, np.uint8)
    paths = save_crops(frame, [Box(0, 0, 40, 40, None, None), Box(50, 50, 90, 90, None, None)],
                       "apple_rotten", tmp_path)
    assert len(paths) == 2
    assert all(p.parent == tmp_path / "apple_rotten" and p.exists() for p in paths)


def test_save_crops_rejects_unknown_class(tmp_path):
    with pytest.raises(ValueError):
        save_crops(np.zeros((10, 10, 3), np.uint8), [], "kiwi_fresh", tmp_path)
