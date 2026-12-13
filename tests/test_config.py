from fruitcam import config as c


def test_class_names_cover_all_fruits_and_states():
    assert c.CLASS_NAMES == ["apple_fresh", "apple_rotten", "banana_fresh",
                             "banana_rotten", "orange_fresh", "orange_rotten"]
    assert set(c.COCO_FRUIT_IDS.values()) == set(c.FRUIT_VI) == {"apple", "banana", "orange"}


def test_every_status_has_label_and_color():
    assert set(c.STATUS_VI) == set(c.STATUS_COLORS) == {"fresh", "rotten", "unsure"}
    assert c.STATUS_COLORS["rotten"] == (0, 0, 255)
