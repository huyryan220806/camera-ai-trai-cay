"""Hằng số dùng chung cho toàn bộ dự án."""
from pathlib import Path

CLASS_NAMES: list[str] = ["apple_fresh", "apple_rotten", "banana_fresh",
                          "banana_rotten", "orange_fresh", "orange_rotten"]

# id lớp trong bộ COCO mà YOLO có sẵn nhận ra
COCO_FRUIT_IDS: dict[int, str] = {46: "banana", 47: "apple", 49: "orange"}

FRUIT_VI: dict[str, str] = {"apple": "Táo", "banana": "Chuối", "orange": "Cam"}
UNKNOWN_FRUIT_VI = "Trái cây"
STATUS_VI: dict[str, str] = {"fresh": "Tươi", "rotten": "Hư", "unsure": "Chưa chắc"}

# màu BGR (OpenCV)
STATUS_COLORS: dict[str, tuple[int, int, int]] = {
    "fresh": (0, 200, 0),
    "rotten": (0, 0, 255),
    "unsure": (0, 215, 255),
}

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DETECTOR_WEIGHTS = MODELS_DIR / "yolo11n.pt"
CLASSIFIER_WEIGHTS = MODELS_DIR / "fruit_cls.pt"
WEBCAM_DATA_DIR = ROOT / "data" / "webcam"
FONT_PATH = Path("C:/Windows/Fonts/arial.ttf")

DEFAULT_CONF_THRESHOLD = 0.6
DEFAULT_DET_CONF = 0.25
CROP_PAD_RATIO = 0.1
CLS_IMGSZ = 224
