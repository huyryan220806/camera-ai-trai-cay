"""Tải sẵn mô hình tìm trái (YOLO11n COCO) vào models/ để app chạy offline."""
from fruitcam.config import DETECTOR_WEIGHTS


def main() -> None:
    from ultralytics import YOLO

    DETECTOR_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    YOLO(str(DETECTOR_WEIGHTS))  # ultralytics tự tải về đúng đường dẫn nếu chưa có
    print("Đã có:", DETECTOR_WEIGHTS, DETECTOR_WEIGHTS.exists())


if __name__ == "__main__":
    main()
