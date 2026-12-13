"""Train mô hình phân loại 6 lớp (táo/chuối/cam × tươi/hư) bằng Ultralytics YOLO-cls."""
import argparse
import shutil
from pathlib import Path


def train(data_root: Path, out_path: Path, model_name: str = "yolo11s-cls.pt",
          epochs: int = 30, imgsz: int = 224) -> Path:
    from ultralytics import YOLO

    model = YOLO(model_name)
    model.train(data=str(data_root), epochs=epochs, imgsz=imgsz)
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, out_path)
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train phân loại trái tươi/hư")
    ap.add_argument("--data", required=True, type=Path, help="thư mục có train/ và val/")
    ap.add_argument("--out", required=True, type=Path, help="nơi lưu fruit_cls.pt")
    ap.add_argument("--model", default="yolo11s-cls.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=224)
    a = ap.parse_args()
    print("Đã lưu:", train(a.data, a.out, a.model, a.epochs, a.imgsz))
