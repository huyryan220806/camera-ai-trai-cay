# Camera AI phân loại trái cây tươi / hư — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ứng dụng Streamlit chạy local, đọc webcam USB cũ, khoanh từng trái táo/chuối/cam theo thời gian thực với khung xanh (tươi) / đỏ (hư) / vàng (chưa chắc).

**Architecture:** Hai bước. Bước 1 tìm trái bằng YOLO COCO có sẵn (lớp apple/banana/orange) hoặc tách nền trơn bằng OpenCV (dự phòng). Bước 2 cắt từng trái và phân loại 6 lớp bằng YOLO-cls train trên Colab (Kaggle + ảnh webcam tự chụp). Toàn bộ logic nằm trong package `fruitcam/` có test; `app.py` chỉ là giao diện.

**Tech Stack:** Python 3.12, ultralytics (YOLO11n detector + YOLO11s-cls classifier), opencv-python, Pillow, numpy, streamlit, pytest. Train trên Google Colab Pro (GPU L4).

**Spec:** `docs/superpowers/specs/2026-12-14-camera-ai-trai-cay-design.md`

## Global Constraints

- Hạn: trình bày 17/12/2026; app phải chạy được để tập demo ngày 16/12.
- Chạy **offline** khi demo: mọi trọng số (`yolo11n.pt`, `models/fruit_cls.pt`) nằm sẵn trong `models/`.
- Mục tiêu ≥ 10 FPS trên CPU laptop (không GPU).
- Chỉ 3 loại trái: táo, chuối, cam. 6 lớp phân loại, tên lớp đúng thứ tự:
  `["apple_fresh", "apple_rotten", "banana_fresh", "banana_rotten", "orange_fresh", "orange_rotten"]`.
- COCO class id: `banana=46`, `apple=47`, `orange=49`.
- Màu box (BGR): tươi `(0, 200, 0)`, hư `(0, 0, 255)`, chưa chắc `(0, 215, 255)`.
- Mọi chữ hiển thị cho người dùng bằng **tiếng Việt có dấu**: `Táo`, `Chuối`, `Cam`, `Trái cây` (khi không biết loại); `Tươi`, `Hư`, `Chưa chắc`.
- Nhãn trên box có dạng `"{Tên trái} · {Trạng thái} {conf:.0%}"`, ví dụ `Táo · Tươi 92%`; khi không có độ tin cậy: `Chuối · Chưa chắc`.
- Khi detector và classifier bất đồng về loại trái → lấy theo classifier.
- Không bịa số liệu môi trường trong app.
- Môi trường: `.venv` Python 3.12 trong thư mục dự án; chạy test bằng `.venv/Scripts/python -m pytest`.

## Review Focus

1. **Webcam cũ không mở được hoặc rớt giữa chừng** → app hiện lỗi tiếng Việt, dừng vòng lặp, không văng traceback. (Task 5: `test_read_frame_returns_none_when_capture_fails`, `test_open_camera_returns_none_when_not_opened`)
2. **Chữ tiếng Việt có dấu trên box** — `cv2.putText` không vẽ được dấu → vẽ chữ bằng Pillow; nếu không tìm thấy font thì bỏ dấu và vẽ bằng cv2, không crash. (Task 4: `test_draw_results_vietnamese_label_changes_pixels`, `test_draw_results_missing_font_falls_back`)
3. **Chưa có `models/fruit_cls.pt`** (ngày 14 classifier chưa train xong) → app vẫn chạy, box vàng `Chưa chắc` với tên trái từ detector. (Task 4: `test_process_frame_without_classifier_marks_unsure`)
4. **Trái nằm sát mép hình / box rất nhỏ** → cắt ảnh không bao giờ ra mảng rỗng. (Task 3: `test_crop_with_padding_clamps_at_edges`, `test_crop_with_padding_never_empty`)
5. **Zip Kaggle giải nén ra cấu trúc lồng nhau khác mong đợi** (vd. `dataset/dataset/train/...`) → script chuẩn bị dữ liệu tự tìm thư mục; không tìm thấy thì báo lỗi rõ ràng. (Task 6: `test_prepare_finds_nested_kaggle_layout`, `test_prepare_raises_when_no_kaggle_dirs`)

---

## File Structure

```
project/
  requirements.txt
  .gitignore                  # .venv/, data/, models/*.pt, __pycache__/, runs/
  fruitcam/
    __init__.py
    config.py                 # hằng số: lớp, màu, nhãn tiếng Việt, đường dẫn, ngưỡng mặc định
    detect.py                 # Box, detect_by_background, YoloFruitDetector
    classify.py               # Prediction, parse_class_name, crop_with_padding, FreshnessClassifier
    pipeline.py               # Result, decide_status, process_frame, count_results, format_label, draw_results
    camera.py                 # open_camera, read_frame
    dataset_tools.py          # save_crops (nút chụp dữ liệu trong app)
  training/
    prepare_dataset.py        # gộp Kaggle + ảnh webcam thành thư mục train/val cho YOLO-cls
    train.py                  # train(data_root, epochs, imgsz, out_path)
    colab_train.ipynb         # notebook chạy trên Colab
  app.py                      # Streamlit
  tests/
    test_config.py  test_detect.py  test_classify.py  test_pipeline.py
    test_camera.py  test_dataset_tools.py  test_prepare_dataset.py
  models/                     # yolo11n.pt, fruit_cls.pt (không commit)
  data/webcam/<6 lớp>/        # ảnh tự chụp (không commit)
  README.md                   # hướng dẫn chạy, tiếng Việt
```

---

### Task 1: Khởi tạo dự án + config

**Files:**
- Create: `requirements.txt`, `.gitignore`, `fruitcam/__init__.py`, `fruitcam/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces (`fruitcam/config.py`):
  - `CLASS_NAMES: list[str]` (6 lớp, thứ tự ở Global Constraints)
  - `COCO_FRUIT_IDS: dict[int, str] = {46: "banana", 47: "apple", 49: "orange"}`
  - `FRUIT_VI: dict[str, str] = {"apple": "Táo", "banana": "Chuối", "orange": "Cam"}`; `UNKNOWN_FRUIT_VI = "Trái cây"`
  - `STATUS_VI: dict[str, str] = {"fresh": "Tươi", "rotten": "Hư", "unsure": "Chưa chắc"}`
  - `STATUS_COLORS: dict[str, tuple[int, int, int]]` (BGR, giá trị ở Global Constraints)
  - `ROOT: Path` (thư mục dự án), `MODELS_DIR = ROOT / "models"`, `DETECTOR_WEIGHTS = MODELS_DIR / "yolo11n.pt"`, `CLASSIFIER_WEIGHTS = MODELS_DIR / "fruit_cls.pt"`, `WEBCAM_DATA_DIR = ROOT / "data" / "webcam"`
  - `FONT_PATH = Path("C:/Windows/Fonts/arial.ttf")`
  - `DEFAULT_CONF_THRESHOLD = 0.6`, `DEFAULT_DET_CONF = 0.25`, `CROP_PAD_RATIO = 0.1`, `CLS_IMGSZ = 224`

- [ ] **Step 1:** `git init`; tạo `.venv` bằng `py -3.12 -m venv .venv`; `requirements.txt`: `ultralytics`, `opencv-python`, `pillow`, `numpy`, `streamlit`, `pytest`; cài: `.venv/Scripts/python -m pip install -r requirements.txt`. Expected: cài xong không lỗi.
- [ ] **Step 2: Write the failing test** `tests/test_config.py`

```python
from fruitcam import config as c

def test_class_names_cover_all_fruits_and_states():
    assert c.CLASS_NAMES == ["apple_fresh", "apple_rotten", "banana_fresh",
                             "banana_rotten", "orange_fresh", "orange_rotten"]
    assert set(c.COCO_FRUIT_IDS.values()) == set(c.FRUIT_VI) == {"apple", "banana", "orange"}

def test_every_status_has_label_and_color():
    assert set(c.STATUS_VI) == set(c.STATUS_COLORS) == {"fresh", "rotten", "unsure"}
    assert c.STATUS_COLORS["rotten"] == (0, 0, 255)
```

- [ ] **Step 3:** Run `.venv/Scripts/python -m pytest tests/test_config.py -v` → FAIL (module not found).
- [ ] **Step 4:** Implement `fruitcam/config.py` theo Interfaces.
- [ ] **Step 5:** Run lại → PASS.
- [ ] **Step 6:** Commit `"init project, config"`.

---

### Task 2: Bước 1 — tìm trái (nền trơn + YOLO)

**Files:**
- Create: `fruitcam/detect.py`
- Test: `tests/test_detect.py`

**Interfaces:**
- Consumes: `config.COCO_FRUIT_IDS`, `config.DEFAULT_DET_CONF`
- Produces:
  - `@dataclass(frozen=True) class Box: x1: int; y1: int; x2: int; y2: int; fruit: str | None; det_conf: float | None`
  - `detect_by_background(frame: np.ndarray, min_area_ratio: float = 0.005, max_area_ratio: float = 0.5) -> list[Box]` (fruit=None, det_conf=None)
  - `class YoloFruitDetector: __init__(self, model, conf: float = DEFAULT_DET_CONF)`; `__call__(self, frame: np.ndarray) -> list[Box]`
  - `load_yolo_detector(weights: Path) -> YoloFruitDetector`
  - Kiểu chung cho mọi detector: `Detector = Callable[[np.ndarray], list[Box]]`

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np, cv2
from types import SimpleNamespace
from fruitcam.detect import Box, detect_by_background, YoloFruitDetector

def _white(h=240, w=320):
    return np.full((h, w, 3), 235, np.uint8)

def test_background_finds_colored_and_dark_fruit():
    img = _white()
    cv2.circle(img, (80, 120), 30, (0, 0, 200), -1)    # trái đỏ (tươi)
    cv2.circle(img, (230, 120), 30, (30, 30, 40), -1)  # trái đen (hư)
    boxes = detect_by_background(img)
    assert len(boxes) == 2
    assert all(b.fruit is None for b in boxes)

def test_background_empty_frame_returns_nothing():
    assert detect_by_background(_white()) == []

def test_background_ignores_tiny_noise():
    img = _white(); cv2.circle(img, (50, 50), 2, (0, 0, 200), -1)
    assert detect_by_background(img) == []

def test_yolo_detector_maps_coco_ids_and_ignores_others():
    fake_boxes = SimpleNamespace(
        xyxy=np.array([[10, 20, 50, 60], [5, 5, 9, 9]], float),
        cls=np.array([47.0, 0.0]), conf=np.array([0.9, 0.8]))
    fake_model = SimpleNamespace(predict=lambda *a, **k: [SimpleNamespace(boxes=fake_boxes)])
    boxes = YoloFruitDetector(fake_model)(_white())
    assert boxes == [Box(10, 20, 50, 60, "apple", 0.9)]
```

- [ ] **Step 2:** Run `pytest tests/test_detect.py -v` → FAIL.
- [ ] **Step 3: Implement `detect_by_background`.** Cách làm: HSV; mask = Otsu trên kênh S **OR** (V < 80) để bắt cả trái thâm đen ít bão hòa; morphology open rồi close (kernel 5×5); `findContours` ngoài cùng; giữ contour có diện tích trong `[min_area_ratio, max_area_ratio] × diện tích ảnh`; trả bounding rect. Lưu ý: ảnh nền trắng trơn, Otsu trên S sẽ tách nhiễu → chỉ áp Otsu khi ngưỡng Otsu ≥ 40, ngược lại dùng ngưỡng cố định 60.
- [ ] **Step 4: Implement `YoloFruitDetector`.** Gọi `self.model.predict(frame, classes=list(COCO_FRUIT_IDS), conf=self.conf, verbose=False)`; với mỗi box có `int(cls) in COCO_FRUIT_IDS` → `Box` (tọa độ `int`, `det_conf` `float`). Dùng `np.asarray(...)` trên `.xyxy/.cls/.conf` để chạy được cả với tensor thật (gọi `.cpu().numpy()` nếu có). `load_yolo_detector` = `YoloFruitDetector(ultralytics.YOLO(str(weights)))`.
- [ ] **Step 5:** Run → PASS.
- [ ] **Step 6:** Commit `"detectors: background + yolo"`.

---

### Task 3: Bước 2 — phân loại tươi/hư

**Files:**
- Create: `fruitcam/classify.py`
- Test: `tests/test_classify.py`

**Interfaces:**
- Consumes: `detect.Box`, `config.CROP_PAD_RATIO`, `config.CLS_IMGSZ`
- Produces:
  - `@dataclass(frozen=True) class Prediction: fruit: str; state: str; conf: float` (`state ∈ {"fresh","rotten"}`)
  - `parse_class_name(name: str) -> tuple[str, str]` — `"banana_rotten" → ("banana", "rotten")`
  - `crop_with_padding(frame: np.ndarray, box: Box, pad_ratio: float = CROP_PAD_RATIO) -> np.ndarray`
  - `class FreshnessClassifier: __init__(self, model)`; `predict(self, crops: list[np.ndarray]) -> list[Prediction]`
  - `load_classifier(weights: Path) -> FreshnessClassifier | None` — trả `None` nếu file không tồn tại

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
from types import SimpleNamespace
from fruitcam.detect import Box
from fruitcam.classify import (Prediction, parse_class_name, crop_with_padding,
                               FreshnessClassifier, load_classifier)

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
```

- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3: Implement.** Padding = `pad_ratio × (w, h)` mỗi phía, kẹp vào biên ảnh; nếu sau kẹp vùng rỗng thì nới tối thiểu 1 px. `predict` gọi `model.predict(crops, imgsz=CLS_IMGSZ, verbose=False)` **một lần cho cả list** (batch, giữ FPS), `float(top1conf)`. `load_classifier` dùng `ultralytics.YOLO`.
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit `"freshness classifier"`.

---

### Task 4: Pipeline — ghép, quyết định, đếm, vẽ

**Files:**
- Create: `fruitcam/pipeline.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `detect.Box`, `Detector`; `classify.Prediction`, `FreshnessClassifier`, `crop_with_padding`; `config.*`
- Produces:
  - `@dataclass(frozen=True) class Result: box: Box; fruit: str | None; status: str; conf: float | None` (`status ∈ {"fresh","rotten","unsure"}`)
  - `decide_status(pred: Prediction | None, threshold: float) -> str` — `None` hoặc `conf < threshold` → `"unsure"`, ngược lại `pred.state`
  - `process_frame(frame, detector: Detector, classifier: FreshnessClassifier | None, threshold: float) -> list[Result]` — `fruit` = `pred.fruit` nếu có, không thì `box.fruit`; `conf` = `pred.conf` hoặc `None`
  - `count_results(results: list[Result]) -> dict[str, int]` — luôn có đủ khóa `{"total","fresh","rotten","unsure"}`
  - `format_label(result: Result) -> str` — theo định dạng ở Global Constraints
  - `draw_results(frame: np.ndarray, results: list[Result], font_path: Path = FONT_PATH) -> np.ndarray` — trả ảnh mới, không sửa ảnh gốc

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
from pathlib import Path
from fruitcam.detect import Box
from fruitcam.classify import Prediction
from fruitcam.pipeline import (Result, decide_status, process_frame,
                               count_results, format_label, draw_results)

B = Box(10, 10, 60, 60, "apple", 0.9)

def test_decide_status():
    assert decide_status(None, 0.6) == "unsure"
    assert decide_status(Prediction("apple", "rotten", 0.5), 0.6) == "unsure"
    assert decide_status(Prediction("apple", "rotten", 0.9), 0.6) == "rotten"

class FakeCls:
    def predict(self, crops): return [Prediction("orange", "fresh", 0.95) for _ in crops]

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
```

- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3: Implement.** `process_frame`: detector → crop từng box → classifier một lần cho cả list (bỏ qua nếu `None` hoặc không có box). `draw_results`: `frame.copy()`, vẽ rectangle bằng cv2 (độ dày 3) theo `STATUS_COLORS`; nhãn: nền đặc cùng màu phía trên box (hoặc trong box nếu sát mép trên), chữ trắng; chữ vẽ bằng `PIL.ImageFont.truetype(font_path, 18)` (cache font bằng `functools.lru_cache`); nếu `OSError` khi load font → bỏ dấu bằng `unicodedata.normalize("NFKD")` + thay `đ/Đ`, vẽ bằng `cv2.putText`.
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit `"pipeline: decide, count, draw"`.

---

### Task 5: Webcam + nút chụp dữ liệu

**Files:**
- Create: `fruitcam/camera.py`, `fruitcam/dataset_tools.py`
- Test: `tests/test_camera.py`, `tests/test_dataset_tools.py`

**Interfaces:**
- Consumes: `detect.Box`, `classify.crop_with_padding`, `config.CLASS_NAMES`, `config.WEBCAM_DATA_DIR`
- Produces:
  - `open_camera(index: int, opener=cv2.VideoCapture) -> cv2.VideoCapture | None` — dùng backend `cv2.CAP_DSHOW` trên Windows; trả `None` nếu `not cap.isOpened()` (và `release()` nó)
  - `read_frame(cap) -> np.ndarray | None` — `None` khi `cap.read()` trả `ok=False` hoặc frame `None`
  - `save_crops(frame: np.ndarray, boxes: list[Box], class_name: str, out_root: Path = WEBCAM_DATA_DIR) -> list[Path]` — lưu JPG vào `out_root/class_name/`, tên file `YYYYmmdd_HHMMSS_ffffff_{i}.jpg`; `ValueError` nếu `class_name not in CLASS_NAMES`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_camera.py
import numpy as np
from types import SimpleNamespace
from fruitcam.camera import open_camera, read_frame

def test_read_frame_returns_none_when_capture_fails():
    assert read_frame(SimpleNamespace(read=lambda: (False, None))) is None

def test_read_frame_returns_frame():
    f = np.zeros((2, 2, 3), np.uint8)
    assert read_frame(SimpleNamespace(read=lambda: (True, f))) is f

def test_open_camera_returns_none_when_not_opened():
    released = []
    fake = SimpleNamespace(isOpened=lambda: False, release=lambda: released.append(1))
    assert open_camera(3, opener=lambda *a: fake) is None and released == [1]
```

```python
# tests/test_dataset_tools.py
import numpy as np, pytest
from fruitcam.detect import Box
from fruitcam.dataset_tools import save_crops

def test_save_crops_writes_one_file_per_box(tmp_path):
    frame = np.full((100, 100, 3), 128, np.uint8)
    paths = save_crops(frame, [Box(0, 0, 40, 40, None, None), Box(50, 50, 90, 90, None, None)],
                       "apple_rotten", tmp_path)
    assert len(paths) == 2 and all(p.parent == tmp_path / "apple_rotten" and p.exists() for p in paths)

def test_save_crops_rejects_unknown_class(tmp_path):
    with pytest.raises(ValueError):
        save_crops(np.zeros((10, 10, 3), np.uint8), [], "kiwi_fresh", tmp_path)
```

- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement theo Interfaces (`cv2.imwrite`, tạo thư mục nếu chưa có).
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit `"camera + data capture"`.

---

### Task 6: Chuẩn bị dữ liệu + train (Colab)

**Files:**
- Create: `training/__init__.py`, `training/prepare_dataset.py`, `training/train.py`, `training/colab_train.ipynb`
- Test: `tests/test_prepare_dataset.py`

**Interfaces:**
- Consumes: `config.CLASS_NAMES`
- Produces:
  - `KAGGLE_DIR_TO_CLASS: dict[str, str] = {"freshapples": "apple_fresh", "rottenapples": "apple_rotten", "freshbanana": "banana_fresh", "rottenbanana": "banana_rotten", "freshoranges": "orange_fresh", "rottenoranges": "orange_rotten"}`
  - `prepare(kaggle_root: Path, webcam_root: Path | None, out_root: Path, webcam_repeat: int = 5, webcam_val_ratio: float = 0.2, seed: int = 0) -> dict[str, dict[str, int]]` — tạo `out_root/{train,val}/<class>/`; Kaggle `train` → train, Kaggle `test` → val; ảnh webcam mỗi lớp chia ngẫu nhiên (seed), số ảnh val = `round(n × webcam_val_ratio)`, phần train được sao `webcam_repeat` lần (tên file có hậu tố `_r{k}`) để cân với hàng nghìn ảnh Kaggle; trả số ảnh theo `{split: {class: n}}`. `FileNotFoundError` (thông báo tiếng Việt, nêu `kaggle_root`) nếu không tìm thấy thư mục Kaggle nào.
  - `train(data_root: Path, out_path: Path, model_name: str = "yolo11s-cls.pt", epochs: int = 30, imgsz: int = 224) -> Path` — `YOLO(model_name).train(data=str(data_root), epochs=epochs, imgsz=imgsz)`, chép `best.pt` sang `out_path`, trả `out_path`.
  - CLI: `python -m training.prepare_dataset --kaggle ... --webcam ... --out ...`; `python -m training.train --data ... --out ...`

- [ ] **Step 1: Write the failing tests** (ảnh giả 8×8 tạo bằng `cv2.imwrite`)

```python
import cv2, numpy as np, pytest
from training.prepare_dataset import prepare

def _img(p): p.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(p), np.zeros((8, 8, 3), np.uint8))

def test_prepare_finds_nested_kaggle_layout(tmp_path):
    k = tmp_path / "zip" / "dataset" / "dataset"
    _img(k / "train" / "freshapples" / "a.png"); _img(k / "test" / "rottenbanana" / "b.png")
    counts = prepare(tmp_path / "zip", None, tmp_path / "out")
    assert counts["train"]["apple_fresh"] == 1 and counts["val"]["banana_rotten"] == 1
    assert (tmp_path / "out" / "train" / "apple_fresh").is_dir()

def test_prepare_repeats_webcam_train_images(tmp_path):
    _img(tmp_path / "k" / "train" / "freshoranges" / "x.png")
    for i in range(10): _img(tmp_path / "w" / "orange_fresh" / f"{i}.jpg")
    counts = prepare(tmp_path / "k", tmp_path / "w", tmp_path / "out", webcam_repeat=5, webcam_val_ratio=0.2)
    assert counts["train"]["orange_fresh"] == 1 + 8 * 5
    assert counts["val"]["orange_fresh"] == 2

def test_prepare_raises_when_no_kaggle_dirs(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        prepare(tmp_path / "empty", None, tmp_path / "out")
```

- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3: Implement `prepare`.** Tìm bằng `rglob`: thư mục có tên trong `KAGGLE_DIR_TO_CLASS` và cha tên `train`/`test`; nếu một lớp xuất hiện nhiều lần (zip lồng nhau có bản trùng) chỉ lấy bản đầu tiên theo thứ tự sort. Mọi lớp trong `CLASS_NAMES` đều có thư mục ở cả train và val (kể cả rỗng). Ảnh chép bằng `shutil.copy2`; đuôi ảnh chấp nhận `.jpg .jpeg .png`.
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5: Implement `train` + `colab_train.ipynb`.** Notebook gồm các ô theo thứ tự, mỗi ô có chú thích tiếng Việt:
  1. Chọn runtime GPU **L4** (nhắc trong markdown), `!pip install ultralytics kaggle`, mount Google Drive.
  2. Code dự án lấy từ Drive: `PROJECT = "/content/drive/MyDrive/fruitcam"` (nhóm chép thư mục `fruitcam/`, `training/`, `data/webcam/` lên đó); `sys.path.insert(0, PROJECT)`.
  3. Lấy dữ liệu Kaggle — **Cách 1**: `files.upload()` file `kaggle.json` → `~/.kaggle/kaggle.json` (chmod 600) → `!kaggle datasets download -d sriramr/fruits-fresh-and-rotten-for-classification -p /content/kaggle --unzip`. **Cách 2**: unzip file zip đã tải tay ở `PROJECT/fruits-fresh-and-rotten-for-classification.zip` vào `/content/kaggle`.
  4. `prepare(Path("/content/kaggle"), Path(PROJECT)/"data/webcam", Path("/content/cls_data"))`, in số ảnh.
  5. `train(Path("/content/cls_data"), Path(PROJECT)/"models/fruit_cls.pt")`; in top-1 accuracy trên val.
  6. Markdown: tải `models/fruit_cls.pt` từ Drive về thư mục `models/` trên laptop.
- [ ] **Step 6:** Kiểm tra notebook là JSON hợp lệ: `.venv/Scripts/python -c "import json;json.load(open('training/colab_train.ipynb',encoding='utf-8'))"` → không lỗi.
- [ ] **Step 7:** Commit `"training: dataset prep + colab notebook"`.

---

### Task 7: Giao diện Streamlit

**Files:**
- Create: `app.py`

**Interfaces:**
- Consumes: `camera.open_camera/read_frame`, `detect.load_yolo_detector/detect_by_background`, `classify.load_classifier`, `pipeline.process_frame/count_results/draw_results`, `dataset_tools.save_crops`, `config.*`

Quy tắc hành vi (không có unit test; kiểm bằng tay ở Step 2):
- `st.set_page_config(layout="wide", page_title="Camera AI kiểm tra trái cây")`. Tiêu đề + một dòng giới thiệu.
- Model load bằng `@st.cache_resource`. Thiếu `fruit_cls.pt` → `st.warning("Chưa có mô hình phân loại (models/fruit_cls.pt) — đang chạy chế độ chỉ tìm trái.")`. Thiếu `yolo11n.pt` → chỉ cho chọn chế độ Nền trơn, kèm warning.
- **Sidebar:** `number_input` số webcam (0–5, mặc định 0); `radio` chế độ `["YOLO", "Nền trơn"]`; `slider` ngưỡng tin cậy 0.3–0.95 (mặc định `DEFAULT_CONF_THRESHOLD`); nút **Bật** / **Tắt** (lưu `st.session_state.running`); mục "Thu dữ liệu": `selectbox` lớp (`CLASS_NAMES`) + nút **Chụp lưu ảnh vào lớp này** → `save_crops(last_frame, [r.box for r in last_results], cls)`, `st.toast` số ảnh đã lưu.
- **Bố cục:** `st.columns([3, 1])`. Cột trái: `st.empty()` hiển thị video (BGR→RGB) + FPS nhỏ ở góc ảnh. Cột phải: `st.empty()` cho số "Trong khung: N trái", 🟢 Tươi / 🔴 Hư / 🟡 Chưa chắc của khung hình hiện tại; dòng "Tổng đã ghi nhận" (`st.session_state.tally`); nút **Ghi nhận lượt này** → cộng `last_counts` vào `tally`; nút nhỏ **Đặt lại**; khối thông điệp môi trường cố định:
  - "♻ Webcam cũ được tái sử dụng thành camera AI — bớt một món rác điện tử."
  - "🍽 Tách trái hư sớm giúp trái tươi không bị hỏng lây — giảm lãng phí thực phẩm."
- **Vòng lặp:** khi `running`: mở camera (cache theo index trong `session_state`; đổi index thì `release` cái cũ); `while running`: `read_frame` → `None` thì `st.error("Không đọc được webcam — kiểm tra dây cắm hoặc chọn số webcam khác.")`, release, `running=False`, thoát vòng; ngược lại `process_frame` → `draw_results` → cập nhật hai placeholder; lưu `last_frame`, `last_results`, `last_counts` vào `session_state` mỗi vòng (để nút bấm — vốn làm script chạy lại — đọc được kết quả mới nhất). Bấm **Tắt** → release camera.

- [ ] **Step 1:** Implement `app.py` theo quy tắc trên.
- [ ] **Step 2: Kiểm tra bằng tay** — `.venv/Scripts/streamlit run app.py`:
  - Không cắm webcam / chọn số webcam sai → hiện lỗi tiếng Việt, không traceback.
  - Có webcam, chưa có `fruit_cls.pt` → có warning; đưa trái vào → box vàng `Táo · Chưa chắc`.
  - Chế độ Nền trơn trên nền giấy trắng → khoanh được trái.
  - Bấm Ghi nhận / Đặt lại / Chụp lưu ảnh → số và file cập nhật đúng; video tự chạy tiếp.
  - FPS ≥ 10 hiển thị trên góc.
- [ ] **Step 3:** Chạy toàn bộ test: `.venv/Scripts/python -m pytest -v` → tất cả PASS.
- [ ] **Step 4:** Commit `"streamlit app"`.

---

### Task 8: Chạy offline + README + tập dượt

**Files:**
- Create: `README.md`

- [ ] **Step 1:** Tải trọng số detector về `models/`: `.venv/Scripts/python -c "from ultralytics import YOLO; import shutil; YOLO('yolo11n.pt'); shutil.move('yolo11n.pt','models/yolo11n.pt')"` → file `models/yolo11n.pt` tồn tại.
- [ ] **Step 2:** `README.md` (tiếng Việt): cài đặt (`py -3.12 -m venv .venv`, pip install), chạy app, quy trình thu dữ liệu (chọn lớp → chụp), quy trình train trên Colab (2 cách lấy dữ liệu Kaggle), chép `fruit_cls.pt` về `models/`, checklist trước giờ demo (đèn LED bật, nền trơn, webcam đúng số, ngắt Wi-Fi thử vẫn chạy).
- [ ] **Step 3: Kiểm tra offline:** ngắt mạng, chạy app, đưa trái vào → vẫn nhận diện.
- [ ] **Step 4: Tập dượt trong khung thật (ngày 16)** với trái thật dùng khi demo: ghi lại trái nào bị sai → chụp thêm ảnh cho lớp đó → train lại trên Colab → thay `fruit_cls.pt`. Đạt khi mọi trái demo được phân loại đúng (hoặc `Chưa chắc`, không sai ngược tươi↔hư).
- [ ] **Step 5:** Commit `"init project, config"`.

---

### Task 2: Bước 1 — tìm trái (nền trơn + YOLO)

**Files:**
- Create: `fruitcam/detect.py`
- Test: `tests/test_detect.py`

**Interfaces:**
- Consumes: `config.COCO_FRUIT_IDS`, `config.DEFAULT_DET_CONF`
- Produces:
  - `@dataclass(frozen=True) class Box: x1: int; y1: int; x2: int; y2: int; fruit: str | None; det_conf: float | None`
  - `detect_by_background(frame: np.ndarray, min_area_ratio: float = 0.005, max_area_ratio: float = 0.5) -> list[Box]` (fruit=None, det_conf=None)
  - `class YoloFruitDetector: __init__(self, model, conf: float = DEFAULT_DET_CONF)`; `__call__(self, frame: np.ndarray) -> list[Box]`
  - `load_yolo_detector(weights: Path) -> YoloFruitDetector`
  - Kiểu chung cho mọi detector: `Detector = Callable[[np.ndarray], list[Box]]`

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np, cv2
from types import SimpleNamespace
from fruitcam.detect import Box, detect_by_background, YoloFruitDetector

def _white(h=240, w=320):
    return np.full((h, w, 3), 235, np.uint8)

def test_background_finds_colored_and_dark_fruit():
    img = _white()
    cv2.circle(img, (80, 120), 30, (0, 0, 200), -1)    # trái đỏ (tươi)
    cv2.circle(img, (230, 120), 30, (30, 30, 40), -1)  # trái đen (hư)
    boxes = detect_by_background(img)
    assert len(boxes) == 2
    assert all(b.fruit is None for b in boxes)

def test_background_empty_frame_returns_nothing():
    assert detect_by_background(_white()) == []

def test_background_ignores_tiny_noise():
    img = _white(); cv2.circle(img, (50, 50), 2, (0, 0, 200), -1)
    assert detect_by_background(img) == []

def test_yolo_detector_maps_coco_ids_and_ignores_others():
    fake_boxes = SimpleNamespace(
        xyxy=np.array([[10, 20, 50, 60], [5, 5, 9, 9]], float),
        cls=np.array([47.0, 0.0]), conf=np.array([0.9, 0.8]))
    fake_model = SimpleNamespace(predict=lambda *a, **k: [SimpleNamespace(boxes=fake_boxes)])
    boxes = YoloFruitDetector(fake_model)(_white())
    assert boxes == [Box(10, 20, 50, 60, "apple", 0.9)]
```

- [ ] **Step 2:** Run `pytest tests/test_detect.py -v` → FAIL.
- [ ] **Step 3: Implement `detect_by_background`.** Cách làm: HSV; mask = Otsu trên kênh S **OR** (V < 80) để bắt cả trái thâm đen ít bão hòa; morphology open rồi close (kernel 5×5); `findContours` ngoài cùng; giữ contour có diện tích trong `[min_area_ratio, max_area_ratio] × diện tích ảnh`; trả bounding rect. Lưu ý: ảnh nền trắng trơn, Otsu trên S sẽ tách nhiễu → chỉ áp Otsu khi ngưỡng Otsu ≥ 40, ngược lại dùng ngưỡng cố định 60.
- [ ] **Step 4: Implement `YoloFruitDetector`.** Gọi `self.model.predict(frame, classes=list(COCO_FRUIT_IDS), conf=self.conf, verbose=False)`; với mỗi box có `int(cls) in COCO_FRUIT_IDS` → `Box` (tọa độ `int`, `det_conf` `float`). Dùng `np.asarray(...)` trên `.xyxy/.cls/.conf` để chạy được cả với tensor thật (gọi `.cpu().numpy()` nếu có). `load_yolo_detector` = `YoloFruitDetector(ultralytics.YOLO(str(weights)))`.
- [ ] **Step 5:** Run → PASS.
- [ ] **Step 6:** Commit `"detectors: background + yolo"`.

---

### Task 3: Bước 2 — phân loại tươi/hư

**Files:**
- Create: `fruitcam/classify.py`
- Test: `tests/test_classify.py`

**Interfaces:**
- Consumes: `detect.Box`, `config.CROP_PAD_RATIO`, `config.CLS_IMGSZ`
- Produces:
  - `@dataclass(frozen=True) class Prediction: fruit: str; state: str; conf: float` (`state ∈ {"fresh","rotten"}`)
  - `parse_class_name(name: str) -> tuple[str, str]` — `"banana_rotten" → ("banana", "rotten")`
  - `crop_with_padding(frame: np.ndarray, box: Box, pad_ratio: float = CROP_PAD_RATIO) -> np.ndarray`
  - `class FreshnessClassifier: __init__(self, model)`; `predict(self, crops: list[np.ndarray]) -> list[Prediction]`
  - `load_classifier(weights: Path) -> FreshnessClassifier | None` — trả `None` nếu file không tồn tại

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
from types import SimpleNamespace
from fruitcam.detect import Box
from fruitcam.classify import (Prediction, parse_class_name, crop_with_padding,
                               FreshnessClassifier, load_classifier)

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
```

- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3: Implement.** Padding = `pad_ratio × (w, h)` mỗi phía, kẹp vào biên ảnh; nếu sau kẹp vùng rỗng thì nới tối thiểu 1 px. `predict` gọi `model.predict(crops, imgsz=CLS_IMGSZ, verbose=False)` **một lần cho cả list** (batch, giữ FPS), `float(top1conf)`. `load_classifier` dùng `ultralytics.YOLO`.
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit `"freshness classifier"`.

---

### Task 4: Pipeline — ghép, quyết định, đếm, vẽ

**Files:**
- Create: `fruitcam/pipeline.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `detect.Box`, `Detector`; `classify.Prediction`, `FreshnessClassifier`, `crop_with_padding`; `config.*`
- Produces:
  - `@dataclass(frozen=True) class Result: box: Box; fruit: str | None; status: str; conf: float | None` (`status ∈ {"fresh","rotten","unsure"}`)
  - `decide_status(pred: Prediction | None, threshold: float) -> str` — `None` hoặc `conf < threshold` → `"unsure"`, ngược lại `pred.state`
  - `process_frame(frame, detector: Detector, classifier: FreshnessClassifier | None, threshold: float) -> list[Result]` — `fruit` = `pred.fruit` nếu có, không thì `box.fruit`; `conf` = `pred.conf` hoặc `None`
  - `count_results(results: list[Result]) -> dict[str, int]` — luôn có đủ khóa `{"total","fresh","rotten","unsure"}`
  - `format_label(result: Result) -> str` — theo định dạng ở Global Constraints
  - `draw_results(frame: np.ndarray, results: list[Result], font_path: Path = FONT_PATH) -> np.ndarray` — trả ảnh mới, không sửa ảnh gốc

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
from pathlib import Path
from fruitcam.detect import Box
from fruitcam.classify import Prediction
from fruitcam.pipeline import (Result, decide_status, process_frame,
                               count_results, format_label, draw_results)

B = Box(10, 10, 60, 60, "apple", 0.9)

def test_decide_status():
    assert decide_status(None, 0.6) == "unsure"
    assert decide_status(Prediction("apple", "rotten", 0.5), 0.6) == "unsure"
    assert decide_status(Prediction("apple", "rotten", 0.9), 0.6) == "rotten"

class FakeCls:
    def predict(self, crops): return [Prediction("orange", "fresh", 0.95) for _ in crops]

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
```

- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3: Implement.** `process_frame`: detector → crop từng box → classifier một lần cho cả list (bỏ qua nếu `None` hoặc không có box). `draw_results`: `frame.copy()`, vẽ rectangle bằng cv2 (độ dày 3) theo `STATUS_COLORS`; nhãn: nền đặc cùng màu phía trên box (hoặc trong box nếu sát mép trên), chữ trắng; chữ vẽ bằng `PIL.ImageFont.truetype(font_path, 18)` (cache font bằng `functools.lru_cache`); nếu `OSError` khi load font → bỏ dấu bằng `unicodedata.normalize("NFKD")` + thay `đ/Đ`, vẽ bằng `cv2.putText`.
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit `"pipeline: decide, count, draw"`.

---

### Task 5: Webcam + nút chụp dữ liệu

**Files:**
- Create: `fruitcam/camera.py`, `fruitcam/dataset_tools.py`
- Test: `tests/test_camera.py`, `tests/test_dataset_tools.py`

**Interfaces:**
- Consumes: `detect.Box`, `classify.crop_with_padding`, `config.CLASS_NAMES`, `config.WEBCAM_DATA_DIR`
- Produces:
  - `open_camera(index: int, opener=cv2.VideoCapture) -> cv2.VideoCapture | None` — dùng backend `cv2.CAP_DSHOW` trên Windows; trả `None` nếu `not cap.isOpened()` (và `release()` nó)
  - `read_frame(cap) -> np.ndarray | None` — `None` khi `cap.read()` trả `ok=False` hoặc frame `None`
  - `save_crops(frame: np.ndarray, boxes: list[Box], class_name: str, out_root: Path = WEBCAM_DATA_DIR) -> list[Path]` — lưu JPG vào `out_root/class_name/`, tên file `YYYYmmdd_HHMMSS_ffffff_{i}.jpg`; `ValueError` nếu `class_name not in CLASS_NAMES`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_camera.py
import numpy as np
from types import SimpleNamespace
from fruitcam.camera import open_camera, read_frame

def test_read_frame_returns_none_when_capture_fails():
    assert read_frame(SimpleNamespace(read=lambda: (False, None))) is None

def test_read_frame_returns_frame():
    f = np.zeros((2, 2, 3), np.uint8)
    assert read_frame(SimpleNamespace(read=lambda: (True, f))) is f

def test_open_camera_returns_none_when_not_opened():
    released = []
    fake = SimpleNamespace(isOpened=lambda: False, release=lambda: released.append(1))
    assert open_camera(3, opener=lambda *a: fake) is None and released == [1]
```

```python
# tests/test_dataset_tools.py
import numpy as np, pytest
from fruitcam.detect import Box
from fruitcam.dataset_tools import save_crops

def test_save_crops_writes_one_file_per_box(tmp_path):
    frame = np.full((100, 100, 3), 128, np.uint8)
    paths = save_crops(frame, [Box(0, 0, 40, 40, None, None), Box(50, 50, 90, 90, None, None)],
                       "apple_rotten", tmp_path)
    assert len(paths) == 2 and all(p.parent == tmp_path / "apple_rotten" and p.exists() for p in paths)

def test_save_crops_rejects_unknown_class(tmp_path):
    with pytest.raises(ValueError):
        save_crops(np.zeros((10, 10, 3), np.uint8), [], "kiwi_fresh", tmp_path)
```

- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement theo Interfaces (`cv2.imwrite`, tạo thư mục nếu chưa có).
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit `"camera + data capture"`.

---

### Task 6: Chuẩn bị dữ liệu + train (Colab)

**Files:**
- Create: `training/__init__.py`, `training/prepare_dataset.py`, `training/train.py`, `training/colab_train.ipynb`
- Test: `tests/test_prepare_dataset.py`

**Interfaces:**
- Consumes: `config.CLASS_NAMES`
- Produces:
  - `KAGGLE_DIR_TO_CLASS: dict[str, str] = {"freshapples": "apple_fresh", "rottenapples": "apple_rotten", "freshbanana": "banana_fresh", "rottenbanana": "banana_rotten", "freshoranges": "orange_fresh", "rottenoranges": "orange_rotten"}`
  - `prepare(kaggle_root: Path, webcam_root: Path | None, out_root: Path, webcam_repeat: int = 5, webcam_val_ratio: float = 0.2, seed: int = 0) -> dict[str, dict[str, int]]` — tạo `out_root/{train,val}/<class>/`; Kaggle `train` → train, Kaggle `test` → val; ảnh webcam mỗi lớp chia ngẫu nhiên (seed), số ảnh val = `round(n × webcam_val_ratio)`, phần train được sao `webcam_repeat` lần (tên file có hậu tố `_r{k}`) để cân với hàng nghìn ảnh Kaggle; trả số ảnh theo `{split: {class: n}}`. `FileNotFoundError` (thông báo tiếng Việt, nêu `kaggle_root`) nếu không tìm thấy thư mục Kaggle nào.
  - `train(data_root: Path, out_path: Path, model_name: str = "yolo11s-cls.pt", epochs: int = 30, imgsz: int = 224) -> Path` — `YOLO(model_name).train(data=str(data_root), epochs=epochs, imgsz=imgsz)`, chép `best.pt` sang `out_path`, trả `out_path`.
  - CLI: `python -m training.prepare_dataset --kaggle ... --webcam ... --out ...`; `python -m training.train --data ... --out ...`

- [ ] **Step 1: Write the failing tests** (ảnh giả 8×8 tạo bằng `cv2.imwrite`)

```python
import cv2, numpy as np, pytest
from training.prepare_dataset import prepare

def _img(p): p.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(p), np.zeros((8, 8, 3), np.uint8))

def test_prepare_finds_nested_kaggle_layout(tmp_path):
    k = tmp_path / "zip" / "dataset" / "dataset"
    _img(k / "train" / "freshapples" / "a.png"); _img(k / "test" / "rottenbanana" / "b.png")
    counts = prepare(tmp_path / "zip", None, tmp_path / "out")
    assert counts["train"]["apple_fresh"] == 1 and counts["val"]["banana_rotten"] == 1
    assert (tmp_path / "out" / "train" / "apple_fresh").is_dir()

def test_prepare_repeats_webcam_train_images(tmp_path):
    _img(tmp_path / "k" / "train" / "freshoranges" / "x.png")
    for i in range(10): _img(tmp_path / "w" / "orange_fresh" / f"{i}.jpg")
    counts = prepare(tmp_path / "k", tmp_path / "w", tmp_path / "out", webcam_repeat=5, webcam_val_ratio=0.2)
    assert counts["train"]["orange_fresh"] == 1 + 8 * 5
    assert counts["val"]["orange_fresh"] == 2

def test_prepare_raises_when_no_kaggle_dirs(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        prepare(tmp_path / "empty", None, tmp_path / "out")
```

- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3: Implement `prepare`.** Tìm bằng `rglob`: thư mục có tên trong `KAGGLE_DIR_TO_CLASS` và cha tên `train`/`test`; nếu một lớp xuất hiện nhiều lần (zip lồng nhau có bản trùng) chỉ lấy bản đầu tiên theo thứ tự sort. Mọi lớp trong `CLASS_NAMES` đều có thư mục ở cả train và val (kể cả rỗng). Ảnh chép bằng `shutil.copy2`; đuôi ảnh chấp nhận `.jpg .jpeg .png`.
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5: Implement `train` + `colab_train.ipynb`.** Notebook gồm các ô theo thứ tự, mỗi ô có chú thích tiếng Việt:
  1. Chọn runtime GPU **L4** (nhắc trong markdown), `!pip install ultralytics kaggle`, mount Google Drive.
  2. Code dự án lấy từ Drive: `PROJECT = "/content/drive/MyDrive/fruitcam"` (nhóm chép thư mục `fruitcam/`, `training/`, `data/webcam/` lên đó); `sys.path.insert(0, PROJECT)`.
  3. Lấy dữ liệu Kaggle — **Cách 1**: `files.upload()` file `kaggle.json` → `~/.kaggle/kaggle.json` (chmod 600) → `!kaggle datasets download -d sriramr/fruits-fresh-and-rotten-for-classification -p /content/kaggle --unzip`. **Cách 2**: unzip file zip đã tải tay ở `PROJECT/fruits-fresh-and-rotten-for-classification.zip` vào `/content/kaggle`.
  4. `prepare(Path("/content/kaggle"), Path(PROJECT)/"data/webcam", Path("/content/cls_data"))`, in số ảnh.
  5. `train(Path("/content/cls_data"), Path(PROJECT)/"models/fruit_cls.pt")`; in top-1 accuracy trên val.
  6. Markdown: tải `models/fruit_cls.pt` từ Drive về thư mục `models/` trên laptop.
- [ ] **Step 6:** Kiểm tra notebook là JSON hợp lệ: `.venv/Scripts/python -c "import json;json.load(open('training/colab_train.ipynb',encoding='utf-8'))"` → không lỗi.
- [ ] **Step 7:** Commit `"training: dataset prep + colab notebook"`.

---

### Task 7: Giao diện Streamlit

**Files:**
- Create: `app.py`

**Interfaces:**
- Consumes: `camera.open_camera/read_frame`, `detect.load_yolo_detector/detect_by_background`, `classify.load_classifier`, `pipeline.process_frame/count_results/draw_results`, `dataset_tools.save_crops`, `config.*`

Quy tắc hành vi (không có unit test; kiểm bằng tay ở Step 2):
- `st.set_page_config(layout="wide", page_title="Camera AI kiểm tra trái cây")`. Tiêu đề + một dòng giới thiệu.
- Model load bằng `@st.cache_resource`. Thiếu `fruit_cls.pt` → `st.warning("Chưa có mô hình phân loại (models/fruit_cls.pt) — đang chạy chế độ chỉ tìm trái.")`. Thiếu `yolo11n.pt` → chỉ cho chọn chế độ Nền trơn, kèm warning.
- **Sidebar:** `number_input` số webcam (0–5, mặc định 0); `radio` chế độ `["YOLO", "Nền trơn"]`; `slider` ngưỡng tin cậy 0.3–0.95 (mặc định `DEFAULT_CONF_THRESHOLD`); nút **Bật** / **Tắt** (lưu `st.session_state.running`); mục "Thu dữ liệu": `selectbox` lớp (`CLASS_NAMES`) + nút **Chụp lưu ảnh vào lớp này** → `save_crops(last_frame, [r.box for r in last_results], cls)`, `st.toast` số ảnh đã lưu.
- **Bố cục:** `st.columns([3, 1])`. Cột trái: `st.empty()` hiển thị video (BGR→RGB) + FPS nhỏ ở góc ảnh. Cột phải: `st.empty()` cho số "Trong khung: N trái", 🟢 Tươi / 🔴 Hư / 🟡 Chưa chắc của khung hình hiện tại; dòng "Tổng đã ghi nhận" (`st.session_state.tally`); nút **Ghi nhận lượt này** → cộng `last_counts` vào `tally`; nút nhỏ **Đặt lại**; khối thông điệp môi trường cố định:
  - "♻ Webcam cũ được tái sử dụng thành camera AI — bớt một món rác điện tử."
  - "🍽 Tách trái hư sớm giúp trái tươi không bị hỏng lây — giảm lãng phí thực phẩm."
- **Vòng lặp:** khi `running`: mở camera (cache theo index trong `session_state`; đổi index thì `release` cái cũ); `while running`: `read_frame` → `None` thì `st.error("Không đọc được webcam — kiểm tra dây cắm hoặc chọn số webcam khác.")`, release, `running=False`, thoát vòng; ngược lại `process_frame` → `draw_results` → cập nhật hai placeholder; lưu `last_frame`, `last_results`, `last_counts` vào `session_state` mỗi vòng (để nút bấm — vốn làm script chạy lại — đọc được kết quả mới nhất). Bấm **Tắt** → release camera.

- [ ] **Step 1:** Implement `app.py` theo quy tắc trên.
- [ ] **Step 2: Kiểm tra bằng tay** — `.venv/Scripts/streamlit run app.py`:
  - Không cắm webcam / chọn số webcam sai → hiện lỗi tiếng Việt, không traceback.
  - Có webcam, chưa có `fruit_cls.pt` → có warning; đưa trái vào → box vàng `Táo · Chưa chắc`.
  - Chế độ Nền trơn trên nền giấy trắng → khoanh được trái.
  - Bấm Ghi nhận / Đặt lại / Chụp lưu ảnh → số và file cập nhật đúng; video tự chạy tiếp.
  - FPS ≥ 10 hiển thị trên góc.
- [ ] **Step 3:** Chạy toàn bộ test: `.venv/Scripts/python -m pytest -v` → tất cả PASS.
- [ ] **Step 4:** Commit `"streamlit app"`.

---

### Task 8: Chạy offline + README + tập dượt

**Files:**
- Create: `README.md`

- [ ] **Step 1:** Tải trọng số detector về `models/`: `.venv/Scripts/python -c "from ultralytics import YOLO; import shutil; YOLO('yolo11n.pt'); shutil.move('yolo11n.pt','models/yolo11n.pt')"` → file `models/yolo11n.pt` tồn tại.
- [ ] **Step 2:** `README.md` (tiếng Việt): cài đặt (`py -3.12 -m venv .venv`, pip install), chạy app, quy trình thu dữ liệu (chọn lớp → chụp), quy trình train trên Colab (2 cách lấy dữ liệu Kaggle), chép `fruit_cls.pt` về `models/`, checklist trước giờ demo (đèn LED bật, nền trơn, webcam đúng số, ngắt Wi-Fi thử vẫn chạy).
- [ ] **Step 3: Kiểm tra offline:** ngắt mạng, chạy app, đưa trái vào → vẫn nhận diện.
- [ ] **Step 4: Tập dượt trong khung thật (ngày 16)** với trái thật dùng khi demo: ghi lại trái nào bị sai → chụp thêm ảnh cho lớp đó → train lại trên Colab → thay `fruit_cls.pt`. Đạt khi mọi trái demo được phân loại đúng (hoặc `Chưa chắc`, không sai ngược tươi↔hư).
- [ ] **Step 5: Xem trên điện thoại (tùy chọn, nếu còn thời gian).** Không thêm code. README thêm mục: laptop và điện thoại cùng Wi-Fi (hoặc điện thoại bắt hotspot của laptop — chạy được không cần Internet); chạy `streamlit run app.py`, mở địa chỉ *Network URL* Streamlit in ra trên điện thoại; lần đầu Windows hỏi tường lửa → chọn Allow cho mạng Private; chỉ một thiết bị bấm **Bật** tại một thời điểm (webcam không mở được cho hai phiên). Kiểm tra: điện thoại thấy video có box.
- [ ] **Step 6:** Commit `"readme + offline weights"` (không commit `.pt`).
