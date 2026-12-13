"""Ghép bước 1 + bước 2, quyết định tươi/hư/chưa chắc, đếm và vẽ kết quả."""
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fruitcam.classify import FreshnessClassifier, Prediction, crop_with_padding
from fruitcam.config import FONT_PATH, FRUIT_VI, STATUS_COLORS, STATUS_VI, UNKNOWN_FRUIT_VI
from fruitcam.detect import Box, Detector

FONT_SIZE = 18
_WHITE = (255, 255, 255)


@dataclass(frozen=True)
class Result:
    box: Box
    fruit: str | None
    status: str  # "fresh" | "rotten" | "unsure"
    conf: float | None


def decide_status(pred: Prediction | None, threshold: float) -> str:
    if pred is None or pred.conf < threshold:
        return "unsure"
    return pred.state


def process_frame(frame: np.ndarray, detector: Detector,
                  classifier: FreshnessClassifier | None, threshold: float) -> list[Result]:
    boxes = detector(frame)
    preds: list[Prediction | None] = [None] * len(boxes)
    if classifier is not None and boxes:
        preds = classifier.predict([crop_with_padding(frame, b) for b in boxes])
    results = []
    for b, p in zip(boxes, preds):
        status = decide_status(p, threshold)
        # classifier chắc chắn → lấy tên trái theo classifier; chưa chắc → ưu tiên tên từ detector
        if p is not None and (status != "unsure" or b.fruit is None):
            fruit = p.fruit
        else:
            fruit = b.fruit
        results.append(Result(b, fruit, status, p.conf if p else None))
    return results


def count_results(results: list[Result]) -> dict[str, int]:
    counts = {"total": len(results), "fresh": 0, "rotten": 0, "unsure": 0}
    for r in results:
        counts[r.status] += 1
    return counts


def format_label(result: Result) -> str:
    fruit = FRUIT_VI.get(result.fruit, UNKNOWN_FRUIT_VI)
    label = f"{fruit} · {STATUS_VI[result.status]}"
    if result.conf is not None:
        label += f" {result.conf:.0%}"
    return label


@lru_cache(maxsize=4)
def _load_font(path: str, size: int):
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return None


def _strip_accents(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D").replace("·", "-")
    text = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in text if not unicodedata.combining(ch)).encode("ascii", "ignore").decode()


def draw_results(frame: np.ndarray, results: list[Result], font_path: Path = FONT_PATH) -> np.ndarray:
    out = frame.copy()
    font = _load_font(str(font_path), FONT_SIZE)
    labels = []  # (x, y_text, text)
    for r in results:
        b, color = r.box, STATUS_COLORS[r.status]
        cv2.rectangle(out, (b.x1, b.y1), (b.x2, b.y2), color, 3)
        text = format_label(r) if font else _strip_accents(format_label(r))
        if font:
            l, t, rgt, btm = font.getbbox(text)
            tw, th = rgt - l, btm - t
        else:
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        lh = th + 8
        top = b.y1 - lh if b.y1 - lh >= 0 else b.y1  # sát mép trên → đặt nhãn trong box
        lx = max(0, min(b.x1, out.shape[1] - (tw + 8)))  # sát mép phải → dời nhãn sang trái
        cv2.rectangle(out, (lx, top), (lx + tw + 8, top + lh), color, -1)
        labels.append((lx + 4, top + 4, text, th))

    if font:
        img = Image.fromarray(out)
        draw = ImageDraw.Draw(img)
        for x, y, text, _ in labels:
            l, t, _, _ = font.getbbox(text)
            draw.text((x - l, y - t), text, font=font, fill=_WHITE)
        out = np.array(img)
    else:
        for x, y, text, th in labels:
            cv2.putText(out, text, (x, y + th), cv2.FONT_HERSHEY_SIMPLEX, 0.55, _WHITE, 1, cv2.LINE_AA)
    return out
