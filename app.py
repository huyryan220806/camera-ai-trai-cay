"""Camera AI kiểm tra trái cây tươi / hư — giao diện Streamlit.

Chạy:  .venv\\Scripts\\streamlit run app.py
"""
import threading
import time
import uuid

import cv2
import numpy as np
import streamlit as st

from fruitcam import config as C
from fruitcam.camera import CameraManager, read_frame_tolerant
from fruitcam.classify import load_classifier
from fruitcam.dataset_tools import save_crops
from fruitcam.detect import detect_by_background, load_yolo_detector
from fruitcam.pipeline import count_results, draw_results, process_frame

st.set_page_config(layout="wide", page_title="Camera AI kiểm tra trái cây", page_icon="🍎")

EMPTY_COUNTS = {"total": 0, "fresh": 0, "rotten": 0, "unsure": 0}
CLASS_LABELS = {
    "apple_fresh": "Táo tươi", "apple_rotten": "Táo hư",
    "banana_fresh": "Chuối tươi", "banana_rotten": "Chuối hư",
    "orange_fresh": "Cam tươi", "orange_rotten": "Cam hư",
}


# ---------- mô hình (nạp một lần) ----------
@st.cache_resource
def get_detector():
    if not C.DETECTOR_WEIGHTS.exists():
        return None
    det = load_yolo_detector(C.DETECTOR_WEIGHTS)
    det(np.zeros((480, 640, 3), np.uint8))  # chạy nháp: lần đầu mất vài giây, làm luôn lúc mở app
    return det


@st.cache_resource
def get_classifier(mtime: float):  # mtime đổi → nạp lại khi thay file fruit_cls.pt
    """Trả về (classifier hoặc None, thông báo lỗi hoặc None)."""
    try:
        return load_classifier(C.CLASSIFIER_WEIGHTS), None
    except ValueError as e:
        return None, str(e)


@st.cache_resource
def get_camera_manager() -> CameraManager:
    return CameraManager()  # một webcam dùng chung cho mọi tab


@st.cache_resource
def get_infer_lock() -> threading.Lock:
    return threading.Lock()  # mô hình YOLO không an toàn khi 2 luồng chạy cùng lúc


def classifier_mtime() -> float:
    return C.CLASSIFIER_WEIGHTS.stat().st_mtime if C.CLASSIFIER_WEIGHTS.exists() else 0.0


# ---------- trạng thái phiên ----------
ss = st.session_state
for key, default in {"running": False, "tally": dict(EMPTY_COUNTS), "last_frame": None,
                     "last_annotated": None, "last_results": [],
                     "last_counts": dict(EMPTY_COUNTS), "sid": str(uuid.uuid4())}.items():
    ss.setdefault(key, default)

cameras = get_camera_manager()
detector_yolo = get_detector()
classifier, classifier_error = get_classifier(classifier_mtime())

# ---------- thanh bên ----------
with st.sidebar:
    st.header("⚙️ Điều khiển")
    cam_index = st.number_input("Số webcam", min_value=0, max_value=5, value=0, step=1,
                                help="Laptop có webcam sẵn thì webcam USB thường là số 1.")
    modes = ["YOLO", "Nền trơn"] if detector_yolo is not None else ["Nền trơn"]
    mode = st.radio("Cách tìm trái", modes,
                    help="YOLO: AI tìm táo/chuối/cam. Nền trơn: tách vật thể khỏi nền giấy trơn "
                         "(dùng khi YOLO bỏ sót trái quá thối).")
    threshold = st.slider("Ngưỡng tin cậy", 0.30, 0.95, C.DEFAULT_CONF_THRESHOLD, 0.05,
                          help="Thấp hơn ngưỡng này → khung vàng 'Chưa chắc'.")
    c1, c2 = st.columns(2)
    if c1.button("▶ Bật", type="primary", width="stretch"):
        ss.running = True
    if c2.button("⏹ Tắt", width="stretch"):
        ss.running = False
        cameras.release(ss.sid)

    if detector_yolo is None:
        st.warning("Chưa có models/yolo11n.pt — chỉ dùng được chế độ Nền trơn. "
                   "Chạy: python -m training.download_detector")
    if classifier_error:
        st.error(classifier_error + " Hãy tải lại file rồi bấm R để chạy lại app.")
    elif classifier is None:
        st.warning("Chưa có mô hình phân loại (models/fruit_cls.pt) — đang chạy chế độ chỉ tìm trái.")

    with st.expander("📸 Thu dữ liệu để train thêm"):
        cls = st.selectbox("Lưu vào lớp", C.CLASS_NAMES, format_func=lambda c: f"{CLASS_LABELS[c]} ({c})")
        if st.button("Chụp lưu ảnh vào lớp này", width="stretch"):
            if ss.last_frame is None or not ss.last_results:
                st.warning("Chưa thấy trái nào trong khung — bật camera và đặt trái vào trước.")
            else:
                saved = save_crops(ss.last_frame, [r.box for r in ss.last_results], cls)
                st.toast(f"Đã lưu {len(saved)} ảnh vào data/webcam/{cls}")

# ---------- khu chính ----------
st.title("🍎 Camera AI kiểm tra trái cây tươi / hư")
st.caption("Webcam cũ được tái sử dụng làm “con mắt” cho AI · "
           "🟩 khung xanh = tươi · 🟥 khung đỏ = hư · 🟨 khung vàng = chưa chắc")

col_video, col_stats = st.columns([3, 1])
video_ph = col_video.empty()
with col_video:
    m1, m2 = st.columns(2)
    m1.info("♻ Webcam cũ được tái sử dụng thành camera AI — bớt một món rác điện tử.")
    m2.success("🍽 Tách trái hư sớm giúp trái tươi không bị hỏng lây — giảm lãng phí thực phẩm.")

with col_stats:
    st.subheader("Kết quả")
    live_ph = st.empty()
    st.divider()
    tally_ph = st.empty()
    if st.button("✅ Ghi nhận lượt này", width="stretch"):
        for k in EMPTY_COUNTS:
            ss.tally[k] += ss.last_counts[k]
    if st.button("Đặt lại tổng", width="stretch"):
        ss.tally = dict(EMPTY_COUNTS)


def render_live(counts: dict) -> None:
    live_ph.markdown(
        f"**Trong khung: {counts['total']} trái**\n\n"
        f"🟢 Tươi: **{counts['fresh']}**  \n🔴 Hư: **{counts['rotten']}**  \n"
        f"🟡 Chưa chắc: **{counts['unsure']}**")


t = ss.tally
tally_ph.markdown(f"**Tổng đã ghi nhận: {t['total']} trái**  \n"
                  f"🟢 {t['fresh']} · 🔴 {t['rotten']} · 🟡 {t['unsure']}")
render_live(ss.last_counts)

# ---------- vòng lặp video ----------
if not ss.running:
    if ss.last_annotated is not None:
        video_ph.image(ss.last_annotated, channels="BGR", width="stretch")
    else:
        video_ph.info("Bấm **▶ Bật** ở thanh bên trái để mở webcam.")
else:
    cap = cameras.acquire(int(cam_index), ss.sid)
    if cap is None:
        ss.running = False
        video_ph.error(f"Không mở được webcam số {cam_index} — kiểm tra dây cắm hoặc chọn số webcam khác.")
    else:
        detector = detector_yolo if mode == "YOLO" else detect_by_background
        fps, prev, prev_counts = 0.0, time.perf_counter(), None
        infer_lock = get_infer_lock()
        while ss.running:
            if not cameras.is_owner(ss.sid):
                ss.running = False
                video_ph.warning("Webcam đang được dùng ở một tab khác — mỗi lúc chỉ dùng một tab.")
                break
            frame = read_frame_tolerant(cap)
            if frame is None:
                cameras.release(ss.sid)
                ss.running = False
                video_ph.error("Không đọc được webcam — kiểm tra dây cắm hoặc chọn số webcam khác.")
                break
            with infer_lock:
                results = process_frame(frame, detector, classifier, threshold)
            annotated = draw_results(frame, results)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6) if fps else 1 / max(now - prev, 1e-6)
            prev = now
            cv2.putText(annotated, f"{fps:.0f} FPS", (8, annotated.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            video_ph.image(annotated, channels="BGR", width="stretch")

            counts = count_results(results)
            ss.last_frame, ss.last_annotated, ss.last_results, ss.last_counts = \
                frame, annotated, results, counts
            if counts != prev_counts:
                render_live(counts)
                prev_counts = counts
