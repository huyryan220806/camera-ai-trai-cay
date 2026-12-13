# Camera AI phân loại trái cây tươi / hư từ webcam cũ — Thiết kế

Ngày: 14/12/2026 · Hạn trình bày: **17/12/2026**

## 1. Mục đích

Đồ án môn **Môi Trường và Con Người**, đề tài tái chế / tái sử dụng, cần bám sát ngành CNTT (chuyên ngành AI).
Ý tưởng: lấy **webcam USB cũ** (rác điện tử) gắn lên một khung cố định, nối với laptop, chạy AI để
**nhận diện trái cây tươi / hư theo thời gian thực**. Mỗi trái được khoanh khung: xanh = tươi, đỏ = hư.

Hai thông điệp môi trường để trình bày:
1. **Tái sử dụng rác điện tử** — webcam cũ (và khung làm từ vật liệu cũ) được "hồi sinh" thành thiết bị AI.
2. **Giảm lãng phí thực phẩm** — phát hiện sớm trái hư để tách ra, tránh hỏng lây và phải bỏ cả mẻ.

Người xem chính: giảng viên chấm (có thể không rành AI) và cả lớp. Demo phải chạy ổn định trước lớp.

## 2. Mục tiêu / Không làm / Thất bại nếu

**Mục tiêu**
- Video trực tiếp từ webcam cũ hiển thị trên app Streamlit chạy local trên laptop.
- Nhận diện **táo, chuối, cam**; nhiều trái cùng lúc trong khung hình.
- Mỗi trái có bounding box + nhãn + độ tin cậy, ví dụ `Táo · Tươi 92%` (xanh lá) / `Chuối · Hư 88%` (đỏ).
- Bảng thống kê cạnh video + phần thông điệp môi trường dễ hiểu.
- Chạy **offline** (không cần mạng khi demo), mượt trên CPU laptop (mục tiêu ≥ 10 FPS).

**Không làm**
- Loại trái khác ngoài 3 loại trên; mức độ chín; đếm khối lượng.
- Deploy lên cloud, app điện thoại riêng, dùng camera điện thoại thay webcam, chạy trên Raspberry Pi.
  (Tùy chọn nếu còn thời gian: **xem** app của laptop trên điện thoại qua cùng Wi-Fi / hotspot — không thêm code.)
- Tự vẽ bounding box bằng tay cho dữ liệu.

**Thất bại nếu** (dù code "chạy được")
- Demo trước lớp đoán sai liên tục hoặc bị treo → phải **thử trong đúng cái khung, đúng ánh sáng** trước ngày 17.
- Người chấm không thấy liên hệ với môi trường.
- Ôm đồm quá 3 ngày, không kịp tập dượt.

## 3. Ràng buộc

- Thời gian: 14 → 17/12. Ngày 16 phải dành để tập demo.
- Phần cứng: laptop Windows của nhóm (giả định không có GPU), webcam USB cũ chất lượng thấp.
- Huấn luyện trên **Google Colab Pro** (GPU L4); app chạy local.
- Python + Streamlit (nhóm đã chọn).
- **Cần trái hư thật** để chụp ảnh và demo. Trái tự hư mất vài ngày → phải bắt đầu làm hư ngay ngày 14
  (chuối: để ngăn đá rồi rã đông sẽ thâm đen nhanh; táo/cam: làm dập, cho vào túi kín để chỗ ấm).

## 4. Các cách đã cân nhắc

| Cách | Mô tả | Đánh đổi |
|---|---|---|
| A | Một YOLO detect cả trái + tươi/hư, train từ dataset có box trên Roboflow | Một mô hình, gọn; nhưng phụ thuộc chất lượng dataset, muốn sửa lỗi trên webcam thật phải vẽ box tay → không kịp |
| **B (đã chọn)** | **Hai bước: YOLO có sẵn tìm trái → cắt → mô hình phân loại tươi/hư** | Không phải vẽ box; bổ sung ảnh webcam thật chỉ cần chia thư mục; có phương án dự phòng. Đổi lại phải chạy 2 mô hình |
| C | Tự chụp + vẽ box tay toàn bộ | Chính xác nhất cho webcam nhà, nhưng không kịp 3 ngày → loại |

Nhóm chọn **B** vì ít rủi ro nhất với hạn chót: bước nào hỏng cũng có cách sửa nhanh.

## 5. Thiết kế

### 5.1 Phần cứng — "trạm kiểm tra"
- Khung làm từ **bìa carton / kệ cũ** (tô thêm chủ đề tái sử dụng).
- Webcam gắn cố định, nhìn từ trên xuống (hoặc chéo), cách mặt đặt trái ~30–40 cm.
- **Nền trơn** màu trung tính (trắng hoặc xám), không trùng màu trái cây.
- **Một đèn LED** chiếu cố định để ánh sáng luôn giống nhau giữa lúc chụp dữ liệu và lúc demo.

### 5.2 Luồng xử lý mỗi khung hình
```
Webcam ──► Bước 1: Tìm trái ──► cắt từng trái (+ lề nhỏ) ──► Bước 2: Phân loại ──► Vẽ box + nhãn ──► Streamlit
```

**Bước 1 — Tìm trái (2 chế độ, chọn ở sidebar)**
- *Chế độ YOLO (mặc định)*: YOLO bản nhỏ của Ultralytics huấn luyện sẵn trên COCO, chỉ giữ các lớp
  `apple`, `banana`, `orange`. Không cần train lại.
- *Chế độ Nền trơn (dự phòng)*: tách vật thể khỏi nền bằng ngưỡng màu/độ sáng + tìm contour, lọc theo diện tích.
  Dùng khi YOLO bỏ sót trái quá thối (hình dạng/màu lạ). Chỉ hoạt động tốt nhờ khung có nền trơn.

**Bước 2 — Phân loại**
- Mô hình phân loại ảnh (Ultralytics YOLO-cls bản nhỏ — cùng thư viện với bước 1), **6 lớp**:
  táo/chuối/cam × tươi/hư. *(Quyết định của mình: 6 lớp thay vì 2 để chế độ Nền trơn — vốn không biết là
  trái gì — vẫn hiện được tên trái.)*
- Dữ liệu: bộ Kaggle "Fruits fresh and rotten for classification" (đúng 6 lớp này).
- **Bổ sung ảnh webcam thật**: chụp trái trong khung bằng chính webcam cũ, cắt ra, chia vào 6 thư mục
  (mục tiêu ~20–40 ảnh/lớp), train thêm. App có nút chụp lưu ảnh cắt để làm việc này nhanh.
- Train trên Colab, tải file trọng số về `models/` để chạy offline.

**Hiển thị kết quả**
- Xanh lá = tươi, đỏ = hư.
- *(Quyết định của mình)* Độ tin cậy dưới ngưỡng → khung **vàng**, nhãn `Chưa chắc`. Thà nói "chưa chắc"
  còn hơn đoán sai trước lớp. Ngưỡng chỉnh bằng slider.
- Khi YOLO và mô hình phân loại "cãi nhau" về loại trái, lấy theo mô hình phân loại.

### 5.3 Giao diện Streamlit (tiếng Việt)
```
┌─ Sidebar ─────────────┐┌──────────────────────────────┬─────────────────────┐
│ Chọn webcam (0,1,..)  ││  [VIDEO TRỰC TIẾP + BOX]     │ Trong khung: 3 trái │
│ Chế độ: YOLO/Nền trơn ││                              │ 🟢 Tươi: 2  🔴 Hư: 1 │
│ Ngưỡng tin cậy ──●──  ││                              │ Tổng đã ghi nhận: 12│
│ [Bật] [Tắt]           ││                              │ [Ghi nhận lượt này] │
│ [Chụp lưu ảnh dữ liệu]││                              │ ♻ / 🍽 thông điệp MT │
└───────────────────────┘└──────────────────────────────┴─────────────────────┘
```
- Đọc webcam trực tiếp bằng OpenCV, cập nhật ảnh liên tục trong một ô của Streamlit (không cần thư viện WebRTC vì chạy local).
- *(Quyết định của mình)* Số "trong khung" cập nhật theo từng khung hình; **tổng đã ghi nhận** chỉ cộng khi bấm
  "Ghi nhận lượt này" (tránh đếm trùng cùng một trái qua hàng trăm khung hình).
- Khu thông điệp môi trường: 2 ý ở mục 1, viết ngắn, không bịa số liệu (số liệu thống kê nếu có để nhóm đưa vào slide có nguồn).
- Hiện FPS nhỏ ở góc để biết máy có chạy kịp không.

### 5.4 Tổ chức thư mục
```
project/
  app.py              # Streamlit
  pipeline.py         # tìm trái + phân loại + vẽ (tách riêng để test được không cần webcam)
  train_classifier.ipynb  # chạy trên Colab
  models/             # trọng số đã train
  data/webcam/        # ảnh tự chụp, 6 thư mục lớp
  requirements.txt
```

## 6. Lịch làm

| Ngày | Việc |
|---|---|
| 14/12 | Bắt đầu làm hư trái; dựng khung + đèn; train phân loại trên Kaggle (Colab); dựng app chạy được webcam + YOLO |
| 15/12 | Ghép bước 2 vào app; chụp ảnh webcam thật, train bổ sung; làm chế độ Nền trơn |
| 16/12 | **Tập demo trong khung thật**, chỉnh ngưỡng, sửa lỗi; chuẩn bị slide |
| 17/12 | Trình bày |

## 7. Tiêu chí thành công

- Trong khung, dưới đèn LED: cả 3 loại trái được khoanh khung; trái mẫu dùng khi demo được phân loại đúng tươi/hư.
- ≥ 10 FPS trên laptop, không cần mạng.
- Một người ngoài ngành nhìn màn hình hiểu ngay: xanh = giữ lại, đỏ = loại ra, và vì sao điều đó tốt cho môi trường.

## 8. Để người code tự quyết

Phiên bản YOLO cụ thể, kích thước ảnh, siêu tham số train, độ rộng lề khi cắt, cách lọc contour,
chi tiết màu sắc/bố cục, phân chia hàm trong code.
