# Camera AI kiểm tra trái cây tươi / hư

Đồ án môn **Môi Trường và Con Người** — tái sử dụng **webcam USB cũ** thành camera AI
phân loại **táo, chuối, cam** tươi / hư theo thời gian thực.

- 🟩 Khung xanh: **Tươi** · 🟥 Khung đỏ: **Hư** · 🟨 Khung vàng: **Chưa chắc**
- Bước 1 tìm trái (YOLO có sẵn, hoặc chế độ *Nền trơn*) → Bước 2 phân loại tươi/hư (mô hình nhóm tự train).

## 1. Cài đặt (một lần, cần Internet)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m training.download_detector
```

Lệnh cuối tải mô hình tìm trái `models/yolo11n.pt` để lúc demo chạy **không cần mạng**.

## 2. Chạy app

```powershell
.venv\Scripts\streamlit run app.py
```

Trình duyệt tự mở. Ở thanh bên trái: chọn **số webcam** (thường là 0 hoặc 1), bấm **Bật**.

- Chưa có `models/fruit_cls.pt` → app vẫn chạy, mọi trái hiện khung vàng *Chưa chắc*.
- Báo *Không đọc được webcam* → kiểm tra dây cắm hoặc đổi số webcam rồi bấm Bật lại.
- YOLO bỏ sót trái quá thối → chuyển chế độ **Nền trơn** (cần nền giấy trắng/xám trơn).

## 3. Thu ảnh webcam để mô hình quen với webcam cũ

1. Bật app, đặt **một loại trái cùng tình trạng** vào khung (ví dụ toàn táo hư).
2. Thanh bên → *Thu dữ liệu* → chọn lớp (ví dụ `apple_rotten`) → bấm **Chụp lưu ảnh vào lớp này**.
3. Xoay/đổi vị trí trái, chụp tiếp. Mục tiêu **20–40 ảnh mỗi lớp** (6 lớp).

Ảnh lưu ở `data/webcam/<lớp>/`. Xóa tay những ảnh cắt hỏng (cắt lệch, dính tay).

## 4. Train mô hình phân loại trên Colab

1. Tạo thư mục `MyDrive/fruitcam/` trên Google Drive, chép vào: `fruitcam/`, `training/`, `data/webcam/`.
2. Mở `training/colab_train.ipynb` bằng Google Colab, chọn GPU **L4**.
3. Lấy dữ liệu Kaggle bằng **một** trong hai cách:
   - **Cách 1:** tải `kaggle.json` (kaggle.com/settings → API → Create New Token) lên khi notebook hỏi.
   - **Cách 2:** tải zip tay tại
     <https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification>
     (file tên `archive.zip`, ~3,8 GB — upload lâu, nên ưu tiên Cách 1) rồi chép vào `MyDrive/fruitcam/`.
4. Chạy lần lượt các ô (bỏ qua ô của cách không dùng). Train khoảng 20–30 phút.
5. Tải `MyDrive/fruitcam/models/fruit_cls.pt` về thư mục `models/` trên laptop rồi tải lại trang app — app tự nạp mô hình mới.

Ô "Gộp dữ liệu" in số ảnh webcam từng lớp: nếu thấy ⚠️ *KHÔNG thấy thư mục ảnh webcam* thì kiểm tra lại đã chép `data/webcam/` lên Drive chưa.

Có thêm ảnh webcam mới → chép lại `data/webcam/` lên Drive và chạy lại notebook.

## 5. Checklist trước giờ demo

- [ ] Đèn LED trong khung bật, nền trơn sạch.
- [ ] Webcam đúng số, khung hình thấy rõ cả vùng đặt trái.
- [ ] Chỉ mở **một tab** app trên trình duyệt (tab nào bấm Bật sau sẽ giành webcam).
- [ ] Có `models/yolo11n.pt` và `models/fruit_cls.pt`.
- [ ] **Ngắt Wi-Fi chạy thử** → vẫn nhận diện được.
- [ ] Thử đúng những trái sẽ mang đi demo; trái nào sai → chụp thêm ảnh lớp đó, train lại.

## Chạy test

```powershell
.venv\Scripts\python -m pytest
```
