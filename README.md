# Phát hiện điện thoại và thuốc lá trong khung hình CCTV

xây dựng mô hình phát hiện hai lớp đối tượng trong ảnh và video giám sát:

- `dien_thoai`: điện thoại.
- `thuoc_la`: thuốc lá.

## Phạm vi bài toán

Dự án sử dụng hướng phát hiện đối tượng (object detection). Mô hình trả về khung bao, tên lớp và độ tin cậy cho từng đối tượng trong khung hình.

Ứng dụng Streamlit trong thư mục `app/` dùng kết quả phát hiện theo thời gian để ghi nhận cảnh báo khi một lớp xuất hiện liên tục trong khoảng thời gian cấu hình. Vì vậy, kết quả của ứng dụng được hiểu là cảnh báo nghi vấn, không phải mô hình nhận dạng hành động đầy đủ.

## Cấu trúc thư mục

```text
CCTV_Output/
├── app/                  # Ứng dụng Streamlit và model dùng để chạy demo
├── data/                 # Dataset định dạng YOLO
├── demo/media/           # Video dùng thử ứng dụng
├── experiments/          # Checkpoint, metric và hình kết quả thí nghiệm
├── notebooks/            # Notebook huấn luyện, đánh giá và so sánh model
├── reports/              # Báo cáo đồ án
├── requirements.txt      # Thư viện cần cài cho dự án
├── run_app.bat           # File chạy nhanh ứng dụng trên Windows
└── README.md
```

Các file chính:

| Đường dẫn | Nội dung |
|---|---|
| `app/app.py` | Giao diện Streamlit |
| `app/detector.py` | Nạp model, suy luận, lọc kết quả và ghi nhận sự kiện |
| `app/best_yolov8m_v3_cctv_opt.pt` | Trọng số YOLOv8m dùng trong ứng dụng |
| `data/cctv_phone_smoking_yolo/data.yaml` | Cấu hình dataset |
| `experiments/model_comparison/model_comparison.csv` | Bảng tổng hợp kết quả ba model |
| `reports/BaoCaoDoAn_TranManhHung.docx` | Báo cáo đồ án |

## Dataset

Dataset chính nằm tại:

```text
data/cctv_phone_smoking_yolo
```

Số lượng ảnh theo từng tập:

| Tập dữ liệu | Số ảnh | Số file nhãn |
|---|---:|---:|
| Train | 24.623 | 24.623 |
| Validation | 2.345 | 2.345 |
| Test | 1.172 | 1.172 |

Dataset có hai lớp theo file `data.yaml`:

```yaml
names: ['dien_thoai', 'thuoc_la']
```

## Mô hình thực nghiệm

Ba mô hình được dùng trong phần thí nghiệm:

| Mô hình | Epoch | mAP@0.5 | mAP@0.5:0.95 | Độ trễ | FPS | Dung lượng |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv8m | 80 | 0,9494 | 0,6739 | 33,60 ms | 29,80 | 49,62 MB |
| RT-DETR-L | 10 | 0,9092 | 0,5583 | 51,11 ms | 19,57 | 63,15 MB |
| Faster R-CNN ResNet50-FPN v2 | 10 | 0,9291 | 0,5880 | 120,66 ms | 8,29 | 329,63 MB |

Trong thiết lập đã thực hiện, YOLOv8m được chọn để triển khai ứng dụng vì có mAP cao hơn, tốc độ xử lý phù hợp hơn và kích thước checkpoint nhỏ hơn so với hai mô hình còn lại.

Cần lưu ý khi đọc bảng kết quả:

- YOLOv8m được huấn luyện 80 epoch, còn RT-DETR-L và Faster R-CNN được huấn luyện 10 epoch.
- YOLOv8m đánh giá trên 1.351 khung bao sau khi lọc một số nhãn rất nhỏ; hai mô hình còn lại đánh giá trên 1.356 khung bao.
- Quy trình đo tốc độ giữa các notebook chưa hoàn toàn giống nhau.

Do đó, kết luận trong đồ án chỉ áp dụng cho dữ liệu và thiết lập thí nghiệm hiện tại.

## Cài đặt

Yêu cầu Python 3.10 trở lên. Trên Windows, mở PowerShell tại thư mục gốc dự án:

```powershell
cd D:\CCTV_Output
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Nếu không dùng môi trường ảo, có thể cài trực tiếp:

```powershell
python -m pip install -r requirements.txt
```

## Chạy ứng dụng

Trong PowerShell, chạy:

```powershell
cd D:\CCTV_Output
.\run_app.bat
```

Hoặc chạy trực tiếp:

```powershell
python -m streamlit run app/app.py
```

Sau khi Streamlit khởi động, mở địa chỉ được in trên terminal, thường là:

```text
http://localhost:8501
```

Ứng dụng hỗ trợ:

- Video CCTV.
- Ảnh tĩnh.
- Webcam, nếu máy có camera và trình duyệt cấp quyền truy cập.

## Notebook và file Python

| File | Nội dung |
|---|---|
| `notebooks/01_yolov8m_training.ipynb` | EDA, tiền xử lý, huấn luyện và đánh giá YOLOv8m |
| `notebooks/02_rtdetr_l_training.ipynb` | Huấn luyện và đánh giá RT-DETR-L |
| `notebooks/03_faster_rcnn_resnet50_fpn_v2_training.ipynb` | Huấn luyện và đánh giá Faster R-CNN |
| `notebooks/04_model_comparison.ipynb` | So sánh ba mô hình |
| `notebooks/exported_py/yolo8m_training.py` | Bản Python của notebook YOLOv8m |
| `notebooks/exported_py/rtdetr_l_training.py` | Bản Python của notebook RT-DETR-L |
| `notebooks/exported_py/faster_rcnn_resnet50_fpn_v2_training.py` | Bản Python của notebook Faster R-CNN |
| `notebooks/exported_py/04_model_comparison.py` | Bản Python của notebook so sánh mô hình |

Các script huấn luyện mặc định không train lại để tránh ghi đè kết quả và tránh chạy nhầm trên CPU. Nếu cần huấn luyện lại, đặt biến môi trường `RUN_TRAINING=1` trước khi chạy script tương ứng.

Ví dụ:

```powershell
$env:RUN_TRAINING="1"
python .\notebooks\exported_py\yolo8m_training.py
```

## Chạy các file Python đã xuất

Từ thư mục gốc dự án:

```powershell
python .\notebooks\exported_py\yolo8m_training.py
python .\notebooks\exported_py\rtdetr_l_training.py
python .\notebooks\exported_py\faster_rcnn_resnet50_fpn_v2_training.py
python .\notebooks\exported_py\04_model_comparison.py
```
