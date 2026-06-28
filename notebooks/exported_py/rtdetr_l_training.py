#!/usr/bin/env python
# coding: utf-8

# Chạy từ bất kỳ thư mục nào: python rtdetr_l_training.py
# Huấn luyện lại (rất nặng): đặt biến môi trường RUN_TRAINING=1 trước khi chạy.

# # Train RT-DETR-L cho bài toán phát hiện điện thoại và thuốc lá

# <!-- NOTEBOOK_GLOSSARY -->
# ### Bảng thuật ngữ dùng trong notebook
# 
# - **AI (Artificial Intelligence - trí tuệ nhân tạo)**: lĩnh vực xây dựng hệ thống có khả năng thực hiện các nhiệm vụ cần đến trí thông minh.
# - **Computer Vision (thị giác máy tính)**: nhánh AI giúp máy tính phân tích hình ảnh và video.
# - **Object detection (phát hiện đối tượng)**: đồng thời xác định đối tượng thuộc lớp nào và nằm ở đâu trong ảnh.
# - **Dataset (tập dữ liệu)**: toàn bộ ảnh và nhãn dùng cho thí nghiệm; **split (phần chia dữ liệu)** gồm train (tập huấn luyện), validation/valid (tập xác thực) và test (tập kiểm thử).
# - **Annotation/label (chú thích/nhãn)**: thông tin đáp án đi kèm ảnh. **Class (lớp đối tượng)** trong bài gồm `phone` (điện thoại) và `smoke` (thuốc lá/hành vi hút thuốc).
# - **Bounding box/bbox (khung bao)**: hình chữ nhật bao quanh đối tượng. **Pixel (điểm ảnh)** là đơn vị kích thước ảnh; **normalized coordinate (tọa độ chuẩn hóa)** là tọa độ được đưa về khoảng từ 0 đến 1.
# - **Epoch (vòng huấn luyện)**: một lượt mô hình học qua toàn bộ tập train; **batch (lô dữ liệu)** là số ảnh được xử lý trong một lần cập nhật.
# - **Hyperparameter (siêu tham số)**: cấu hình do người thực hiện đặt trước, ví dụ learning rate (tốc độ học), batch size (kích thước lô) và số epoch.
# - **Checkpoint (điểm lưu mô hình)**: tệp trọng số được lưu trong hoặc sau huấn luyện; **resume (tiếp tục huấn luyện)** là chạy tiếp từ checkpoint.
# - **Inference (suy luận)**: dùng mô hình đã huấn luyện để dự đoán ảnh mới; **latency (độ trễ)** là thời gian xử lý một ảnh; **FPS (frames per second - số khung hình mỗi giây)** càng cao thì mô hình càng nhanh.
# - **Precision/P (độ chính xác của dự đoán dương)**: trong các dự đoán được mô hình phát hiện, tỷ lệ dự đoán đúng. **Recall/R (độ bao phủ)**: trong các đối tượng thật, tỷ lệ được mô hình tìm thấy.
# - **IoU (Intersection over Union - tỷ lệ giao trên hợp)**: mức độ chồng khít giữa khung dự đoán và khung thật. **mAP@0.5** là độ chính xác trung bình tại IoU 0,5; **mAP@0.5:0.95** là trung bình trên nhiều ngưỡng IoU từ 0,5 đến 0,95 nên khắt khe hơn.
# 
# - **RT-DETR (Real-Time Detection Transformer - Transformer phát hiện đối tượng thời gian thực)**: mô hình phát hiện end-to-end (đầu-cuối) dựa trên Transformer (kiến trúc học mối quan hệ toàn cục trong ảnh).
# - **RT-DETR-L**: phiên bản Large (lớn) của RT-DETR; chữ `L` không phải chữ `I` và cũng không phải Faster R-CNN.
# - **NMS (Non-Maximum Suppression - loại bỏ khung trùng lặp)**: bước hậu xử lý thường dùng để giữ khung tốt nhất; RT-DETR được thiết kế theo hướng end-to-end nên giảm phụ thuộc vào NMS.
# - **Learning curve (đường cong học)**: đồ thị metric (chỉ số đánh giá) hoặc loss (hàm mất mát) theo epoch.
# 

# In[1]:


# Import thư viện cần dùng (cài bằng requirements.txt ở thư mục gốc)
import os
import time
import shutil
import random
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from IPython.display import display

from ultralytics import RTDETR


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: cài đặt và kiểm tra môi trường RT-DETR-L
# 
# Cell cài/nhập Ultralytics và các thư viện phân tích, sau đó kiểm tra Python, PyTorch, CUDA và GPU. RT-DETR-L là model (mô hình) Transformer tương đối lớn nên GPU và bộ nhớ ảnh hưởng trực tiếp đến batch size (kích thước lô) và thời gian huấn luyện. Cell này chỉ xác nhận môi trường, chưa nói lên độ chính xác của mô hình.
# 

# ## 1. Thiết lập môi trường

# In[2]:


# Cố định seed để kết quả ổn định hơn giữa các lần chạy
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Các thư mục chính của đồ án trên máy cục bộ
PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORK_DIR = PROJECT_ROOT / "experiments" / "rtdetr_l"
DATA_DIR = PROJECT_ROOT / "data" / "cctv_phone_smoking_yolo"
PROJECT_DIR = WORK_DIR / "runs" / "detect"
RUN_NAME = "rtdetr_l_v3_cctv_10ep"

PROJECT_DIR.mkdir(parents=True, exist_ok=True)

print("WORK_DIR:", WORK_DIR)
print("DATA_DIR:", DATA_DIR)
print("PROJECT_DIR:", PROJECT_DIR)
print("RUN_NAME:", RUN_NAME)
print("CUDA:", torch.cuda.is_available())
print("GPU_COUNT:", torch.cuda.device_count() if torch.cuda.is_available() else 0)

if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}:", torch.cuda.get_device_name(i))


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: cấu hình đường dẫn, seed và thiết bị
# 
# Cell khai báo thư mục dữ liệu/kết quả, đặt random seed (hạt giống ngẫu nhiên) và chọn device (thiết bị tính toán). Seed hỗ trợ khả năng tái lập; đường dẫn tập trung giúp notebook dễ chuyển đổi giữa Kaggle và máy cục bộ. Việc chọn một GPU cho RT-DETR-L cũng là một phần điều kiện thí nghiệm cần ghi trong báo cáo.
# 

# ## 2. Tải dataset từ Roboflow

# In[3]:


# Sử dụng dataset YOLO đã có trong thư mục data của đồ án.
yaml_path = DATA_DIR / "data.yaml"
if not yaml_path.exists():
    raise FileNotFoundError(
        f"Không tìm thấy dataset tại {DATA_DIR}. "
        "Hãy giữ nguyên thư mục data/cctv_phone_smoking_yolo."
    )
print("Sử dụng dataset cục bộ:", DATA_DIR)
print("data.yaml:", yaml_path)
print("exists:", yaml_path.exists())


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: tải dataset định dạng YOLO
# 
# Cell tải đúng version (phiên bản) dữ liệu từ Roboflow ở định dạng phù hợp với Ultralytics. Cần kiểm tra `data.yaml`, ba split và mapping (ánh xạ) tên lớp sau khi tải. API key (khóa truy cập) không nên để trong bản notebook công khai; nên dùng secret (vùng lưu bí mật) hoặc biến môi trường.
# 

# In[4]:


# Kiểm tra nhanh số lượng ảnh trong từng tập dữ liệu
def count_images(path):
    path = Path(path)
    if not path.exists():
        return 0
    return sum(1 for p in path.rglob("*") if p.suffix.lower() in [".jpg", ".jpeg", ".png"])

train_count = count_images(DATA_DIR / "train" / "images")
valid_count = count_images(DATA_DIR / "valid" / "images")
test_count = count_images(DATA_DIR / "test" / "images")

print("Train images:", train_count)
print("Valid images:", valid_count)
print("Test images:", test_count)
print(yaml_path.read_text(encoding="utf-8"))

assert yaml_path.exists(), "Không tìm thấy data.yaml"
assert train_count > 0 and valid_count > 0 and test_count > 0, "Cấu trúc dataset chưa đúng"


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: đếm ảnh trong train/valid/test
# 
# Cell đếm số ảnh của từng split để xác nhận RT-DETR-L dùng đúng dataset dự kiến. Số lượng này cần khớp với các notebook khác nếu muốn so sánh. Việc chỉ đếm ảnh chưa bảo đảm số bounding box giống nhau, vì nhãn có thể đã được lọc ở một notebook; do đó phần so sánh còn đối chiếu số instance test.
# 

# ## 3. Cấu hình train RT-DETR-L

# In[5]:


# RT-DETR-L khá nặng nên dùng 1 GPU để tránh lỗi DDP và giảm rủi ro timeout
GPU_COUNT = torch.cuda.device_count() if torch.cuda.is_available() else 0
DEVICE = 0 if GPU_COUNT >= 1 else "cpu"
BATCH = 4 if GPU_COUNT >= 1 else 2
WORKERS = 2 if GPU_COUNT >= 1 else 0

TRAIN_CFG = {
    "model": "rtdetr-l.pt",
    "data": str(yaml_path),
    "epochs": 10,
    "imgsz": 640,
    "batch": BATCH,
    "device": DEVICE,
    "project": str(PROJECT_DIR),
    "name": RUN_NAME,
    "exist_ok": True,
    "workers": WORKERS,
    "seed": SEED,
    "patience": 3,
    "save_period": 1,
    "plots": True,
    "amp": True,
    "cache": False,

    # Cấu hình tối ưu cho mô hình RT-DETR-L
    "optimizer": "AdamW",
    "lr0": 0.0001,
    "lrf": 0.01,
    "weight_decay": 0.0001,
    "warmup_epochs": 2,
    "cos_lr": True,

    # Augmentation mức vừa phải vì train set đã được augment từ Roboflow
    "flipud": 0.0,
    "fliplr": 0.5,
    "degrees": 5.0,
    "translate": 0.05,
    "scale": 0.3,
    "hsv_h": 0.010,
    "hsv_s": 0.45,
    "hsv_v": 0.25,
}

print("DEVICE:", DEVICE)
print("BATCH:", BATCH)
print("WORKERS:", WORKERS)
for k, v in TRAIN_CFG.items():
    print(f"{k}: {v}")


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: cấu hình huấn luyện RT-DETR-L
# 
# Cell đặt model `rtdetr-l.pt`, số epoch, kích thước ảnh, batch, optimizer (thuật toán tối ưu), learning rate và augmentation (tăng cường dữ liệu). RT-DETR-L sử dụng Transformer nên chi phí bộ nhớ/tính toán khác YOLO; cấu hình 10 epoch phản ánh giới hạn tài nguyên/thời gian của thí nghiệm.
# 
# Vì YOLO được train 80 epoch còn RT-DETR-L chỉ 10 epoch, kết quả sau này là so sánh các mô hình đã chạy trong dự án, chưa phải đối chứng kiến trúc hoàn toàn công bằng. Cần ghi rõ ngân sách huấn luyện thay vì kết luận RT-DETR-L vốn kém hơn.
# 

# In[6]:


# Chỉ huấn luyện khi người dùng chủ động bật biến môi trường.
RUN_TRAINING = os.environ.get("RUN_TRAINING", "0") == "1"
if RUN_TRAINING:
    _cfg = TRAIN_CFG.copy()
    model_name = _cfg.pop("model")
    model = RTDETR(model_name)

    start = time.time()
    results = model.train(**_cfg)
    elapsed_hours = (time.time() - start) / 3600
    print(f"Training completed in {elapsed_hours:.2f} hours")
else:
    print(
        "Bỏ qua huấn luyện để tránh vô tình train RT-DETR-L trên CPU. "
        "Đặt RUN_TRAINING=1 nếu thực sự muốn huấn luyện lại."
    )


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: huấn luyện RT-DETR-L
# 
# Cell khởi tạo từ pretrained weights (trọng số tiền huấn luyện) và gọi quá trình train. Output gồm loss, metric theo epoch và đường dẫn lưu checkpoint. `best.pt` là trọng số tốt nhất theo validation; `last.pt` là trạng thái ở epoch cuối.
# 
# Không chạy lại cell này khi đang cận deadline nếu checkpoint và output đã có. Kết quả train cần được đọc cùng learning curve (đường cong học) để biết mô hình đã hội tụ hay vẫn còn xu hướng cải thiện sau epoch 10.
# 

# In[7]:


# Chỉ bật biến này khi muốn train tiếp từ checkpoint last.pt
#RESUME_FROM_LAST = False

#last_ckpt = PROJECT_DIR / RUN_NAME / "weights" / "last.pt"
#print("last_ckpt:", last_ckpt)
#print("exists:", last_ckpt.exists())

#if RESUME_FROM_LAST:
    #if not last_ckpt.exists():
        #raise FileNotFoundError(last_ckpt)
    #model = RTDETR(str(last_ckpt))
    #model.train(resume=True)


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: resume tùy chọn
# 
# Cell được chú thích để chỉ dùng khi muốn resume (tiếp tục huấn luyện) từ `last.pt`. Việc để ở trạng thái không chạy giúp tránh vô tình train lại và ghi đè kết quả. Resume giữ optimizer state (trạng thái bộ tối ưu) và lịch learning rate nếu checkpoint đầy đủ; nạp `best.pt` để inference không đồng nghĩa với resume huấn luyện.
# 

# ## 4. Xem kết quả train

# In[8]:


# Đọc file results.csv để xem các chỉ số sau khi train
run_dir = PROJECT_DIR / RUN_NAME
results_csv = run_dir / "results.csv"

if results_csv.exists():
    df = pd.read_csv(results_csv)
    display(df.tail())
else:
    print("Không tìm thấy results.csv:", results_csv)


# <!-- CELL_EXPLANATION -->
# #### Giải thích biểu đồ: kết quả theo epoch của RT-DETR-L
# 
# Cell đọc `results.csv` và hiển thị/vẽ các training metrics (chỉ số huấn luyện), validation metrics và loss theo epoch. Trục X là epoch; trục Y thay đổi theo từng biểu đồ. Loss giảm và mAP tăng là tín hiệu tích cực; nếu validation còn tăng ở epoch cuối thì mô hình có thể chưa hội tụ hoàn toàn.
# 
# Với chỉ 10 epoch, đường cong ngắn hơn nhiều so với YOLO 80 epoch. Vì vậy không nên so vị trí điểm cuối trên đồ thị như thể hai mô hình có cùng thời gian học; đồ thị chủ yếu chứng minh diễn biến của riêng RT-DETR-L và hỗ trợ nhận định còn dư địa cải thiện nếu có thêm thời gian.
# 

# ## 5. Đánh giá trên tập test

# In[9]:


# Đánh giá best.pt trên test set
best_pt = run_dir / "weights" / "best.pt"
last_pt = run_dir / "weights" / "last.pt"

print("best_pt:", best_pt, best_pt.exists())
print("last_pt:", last_pt, last_pt.exists())

if not best_pt.exists():
    raise FileNotFoundError(best_pt)

eval_model = RTDETR(str(best_pt))

test_results = eval_model.val(
    data=str(yaml_path),
    split="test",
    imgsz=640,
    batch=BATCH,
    device=DEVICE,
    project=str(PROJECT_DIR),
    name="eval_test_rtdetr_l_10ep",
    exist_ok=True,
    plots=True,
)

print(test_results)


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: đánh giá RT-DETR-L trên test
# 
# Cell nạp `best.pt` rồi tính Precision, Recall, mAP@0.5 và mAP@0.5:0.95 trên test. Kết quả hiện có khoảng P=0,898, R=0,881, mAP@0.5=0,909 và mAP@0.5:0.95=0,558. Metric theo lớp cho thấy `smoke` khó hơn `phone`, nhất quán với tỷ lệ vật thể nhỏ trong EDA.
# 
# Output đếm 1.356 instance, nhiều hơn test YOLO đã lọc 5 khung cực nhỏ. Chênh lệch tập nhãn này nhỏ nhưng phải được nêu trong so sánh. Kết quả chỉ phản ánh checkpoint RT-DETR-L sau 10 epoch, không phải giới hạn tối đa của kiến trúc.
# 

# In[10]:


# Dự đoán thử một số ảnh trong test set
sample_imgs = glob.glob(str(DATA_DIR / "test" / "images" / "*"))[:12]
print("Sample images:", len(sample_imgs))

if sample_imgs:
    pred_results = eval_model.predict(
        source=sample_imgs,
        imgsz=640,
        conf=0.35,
        device=DEVICE,
        save=True,
        project=str(PROJECT_DIR),
        name="predict_test_rtdetr_l_10ep",
        exist_ok=True,
    )
    print("Predict done")
else:
    print("Không có ảnh test để predict")


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: trực quan hóa dự đoán RT-DETR-L
# 
# Cell chọn 12 ảnh test, chạy inference và vẽ bounding box có confidence threshold (ngưỡng tin cậy) 0,35. Ngưỡng thấp hơn giúp tăng Recall nhưng có thể tăng false positive; ngưỡng cao hơn làm điều ngược lại.
# 
# Khi xem ảnh cần chú ý vật thể nhỏ, che khuất, khung trùng và nhầm lớp. Phần trực quan dùng để giải thích kiểu lỗi, còn kết luận định lượng phải dựa trên toàn bộ test. Mẫu ngẫu nhiên hạn chế việc chỉ chọn các ảnh dự đoán đẹp.
# 

# In[11]:


# Benchmark tốc độ xử lý trên một số ảnh test
bench_imgs = glob.glob(str(DATA_DIR / "test" / "images" / "*"))[:50]
print("Benchmark images:", len(bench_imgs))

if bench_imgs:
    _ = eval_model.predict(bench_imgs[0], imgsz=640, conf=0.35, device=DEVICE, verbose=False)
    start = time.time()
    for img in bench_imgs:
        _ = eval_model.predict(img, imgsz=640, conf=0.35, device=DEVICE, verbose=False)
    elapsed = time.time() - start
    ms_per_frame = elapsed / len(bench_imgs) * 1000
    fps = 1000 / ms_per_frame
    print(f"Total time: {elapsed:.2f}s")
    print(f"Average: {ms_per_frame:.2f} ms/frame")
    print(f"FPS: {fps:.2f}")
else:
    print("Không có ảnh để benchmark")


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: benchmark tốc độ RT-DETR-L
# 
# Cell đo thời gian inference tuần tự trên 50 ảnh và quy đổi thành FPS. Kết quả khoảng 51,11 ms/ảnh, tương đương 19,57 FPS trong môi trường chạy. Đây là tốc độ thấp hơn YOLOv8m của dự án nhưng nhanh hơn Faster R-CNN.
# 
# RT-DETR mang tên real-time (thời gian thực), nhưng “thời gian thực” phụ thuộc phần cứng và yêu cầu FPS của hệ thống. Benchmark giữa notebook có khác cách đo, nên chỉ diễn giải là kết quả quan sát trong thí nghiệm, không phải so sánh chuẩn hóa tuyệt đối.
# 

# ## 6. Gom output cần tải về

# In[12]:


# Gom các file quan trọng vào final_outputs để tải về dễ hơn
FINAL_DIR = WORK_DIR / "final_outputs"
FINAL_DIR.mkdir(exist_ok=True)

def copy_if_exists(src, dst_dir=FINAL_DIR, new_name=None):
    src = Path(src)
    if src.exists():
        dst = dst_dir / (new_name if new_name else src.name)
        shutil.copy2(src, dst)
        print("Copied:", dst)
    else:
        print("Missing:", src)

copy_if_exists(best_pt, new_name="best_rtdetr_l_v3_cctv_10ep.pt")
copy_if_exists(last_pt, new_name="last_rtdetr_l_v3_cctv_10ep.pt")

for fname in [
    "results.csv",
    "args.yaml",
    "confusion_matrix.png",
    "confusion_matrix_normalized.png",
    "PR_curve.png",
    "F1_curve.png",
    "P_curve.png",
    "R_curve.png",
    "results.png",
]:
    copy_if_exists(run_dir / fname)

for d in [
    run_dir,
    PROJECT_DIR / "eval_test_rtdetr_l_10ep",
    PROJECT_DIR / "predict_test_rtdetr_l_10ep",
]:
    if d.exists():
        zip_path = shutil.make_archive(str(FINAL_DIR / d.name), "zip", d)
        print("Zipped:", zip_path)
    else:
        print("Missing dir:", d)

print("Final outputs:")
for p in FINAL_DIR.iterdir():
    print("-", p.name)


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: thu thập checkpoint và đóng gói kết quả
# 
# Cell tập hợp `best.pt`, `last.pt`, `results.csv`, biểu đồ và các tệp liên quan, sau đó tạo ZIP (tệp nén) để tải/lưu. Việc đóng gói giúp bảo toàn bằng chứng thí nghiệm mà không train lại. Cần kiểm tra ZIP không chứa API key, dataset quá lớn hoặc tệp tạm không cần thiết trước khi nộp.
# 

# In[13]:


# Dataset cục bộ là dữ liệu gốc của đồ án và tuyệt đối không được xóa.
DELETE_DATASET_BEFORE_COMMIT = False

if DELETE_DATASET_BEFORE_COMMIT and DATA_DIR.exists():
    shutil.rmtree(DATA_DIR)
    print("Deleted:", DATA_DIR)
else:
    print("Dataset cleanup skipped or already deleted")

print("Working directory:")
for p in WORK_DIR.iterdir():
    print("-", p.name)


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: dọn dataset trên môi trường Kaggle
# 
# Cell xóa bản dataset tải tạm trước khi Save Version (lưu phiên bản) trên Kaggle nhằm giảm dung lượng output. Đây là thao tác dành cho môi trường notebook trực tuyến, không ảnh hưởng checkpoint nếu các tệp cần thiết đã được sao lưu. Không nên chạy cell này trên thư mục dự án cục bộ nếu chưa xác nhận đường dẫn; dữ liệu gốc cần được giữ trong `data/` của bản nộp.
# 
