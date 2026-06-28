#!/usr/bin/env python
# coding: utf-8

# Chạy từ bất kỳ thư mục nào: python yolo8m_training.py
# Huấn luyện lại (rất nặng): đặt biến môi trường RUN_TRAINING=1 trước khi chạy.

# # Nhận Diện Hành Vi Sử Dụng Điện Thoại & Hút Thuốc Lá
# ## Hệ thống phát hiện vi phạm qua Camera Giám Sát sử dụng YOLOv8m
# 
# **Dataset:** Roboflow `merged_cctv_closeup` **v3** — 28,140 ảnh sau augmentation | **Classes:** `dien_thoai` (0), `thuoc_la` (1)  
# **Mô hình:** YOLOv8m | **Target:** mAP@0.5 ≥ 75% | **Môi trường:** Kaggle GPU T4 ×2
# 
# ---
# ### Cấu trúc Notebook
# - **Phần 1**: Cài đặt & Tải dữ liệu v3
# - **Phần 2**: EDA - Phân tích dữ liệu khám phá
# - **Phần 3**: Tiền xử lý bổ sung
# - **Phần 4**: Huấn luyện YOLOv8m tối ưu cho Kaggle
# - **Phần 5**: Đánh giá & Dự đoán
# 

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
# - **YOLO (You Only Look Once - mô hình phát hiện một giai đoạn)**: dự đoán lớp và khung bao trong một lượt xử lý; bản dùng trong notebook là YOLOv8m, trong đó `m` là medium (kích thước trung bình).
# - **EDA (Exploratory Data Analysis - phân tích dữ liệu khám phá)**: kiểm tra phân bố, chất lượng và các đặc điểm của dữ liệu trước khi huấn luyện.
# - **Data augmentation (tăng cường dữ liệu)**: tạo biến thể ảnh khi huấn luyện, như lật, đổi màu hoặc ghép ảnh, nhằm tăng khả năng khái quát.
# - **Confusion matrix (ma trận nhầm lẫn)**: bảng/biểu đồ cho biết lớp thật bị dự đoán thành lớp nào.
# 

# ---
# ## PHẦN 1: CÀI ĐẶT & TẢI DỮ LIỆU

# In[1]:


# ─────────────────────────────────────────────
# 1.1  Import thư viện (cài bằng requirements.txt ở thư mục gốc)
# ─────────────────────────────────────────────
import os, sys, yaml, json, shutil, random, math, gc
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cv2
from PIL import Image
from tqdm.auto import tqdm

import torch
from ultralytics import YOLO

print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}:", torch.cuda.get_device_name(i))


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: cài đặt và kiểm tra môi trường
# 
# Cell này cài/nhập các thư viện cần thiết rồi in phiên bản Python, PyTorch, CUDA và tên GPU. Việc kiểm tra môi trường giúp xác nhận PyTorch có nhận GPU hay không trước khi huấn luyện; nếu CUDA không khả dụng, thời gian train (huấn luyện) sẽ tăng rất mạnh. `Ultralytics` là thư viện cung cấp triển khai YOLOv8, còn `seaborn` và `matplotlib` phục vụ trực quan hóa dữ liệu. Kết quả cell này là thông tin chẩn đoán môi trường, chưa phải kết quả chất lượng mô hình.
# 

# In[2]:


# ─────────────────────────────────────────────
# 1.2  Cấu hình đường dẫn
# ─────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR   = PROJECT_ROOT / "experiments" / "yolov8m"
DATA_DIR   = PROJECT_ROOT / "data" / "cctv_phone_smoking_yolo"
OUTPUT_DIR = BASE_DIR / "runs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATASET_VERSION = 3
PROJECT_NAME = "merged_cctv_closeup"
WORKSPACE_NAME = "trn-mnh-hng"
RUN_NAME = "yolov8m_v3_cctv_opt"

CLASS_NAMES = ["dien_thoai", "thuoc_la"]
CLASS_COLORS = {"dien_thoai": "#2196F3", "thuoc_la": "#FF5722"}

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("BASE_DIR  :", BASE_DIR)
print("DATA_DIR  :", DATA_DIR)
print("OUTPUT_DIR:", OUTPUT_DIR)
print("RUN_NAME  :", RUN_NAME)


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: cấu hình đường dẫn và khả năng tái lập
# 
# Cell khai báo thư mục dự án, thư mục dataset (tập dữ liệu), thư mục lưu biểu đồ và trọng số; đồng thời đặt random seed (hạt giống ngẫu nhiên) cho Python, NumPy và PyTorch. Seed giúp các thao tác ngẫu nhiên như chọn ảnh minh họa hoặc khởi tạo một số thành phần có xu hướng lặp lại được. Tuy nhiên, kết quả GPU vẫn có thể chênh lệch rất nhỏ do một số phép toán CUDA không hoàn toàn deterministic (tất định). Các đường dẫn được gom ở một nơi để giảm lỗi khi chuyển notebook sang máy khác.
# 

# In[3]:


# ─────────────────────────────────────────────
# 1.3  Tải dataset v3 từ Roboflow
# ─────────────────────────────────────────────

# Dataset đã được đóng gói trong thư mục data của đồ án.
yaml_path = DATA_DIR / "data.yaml"
if not yaml_path.exists():
    raise FileNotFoundError(
        f"Không tìm thấy dataset tại {DATA_DIR}. "
        "Hãy giữ nguyên thư mục data/cctv_phone_smoking_yolo."
    )
print(f"Sử dụng dataset cục bộ: {DATA_DIR}")
print("data.yaml:", yaml_path)


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: tải dataset từ Roboflow
# 
# Cell kết nối Roboflow, chọn đúng workspace/project/version (không gian làm việc/dự án/phiên bản) và tải dữ liệu ở định dạng YOLOv8. Dữ liệu tải về phải có các thư mục `train`, `valid`, `test` và tệp `data.yaml`. Không nên công khai API key (khóa truy cập) trong notebook hoặc đĩa nộp; nên đưa khóa vào biến môi trường/secret (vùng lưu bí mật) nếu cần chạy lại. Cell này chỉ chuẩn bị dữ liệu, không thực hiện huấn luyện.
# 

# In[4]:


# ─────────────────────────────────────────────
# 1.4  Kiểm tra cấu trúc thư mục & data.yaml
# ─────────────────────────────────────────────
yaml_path = DATA_DIR / "data.yaml"
with open(yaml_path) as f:
    data_cfg = yaml.safe_load(f)

print("Nội dung data.yaml:")
print(json.dumps(data_cfg, indent=2, ensure_ascii=False))
print()

for split in ["train", "valid", "test"]:
    img_dir = DATA_DIR / split / "images"
    lbl_dir = DATA_DIR / split / "labels"
    n_img = len(list(img_dir.glob("*.*"))) if img_dir.exists() else 0
    n_lbl = len(list(lbl_dir.glob("*.txt"))) if lbl_dir.exists() else 0
    print(f"[{split:5s}] images: {n_img:6,d} | labels: {n_lbl:6,d}")


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: kiểm tra cấu trúc và số lượng dữ liệu
# 
# Cell đọc `data.yaml` để xác nhận tên lớp, số lớp và đường dẫn của ba split (phần chia dữ liệu), sau đó đếm ảnh và tệp nhãn. Số ảnh và nhãn nên tương ứng; ảnh không có đối tượng có thể vẫn đi kèm tệp nhãn rỗng và được xem là negative/background image (ảnh âm/ảnh nền). Đây là bước kiểm tra tính toàn vẹn: nếu thiếu nhãn, sai tên lớp hoặc đường dẫn sai thì các phân tích EDA và quá trình train phía sau sẽ không đáng tin cậy.
# 

# ---
# ## PHẦN 2: EDA - PHÂN TÍCH DỮ LIỆU KHÁM PHÁ

# In[5]:


# ─────────────────────────────────────────────
# 2.0  Hàm tiện ích đọc toàn bộ annotations
# ─────────────────────────────────────────────
def load_annotations(data_dir: Path, splits=("train", "valid", "test")):
    """Đọc tất cả YOLO label files, trả về DataFrame."""
    records = []
    for split in splits:
        lbl_dir = data_dir / split / "labels"
        img_dir = data_dir / split / "images"
        if not lbl_dir.exists():
            continue
        for lbl_path in lbl_dir.glob("*.txt"):
            # Kích thước ảnh thực tế
            stem = lbl_path.stem
            img_path = None
            for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
                p = img_dir / (stem + ext)
                if p.exists():
                    img_path = p; break
            iw, ih = (640, 640)
            if img_path:
                try:
                    with Image.open(img_path) as im:
                        iw, ih = im.size
                except Exception:
                    pass

            with open(lbl_path) as f:
                lines = f.read().strip().splitlines()

            if not lines or lines == ['']:
                records.append(dict(
                    split=split, file=stem,
                    cls=-1, cx=np.nan, cy=np.nan,
                    bw=np.nan, bh=np.nan,
                    w_px=np.nan, h_px=np.nan,
                    area_px=np.nan, ar=np.nan,
                    img_w=iw, img_h=ih,
                    empty=True
                ))
                continue

            for line in lines:
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:5])
                w_px  = bw * iw
                h_px  = bh * ih
                area  = w_px * h_px
                ar    = w_px / h_px if h_px > 0 else np.nan
                records.append(dict(
                    split=split, file=stem,
                    cls=cls, cx=cx, cy=cy,
                    bw=bw, bh=bh,
                    w_px=w_px, h_px=h_px,
                    area_px=area, ar=ar,
                    img_w=iw, img_h=ih,
                    empty=False
                ))
    df = pd.DataFrame(records)
    df["class_name"] = df["cls"].map({0: "dien_thoai", 1: "thuoc_la", -1: "(background)"})
    return df

df_all = load_annotations(DATA_DIR)
df_obj = df_all[df_all["empty"] == False].copy()
print(f"Tổng bbox đọc được: {len(df_obj):,}")
df_obj.head()


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell EDA: chuyển nhãn YOLO thành bảng phân tích
# 
# Nhãn YOLO lưu mỗi bounding box (khung bao) dưới dạng `class_id, x_center, y_center, width, height`, đều là normalized coordinate (tọa độ chuẩn hóa) theo kích thước ảnh. Hàm trong cell đọc từng ảnh và nhãn, quy đổi chiều rộng/chiều cao khung sang pixel (điểm ảnh), tính tâm khung và gom thành DataFrame (bảng dữ liệu) để dễ thống kê.
# 
# Mỗi dòng của bảng tương ứng một đối tượng, không phải một ảnh. Tổng số dòng vì vậy chính là tổng số bounding box. Bảng này là nền tảng cho toàn bộ biểu đồ EDA sau đó; nếu số đối tượng ở đây bất thường thì cần kiểm tra nhãn trước khi train.
# 

# In[6]:


# ─────────────────────────────────────────────
# 2.1  Phân bố Class
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Phân bố Class", fontsize=16, fontweight="bold")

# Tổng thể
class_counts = df_obj["class_name"].value_counts()
bars = axes[0].bar(class_counts.index, class_counts.values,
                   color=[CLASS_COLORS.get(c, "gray") for c in class_counts.index],
                   edgecolor="white", linewidth=1.5)
for bar, v in zip(bars, class_counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
                 f"{v:,}\n({v/len(df_obj)*100:.1f}%)",
                 ha="center", va="bottom", fontsize=11)
axes[0].set_title("Tổng số bbox theo class")
axes[0].set_ylabel("Số bbox")
axes[0].set_ylim(0, class_counts.max() * 1.2)

# Theo split
split_class = df_obj.groupby(["split", "class_name"]).size().unstack(fill_value=0)
split_class = split_class.reindex(["train", "valid", "test"]).dropna()
split_class.plot(kind="bar", ax=axes[1],
                 color=[CLASS_COLORS[c] for c in split_class.columns],
                 edgecolor="white")
axes[1].set_title("Phân bố class theo split")
axes[1].set_ylabel("Số bbox")
axes[1].set_xlabel("")
axes[1].tick_params(axis='x', rotation=0)
axes[1].legend(title="Class")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "eda_01_class_distribution.png", dpi=150, bbox_inches="tight")
plt.show()


# <!-- CELL_EXPLANATION -->
# #### Giải thích biểu đồ EDA: phân bố lớp theo toàn bộ dữ liệu và từng split
# 
# Biểu đồ cột thứ nhất so sánh tổng số bounding box của hai class (lớp) `phone` và `smoke`; biểu đồ thứ hai tách số lượng theo train/valid/test. Trục ngang là lớp hoặc split, trục dọc là số khung bao. Cột càng cao nghĩa là lớp xuất hiện càng nhiều.
# 
# Khi đọc biểu đồ cần xem hai vấn đề: (1) class imbalance (mất cân bằng lớp) có quá lớn hay không và (2) tỷ lệ hai lớp giữa các split có nhất quán hay không. Dữ liệu cho thấy `smoke` nhiều hơn `phone`, nhưng cả hai lớp đều hiện diện ở ba split. Mất cân bằng vừa phải có thể làm mô hình thiên về lớp nhiều hơn; vì vậy phải xem thêm metric theo từng lớp thay vì chỉ nhìn mAP chung.
# 

# In[7]:


# ─────────────────────────────────────────────
# 2.2  Phân bố kích thước bbox (Width vs Height)
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Phân bố kích thước Bounding Box (pixel)", fontsize=16, fontweight="bold")

for ax, cls in zip(axes, ["dien_thoai", "thuoc_la"]):
    sub = df_obj[df_obj["class_name"] == cls]
    ax.scatter(sub["w_px"], sub["h_px"],
               alpha=0.15, s=8, color=CLASS_COLORS[cls])
    # Vẽ đường threshold small/large
    ax.axvline(32,  color="orange", linestyle="--", lw=1.2, label="Small threshold (32px)")
    ax.axhline(32,  color="orange", linestyle="--", lw=1.2)
    ax.axvline(96,  color="red",    linestyle="--", lw=1.2, label="Large threshold (96px)")
    ax.axhline(96,  color="red",    linestyle="--", lw=1.2)
    ax.set_xlabel("Width (px)")
    ax.set_ylabel("Height (px)")
    ax.set_title(f"{cls}  (n={len(sub):,})")
    ax.legend(fontsize=8)

    # Thống kê
    small = ((sub["w_px"] < 32) | (sub["h_px"] < 32)).sum()
    large = ((sub["w_px"] > 96) & (sub["h_px"] > 96)).sum()
    info = (f"Mean W: {sub['w_px'].mean():.0f}px\n"
            f"Mean H: {sub['h_px'].mean():.0f}px\n"
            f"Small (<32px): {small} ({small/len(sub)*100:.1f}%)\n"
            f"Large (>96px): {large} ({large/len(sub)*100:.1f}%)")
    ax.text(0.97, 0.97, info, transform=ax.transAxes,
            va="top", ha="right", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.8))

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "eda_02_bbox_size_scatter.png", dpi=150, bbox_inches="tight")
plt.show()


# <!-- CELL_EXPLANATION -->
# #### Giải thích biểu đồ EDA: chiều rộng–chiều cao của bounding box
# 
# Mỗi điểm biểu diễn một bounding box: trục X là width (chiều rộng) theo pixel, trục Y là height (chiều cao) theo pixel; màu phân biệt lớp. Hai đường ngưỡng 32 px và 96 px hỗ trợ nhận biết vật thể nhỏ/vừa theo quy ước gần với COCO (bộ dữ liệu chuẩn phổ biến).
# 
# Điểm tập trung gần góc trái là đối tượng nhỏ, vốn khó phát hiện vì chứa ít thông tin hình ảnh. Đám mây điểm kéo dài theo chiều dọc cho thấy nhiều khung cao và hẹp; các điểm cực nhỏ gần 0 có thể là nhãn lỗi hoặc gần như không học được. Biểu đồ này giải thích vì sao lớp `smoke` có thể có mAP@0.5:0.95 thấp hơn: nhiều đối tượng nhỏ khiến việc định vị khung chính xác ở IoU cao khó hơn.
# 

# - Mean W: Chiều rộng trung bình : Điện thoại 108px, thuốc lá 52px -> điện thoại rộng gấp đôi
# - Mean H: CHiều cao tb: Điện thoại gấp 3 lần

# In[8]:


# ─────────────────────────────────────────────
# 2.3  Heatmap vị trí bbox (center x, center y)
# ─────────────────────────────────────────────
from matplotlib.colors import LinearSegmentedColormap

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Heatmap vị trí bbox (cx, cy) — normalized [0,1]",
             fontsize=16, fontweight="bold")

BINS = 50
for ax, cls in zip(axes, ["dien_thoai", "thuoc_la"]):
    sub = df_obj[df_obj["class_name"] == cls].dropna(subset=["cx", "cy"])
    h, xedge, yedge = np.histogram2d(sub["cx"], sub["cy"],
                                      bins=BINS, range=[[0,1],[0,1]])
    # Smooth
    from scipy.ndimage import gaussian_filter
    h_smooth = gaussian_filter(h.T, sigma=1.5)
    cmap = LinearSegmentedColormap.from_list(
        "", ["white", CLASS_COLORS[cls]])
    im = ax.imshow(h_smooth, extent=[0,1,1,0], origin="upper",
                   cmap=cmap, aspect="auto")
    plt.colorbar(im, ax=ax, label="Mật độ")
    ax.set_title(f"{cls}")
    ax.set_xlabel("Center X (normalized)")
    ax.set_ylabel("Center Y (normalized)")
    ax.axhline(0.5, color="gray", lw=0.8, linestyle=":")
    ax.axvline(0.5, color="gray", lw=0.8, linestyle=":")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "eda_03_bbox_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()


# <!-- CELL_EXPLANATION -->
# #### Giải thích biểu đồ EDA: heatmap vị trí tâm đối tượng
# 
# Heatmap (bản đồ nhiệt) đếm mật độ tâm bounding box trên mặt phẳng ảnh đã chuẩn hóa về 0–1. Trục X chạy từ trái sang phải, trục Y từ trên xuống dưới; vùng sáng/nóng là nơi đối tượng xuất hiện thường xuyên. Gaussian smoothing (làm mượt Gaussian) chỉ giúp biểu đồ dễ đọc, không thay đổi nhãn dùng để train.
# 
# Nếu vùng nóng tập trung mạnh ở một vị trí, mô hình có thể học location bias (thiên lệch vị trí), tức là dựa vào vị trí quen thuộc thay vì đặc trưng thật của vật thể. Với dữ liệu CCTV, sự tập trung quanh khu vực người ngồi/cầm điện thoại có thể hợp lý, nhưng cần thận trọng khi áp dụng cho camera có góc nhìn khác.
# 

# In[9]:


# ─────────────────────────────────────────────
# 2.4  Phân bố diện tích bbox (small/medium/large)
# ─────────────────────────────────────────────
def size_category(row):
    w, h = row["w_px"], row["h_px"]
    if w < 32 or h < 32:
        return "Small (<32²px)"
    elif w <= 96 and h <= 96:
        return "Medium (32²-96²px)"
    else:
        return "Large (>96²px)"

df_obj["size_cat"] = df_obj.apply(size_category, axis=1)
cat_order = ["Small (<32²px)", "Medium (32²-96²px)", "Large (>96²px)"]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Phân bố kích thước đối tượng theo category",
             fontsize=16, fontweight="bold")

for ax, cls in zip(axes, ["dien_thoai", "thuoc_la"]):
    sub = df_obj[df_obj["class_name"] == cls]
    counts = sub["size_cat"].value_counts().reindex(cat_order, fill_value=0)
    colors_pie = ["#FF9800", "#4CAF50", "#2196F3"]
    wedges, texts, autotexts = ax.pie(
        counts.values, labels=counts.index,
        autopct="%1.1f%%", colors=colors_pie,
        startangle=140, pctdistance=0.8
    )
    for at in autotexts:
        at.set_fontsize(10)
    ax.set_title(f"{cls}  (n={len(sub):,})")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "eda_04_size_category.png", dpi=150, bbox_inches="tight")
plt.show()


# <!-- CELL_EXPLANATION -->
# #### Giải thích biểu đồ EDA: tỷ lệ vật thể nhỏ, vừa và lớn
# 
# Cell phân nhóm bounding box theo diện tích pixel thành small/medium/large (nhỏ/vừa/lớn), sau đó vẽ biểu đồ tròn cho từng lớp. Tỷ lệ phần trăm trong mỗi lát cho biết cơ cấu kích thước, không phải độ chính xác của mô hình.
# 
# Điểm quan trọng là lớp `smoke` có tỷ lệ vật thể nhỏ cao hơn đáng kể lớp `phone`. Đối tượng càng nhỏ thì càng dễ mất chi tiết sau khi resize (đổi kích thước) ảnh về 640×640. Kết quả này hỗ trợ lựa chọn augmentation (tăng cường dữ liệu) vừa phải, anchor/feature scale (khung neo/thang đặc trưng) phù hợp và giải thích chênh lệch metric giữa hai lớp.
# 

# In[10]:


# ─────────────────────────────────────────────
# 2.5  Phân bố Aspect Ratio
# ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 5))
fig.suptitle("Phân bố Aspect Ratio (Width/Height) theo class",
             fontsize=16, fontweight="bold")

for cls in ["dien_thoai", "thuoc_la"]:
    sub = df_obj[(df_obj["class_name"] == cls) & df_obj["ar"].notna()]
    ar_clipped = sub["ar"].clip(0, 5)
    ax.hist(ar_clipped, bins=80, alpha=0.6,
            color=CLASS_COLORS[cls], label=cls, edgecolor="none")

ax.axvline(1.0, color="black", linestyle="--", lw=1.5, label="AR=1 (vuông)")
ax.set_xlabel("Aspect Ratio (W/H, clip tại 5)")
ax.set_ylabel("Số bbox")
ax.legend()

# Thống kê
for cls in ["dien_thoai", "thuoc_la"]:
    sub = df_obj[(df_obj["class_name"] == cls) & df_obj["ar"].notna()]
    print(f"{cls:12s} | median AR: {sub['ar'].median():.2f} "
          f"| mean AR: {sub['ar'].mean():.2f} "
          f"| AR<0.5: {(sub['ar']<0.5).sum()} ({(sub['ar']<0.5).mean()*100:.1f}%)")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "eda_05_aspect_ratio.png", dpi=150, bbox_inches="tight")
plt.show()


# <!-- CELL_EXPLANATION -->
# #### Giải thích EDA: aspect ratio của bounding box
# 
# Aspect ratio (tỷ lệ hình dạng) được tính bằng `width / height`: giá trị 1 là khung gần vuông, nhỏ hơn 1 là khung cao-hẹp, lớn hơn 1 là khung rộng-thấp. Cell tính trung vị, trung bình và tỷ lệ khung rất hẹp (`aspect ratio < 0,5`) cho từng lớp.
# 
# Phân bố rộng cho thấy hình dạng đối tượng đa dạng theo tư thế, góc camera và mức che khuất. Số lượng khung cao-hẹp đáng kể là hợp lý với điện thoại/cigarette ở một số góc nhìn, nhưng cũng làm bài toán hồi quy khung khó hơn. Trung vị thường đáng tin hơn trung bình khi có outlier (điểm ngoại lệ) rất rộng hoặc rất hẹp.
# 

# In[11]:


# ─────────────────────────────────────────────
# 2.6  Số bbox/ảnh
# ─────────────────────────────────────────────
bbox_per_img = df_obj.groupby(["split", "file"]).size().reset_index(name="n_bbox")

fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)
fig.suptitle("Số Bounding Box mỗi ảnh theo split",
             fontsize=16, fontweight="bold")

for ax, split in zip(axes, ["train", "valid", "test"]):
    sub = bbox_per_img[bbox_per_img["split"] == split]["n_bbox"]
    if len(sub) == 0:
        ax.set_visible(False); continue
    counts = sub.value_counts().sort_index()
    ax.bar(counts.index.astype(str), counts.values,
           color="#5C6BC0", edgecolor="white")
    ax.set_title(f"{split} (n_img={len(sub):,})")
    ax.set_xlabel("Số bbox")
    ax.set_ylabel("Số ảnh")
    ax.text(0.97, 0.97,
            f"Mean: {sub.mean():.2f}\nMax: {sub.max()}",
            transform=ax.transAxes, va="top", ha="right",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow"))

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "eda_06_bbox_per_image.png", dpi=150, bbox_inches="tight")
plt.show()


# <!-- CELL_EXPLANATION -->
# #### Giải thích EDA: số bounding box trên mỗi ảnh
# 
# Cell đếm số đối tượng trong từng ảnh và tóm tắt theo train/valid/test. Chỉ số này giúp biết ảnh thường chứa một hay nhiều đối tượng, đồng thời phát hiện ảnh có số lượng khung bất thường có thể do gắn nhãn trùng.
# 
# Nếu phần lớn ảnh chỉ có một đối tượng nhưng một số ảnh có rất nhiều khung, nên xem trực quan các ảnh đó. Phân bố giữa các split nên tương đối giống nhau; khác biệt lớn có thể tạo distribution shift (dịch chuyển phân bố), làm metric trên test không phản ánh đúng dữ liệu train.
# 

# In[12]:


# ─────────────────────────────────────────────
# 2.7  Hiển thị mẫu ảnh ngẫu nhiên + annotation
# ─────────────────────────────────────────────
def draw_boxes_on_image(img_path: Path, lbl_path: Path,
                        class_names=CLASS_NAMES, colors=CLASS_COLORS):
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]

    if lbl_path.exists():
        with open(lbl_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5: continue
                cls = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:5])
                x1 = int((cx - bw/2) * w)
                y1 = int((cy - bh/2) * h)
                x2 = int((cx + bw/2) * w)
                y2 = int((cy + bh/2) * h)
                name = class_names[cls] if cls < len(class_names) else str(cls)
                color_rgb = tuple(
                    int(colors[name].lstrip("#")[i:i+2], 16)
                    for i in (0, 2, 4)
                )
                cv2.rectangle(img, (x1,y1), (x2,y2), color_rgb, 2)
                cv2.putText(img, name, (x1, max(y1-4, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_rgb, 1)
    return img

# Lấy ngẫu nhiên 12 ảnh từ train
train_imgs = sorted((DATA_DIR / "train" / "images").glob("*.*"))
sample_imgs = random.sample(train_imgs, min(12, len(train_imgs)))

fig, axes = plt.subplots(3, 4, figsize=(20, 15))
fig.suptitle("Mẫu ảnh ngẫu nhiên từ tập Train (với annotation)",
             fontsize=16, fontweight="bold")

for ax, img_path in zip(axes.flat, sample_imgs):
    lbl_path = DATA_DIR / "train" / "labels" / (img_path.stem + ".txt")
    img_drawn = draw_boxes_on_image(img_path, lbl_path)
    ax.imshow(img_drawn)
    ax.axis("off")
    ax.set_title(img_path.name[:25], fontsize=8)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "eda_07_sample_images.png", dpi=120, bbox_inches="tight")
plt.show()


# <!-- CELL_EXPLANATION -->
# #### Giải thích EDA: hiển thị ảnh cùng nhãn thật
# 
# Cell chọn ngẫu nhiên một số ảnh rồi vẽ ground-truth bounding box (khung bao nhãn thật) và tên lớp. Đây là kiểm tra định tính quan trọng vì thống kê số không phát hiện được mọi lỗi, ví dụ khung lệch, nhãn sai lớp, khung quá rộng hoặc bỏ sót đối tượng.
# 
# Khi quan sát cần kiểm tra: khung có ôm sát vật thể không, màu/tên lớp có đúng không, vật thể rất nhỏ có còn nhìn thấy được không và cùng một đối tượng có bị gắn nhiều khung không. Các hình này minh họa dữ liệu đầu vào, chưa phải dự đoán của mô hình.
# 

# In[13]:


# ─────────────────────────────────────────────
# 2.8  Tóm tắt EDA
# ─────────────────────────────────────────────
print("=" * 60)
print("TÓM TẮT KẾT QUẢ EDA")
print("=" * 60)

for split in ["train", "valid", "test"]:
    sub = df_obj[df_obj["split"] == split]
    print(f"\n[{split.upper()}]")
    for cls in ["dien_thoai", "thuoc_la"]:
        c = sub[sub["class_name"] == cls]
        small = ((c["w_px"] < 32) | (c["h_px"] < 32)).sum()
        print(f"  {cls:12s}: {len(c):5,} bbox | "
              f"small={small} ({small/max(len(c),1)*100:.1f}%) | "
              f"mean W={c['w_px'].mean():.0f}px H={c['h_px'].mean():.0f}px")

print("\n  Cảnh báo:")
tiny = df_obj[(df_obj["class_name"] == "thuoc_la") & (df_obj["w_px"] < 3)]
print(f"  - {len(tiny)} bbox thuoc_la có kích thước < 3px → cần loại bỏ")
bg_imgs = df_all[df_all["empty"] == True]
print(f"  - {len(bg_imgs)} ảnh background (label rỗng) → rất ít, nên bổ sung")
print("=" * 60)


# <!-- CELL_EXPLANATION -->
# #### Giải thích EDA tổng hợp và kiểm tra bất thường
# 
# Cell tổng hợp theo từng split và từng lớp: số bounding box, tỷ lệ vật thể nhỏ, chiều rộng/chiều cao trung bình; đồng thời đếm khung dưới 3 pixel và ảnh nền không có đối tượng. Kết quả cho thấy `smoke` có nhiều khung nhỏ hơn `phone`, đặc biệt ở valid/test, nên lớp này là phần khó của bài toán.
# 
# Các bounding box dưới 3 pixel hầu như không mang đủ tín hiệu để học và có thể làm nhiễu loss (hàm mất mát). Ba ảnh nền là hữu ích để mô hình học không phát hiện khi không có đối tượng, nhưng số lượng rất ít nên khả năng kiểm soát false positive (phát hiện nhầm dương tính) vẫn cần được đánh giá trong video thực tế.
# 

# ---
# ## PHẦN 3: TIỀN XỬ LÝ BỔ SUNG

# In[14]:


# ─────────────────────────────────────────────
# 3.1  Lọc bbox bất thường (< 3px)
# ─────────────────────────────────────────────
TINY_PX_THRESHOLD = 3  # pixel

def filter_tiny_boxes(data_dir: Path, splits=("train", "valid", "test"),
                      min_px=TINY_PX_THRESHOLD, img_size=640):
    """Loại bỏ bbox có width hoặc height < min_px pixels."""
    total_removed = 0
    for split in splits:
        lbl_dir = data_dir / split / "labels"
        if not lbl_dir.exists():
            continue
        removed_split = 0
        for lbl_path in lbl_dir.glob("*.txt"):
            with open(lbl_path) as f:
                lines = f.read().strip().splitlines()

            kept = []
            for line in lines:
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) < 5:
                    continue
                bw, bh = float(parts[3]), float(parts[4])
                w_px = bw * img_size
                h_px = bh * img_size
                if w_px >= min_px and h_px >= min_px:
                    kept.append(line)
                else:
                    removed_split += 1

            with open(lbl_path, "w") as f:
                f.write("\n".join(kept))

        total_removed += removed_split
        print(f"[{split:5s}] Đã loại bỏ {removed_split} bbox nhỏ")

    print(f"Tổng bbox đã loại bỏ: {total_removed}")
    return total_removed

n_removed = filter_tiny_boxes(DATA_DIR)
print(f"\n Lọc bbox xong. Đã loại {n_removed} bbox < {TINY_PX_THRESHOLD}px.")


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: lọc bounding box quá nhỏ
# 
# Cell loại các nhãn có chiều rộng hoặc chiều cao dưới 3 pixel, đồng thời sao lưu/ghi lại số lượng bị loại. Mục tiêu là giảm annotation noise (nhiễu nhãn) từ những đối tượng gần như không thể quan sát sau khi ảnh được resize.
# 
# Tổng cộng 31 khung bị loại ở ba split. Đây là thay đổi dữ liệu có chủ đích, vì vậy số instance (đối tượng) dùng khi đánh giá YOLO có thể ít hơn phiên bản dữ liệu hiện tại chưa lọc. Khi so sánh mô hình phải ghi rõ sai khác này; không nên diễn giải chênh lệch nhỏ về metric như ưu thế tuyệt đối nếu tập test không hoàn toàn giống nhau.
# 

# In[15]:


# ─────────────────────────────────────────────
# 3.2  Cập nhật & kiểm tra data.yaml
# ─────────────────────────────────────────────
yaml_path = DATA_DIR / "data.yaml"

with open(yaml_path) as f:
    cfg = yaml.safe_load(f)

# Đảm bảo đường dẫn tuyệt đối
cfg["path"]  = str(DATA_DIR)
cfg["train"] = "train/images"
cfg["val"]   = "valid/images"
cfg["test"]  = "test/images"
cfg["nc"]    = 2
cfg["names"] = CLASS_NAMES

with open(yaml_path, "w") as f:
    yaml.dump(cfg, f, allow_unicode=True, default_flow_style=False)

print("data.yaml sau khi cập nhật:")
with open(yaml_path) as f:
    print(f.read())


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: cập nhật `data.yaml`
# 
# Cell sửa đường dẫn train/valid/test trong `data.yaml` về đường dẫn tuyệt đối và kiểm tra lại tên lớp. Tệp YAML (định dạng cấu hình dễ đọc) là điểm Ultralytics dùng để tìm ảnh và nhãn. Đường dẫn tuyệt đối giảm lỗi khi chạy notebook từ thư mục khác, nhưng khi chuyển sang máy khác có thể cần cập nhật lại. Cell cũng xác nhận mapping (ánh xạ) lớp để tránh trường hợp ID 0/1 bị đảo.
# 

# In[16]:


# ─────────────────────────────────────────────
# 3.3  (Tùy chọn) Thêm ảnh background
# phần-background-thêm
# ─────────────────────────────────────────────
# Nếu có sẵn thư mục ảnh nền (không có người dùng điện thoại/hút thuốc),
# uncomment và chạy đoạn bên dưới để thêm vào tập train.

# BG_SOURCE = PROJECT_ROOT / "data" / "background_images"  # Tùy chọn
# TRAIN_IMG_DIR = DATA_DIR / "train" / "images"
# TRAIN_LBL_DIR = DATA_DIR / "train" / "labels"

# bg_imgs = list(BG_SOURCE.glob("*.jpg")) + list(BG_SOURCE.glob("*.png"))
# print(f"Tìm thấy {len(bg_imgs)} ảnh background")

# for bg_path in tqdm(bg_imgs[:1000], desc="Copy background images"):
#     dest_img = TRAIN_IMG_DIR / ("bg_" + bg_path.name)
#     dest_lbl = TRAIN_LBL_DIR / ("bg_" + bg_path.stem + ".txt")
#     shutil.copy2(bg_path, dest_img)
#     dest_lbl.write_text("")  # File label rỗng = background

# print(" Đã thêm ảnh background")
print("  Bỏ qua bước thêm background (chưa có dataset background).")
print("   Khuyến nghị: thêm 500-1000 ảnh background để giảm false positive.")


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: ảnh nền bổ sung (tùy chọn)
# 
# Cell dự kiến bổ sung background/negative images (ảnh nền/ảnh âm) không chứa điện thoại hoặc hành vi hút thuốc. Ảnh âm giúp giảm false positive (phát hiện nhầm) trong cảnh CCTV bình thường. Trong output hiện tại bước này đã được bỏ qua, nên dataset train không bị thay đổi bởi cell.
# 
# Khuyến nghị 500–1.000 ảnh chỉ là hướng cải tiến nếu còn thời gian và phải bảo đảm ảnh thật sự không chứa đối tượng mục tiêu. Vì đang cận deadline, không cần chạy lại train; phần này nên được trình bày như giới hạn và hướng phát triển, không phải thành phần đã dùng trong kết quả cuối.
# 

# ---
# ## PHẦN 4: HUẤN LUYỆN YOLOv8m

# In[17]:


# ─────────────────────────────────────────────
# 4.1  Cấu hình hyperparameters tối ưu cho Kaggle + CCTV
# ─────────────────────────────────────────────
# Mục tiêu:
# - Dùng dataset v3 đúng tỉ lệ 70/20/10.
# - Tránh mất tiến trình khi Kaggle timeout bằng save_period.
# - Giảm augmentation bị trùng/quá mạnh vì Roboflow đã augment sẵn.
# - Bỏ flip dọc vì camera giám sát không bị lật ngược.

NUM_GPUS = torch.cuda.device_count()
DEVICE = "0,1" if NUM_GPUS >= 2 else ("0" if NUM_GPUS == 1 else "cpu")
BATCH_SIZE = 32 if NUM_GPUS >= 2 else (16 if NUM_GPUS == 1 else 2)
WORKERS = 8 if NUM_GPUS >= 1 else 0

TRAIN_CFG = dict(
    # Model & data
    model    = "yolov8m.pt",          # Pretrained COCO weights
    data     = str(yaml_path),
    epochs   = 80,                    # v2 đã bão hòa ~epoch 50; 80 giúp an toàn hơn trong 12h Kaggle
    imgsz    = 640,
    batch    = BATCH_SIZE,
    device   = DEVICE,
    workers  = WORKERS,
    project  = str(OUTPUT_DIR),
    name     = RUN_NAME,
    exist_ok = True,

    # Kaggle safety / checkpoint
    save        = True,
    save_period = 10,                 # Lưu epoch checkpoint mỗi 10 epoch để resume nếu bị timeout
    patience    = 15,                 # Early stopping nếu không cải thiện, giảm nguy cơ chạy quá lâu
    amp         = True,               # Mixed precision, phù hợp T4, tăng tốc và giảm VRAM
    cache       = False,              # Tránh ngốn RAM với dataset lớn trên Kaggle

    # Optimizer
    optimizer       = "AdamW",
    lr0             = 0.001,
    lrf             = 0.01,
    weight_decay    = 0.0005,
    warmup_epochs   = 3,
    warmup_momentum = 0.8,
    cos_lr          = True,

    # Augmentation: nhẹ hơn vì Roboflow train đã augment 3x
    mosaic          = 0.8,            # Giữ mosaic để hỗ trợ vật thể nhỏ nhưng không quá mạnh
    mixup           = 0.05,
    copy_paste      = 0.05,
    close_mosaic    = 15,             # Tắt mosaic sớm ở cuối để bbox ổn định hơn
    hsv_h           = 0.015,
    hsv_s           = 0.50,
    hsv_v           = 0.30,
    flipud          = 0.0,            # CCTV không lật ngược
    fliplr          = 0.5,
    degrees         = 8.0,            # Roboflow đã xoay ±15°, nên giảm để tránh quá nhiễu
    translate       = 0.08,
    scale           = 0.40,

    # Misc
    seed    = SEED,
    deterministic = False,            # Tăng tốc nhẹ, không bắt buộc tái lập tuyệt đối
    verbose = True,
    plots   = True,
)

print("Cấu hình huấn luyện:")
for k, v in TRAIN_CFG.items():
    print(f"  {k:20s}: {v}")


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: khai báo cấu hình huấn luyện YOLOv8m
# 
# Cell gom các hyperparameter (siêu tham số) chính: 80 epoch, ảnh 640×640, batch 32, hai GPU, optimizer AdamW (thuật toán tối ưu có suy giảm trọng số) và cosine learning-rate schedule (lịch giảm tốc độ học dạng cosin). Mosaic, MixUp và Copy-Paste là các kỹ thuật augmentation (tăng cường dữ liệu bằng ghép/trộn ảnh).
# 
# Ảnh 640 là điểm cân bằng giữa chi tiết vật thể nhỏ và chi phí tính toán. Augmentation mạnh có thể tăng khả năng khái quát nhưng cũng có thể làm đối tượng nhỏ méo hoặc mất ngữ cảnh; vì vậy cấu hình phải được ghi nhận như một phần của thí nghiệm, không xem là mặc định đúng cho mọi dữ liệu.
# 

# In[18]:


# ─────────────────────────────────────────────
# 4.2  Khởi tạo mô hình & bắt đầu training / resume
# ─────────────────────────────────────────────
# Nếu lần chạy trước bị gián đoạn:
# - Giữ thư mục checkpoint trong experiments/yolov8m/runs
# - Đổi RESUME_TRAINING = True
# - Notebook sẽ tiếp tục từ weights/last.pt

RUN_TRAINING = os.environ.get("RUN_TRAINING", "0") == "1"
RESUME_TRAINING = os.environ.get("RESUME_TRAINING", "0") == "1"
run_dir = OUTPUT_DIR / RUN_NAME
last_ckpt = run_dir / "weights" / "last.pt"

if torch.cuda.is_available():
    torch.cuda.empty_cache()
gc.collect()

if not RUN_TRAINING:
    print(
        "Bỏ qua huấn luyện để tránh vô tình train 80 epoch. "
        "Đặt RUN_TRAINING=1 nếu thực sự muốn huấn luyện lại."
    )
    existing_best = run_dir / "weights" / "best.pt"
    model = YOLO(str(existing_best if existing_best.exists() else TRAIN_CFG["model"]))
    results = None
elif RESUME_TRAINING and last_ckpt.exists():
    print(f"Resume training từ checkpoint: {last_ckpt}")
    model = YOLO(str(last_ckpt))
    results = model.train(resume=True)
else:
    # Không dùng TRAIN_CFG.pop trực tiếp để tránh lỗi KeyError khi chạy lại cell
    _cfg = TRAIN_CFG.copy()
    weights = _cfg.pop("model")
    model = YOLO(weights)
    model.info()
    results = model.train(**_cfg)

print("\nTraining hoàn thành hoặc đã dừng theo early stopping!")
print("Run dir:", run_dir)
print("Best weights:", run_dir / "weights" / "best.pt")
print("Last weights:", run_dir / "weights" / "last.pt")


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: khởi tạo, train và resume YOLOv8m
# 
# Cell tải pretrained weights (trọng số tiền huấn luyện) `yolov8m.pt`, sau đó huấn luyện hoặc tiếp tục từ checkpoint tùy trạng thái thư mục chạy. Pretrained weights giúp mô hình bắt đầu từ đặc trưng thị giác đã học trên dữ liệu lớn, thường hội tụ nhanh hơn huấn luyện từ đầu.
# 
# Output cho thấy mô hình đã chạy đủ 80 epoch và lưu `best.pt`/`last.pt`; `best.pt` là checkpoint tốt nhất theo metric xác thực, còn `last.pt` là trạng thái epoch cuối. Các con số cuối cell thuộc tập validation, không phải test; kết luận cuối cần ưu tiên kết quả test ở cell đánh giá riêng.
# 

# In[19]:


# ─────────────────────────────────────────────
# 4.3  Xem biểu đồ training (loss, mAP)
# ─────────────────────────────────────────────
run_dir = OUTPUT_DIR / RUN_NAME

# Đọc results.csv
results_csv = run_dir / "results.csv"
if results_csv.exists():
    df_res = pd.read_csv(results_csv)
    df_res.columns = df_res.columns.str.strip()

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Training Curves - YOLOv8m v3", fontsize=16, fontweight="bold")

    plots = [
        ("train/box_loss", "Box Loss (Train)"),
        ("train/cls_loss", "Class Loss (Train)"),
        ("train/dfl_loss", "DFL Loss (Train)"),
        ("metrics/precision(B)", "Precision"),
        ("metrics/recall(B)", "Recall"),
        ("metrics/mAP50(B)", "mAP@0.5"),
    ]

    for ax, (col, title) in zip(axes.ravel(), plots):
        if col in df_res.columns:
            ax.plot(df_res[col].values, linewidth=2)
            ax.set_title(title, fontweight="bold")
            ax.set_xlabel("Epoch")
            ax.grid(alpha=0.3)
        else:
            ax.text(0.5, 0.5, f"Không có cột:\n{col}", ha="center", va="center")
            ax.axis("off")

    plt.tight_layout()
    plt.show()

    best_map50 = df_res["metrics/mAP50(B)"].max() if "metrics/mAP50(B)" in df_res.columns else None
    if best_map50 is not None:
        best_epoch = int(df_res["metrics/mAP50(B)"].idxmax()) + 1
        print(f"Best mAP@0.5: {best_map50:.4f} tại epoch {best_epoch}")
else:
    print("Chưa tìm thấy results.csv — hãy chạy training trước.")


# <!-- CELL_EXPLANATION -->
# #### Giải thích biểu đồ: đường cong huấn luyện YOLO
# 
# Sáu đồ thị biểu diễn loss (hàm mất mát) và metric theo epoch. Loss giảm thường cho thấy mô hình học tốt hơn; Precision, Recall, mAP tăng cho thấy chất lượng phát hiện cải thiện. Đường validation (xác thực) quan trọng để nhận biết overfitting (quá khớp): train tiếp tục tốt lên nhưng validation đứng yên hoặc xấu đi.
# 
# Output xác định mAP@0.5 tốt nhất khoảng epoch 36, trong khi huấn luyện kéo dài đến epoch 80. Điều này không có nghĩa các epoch sau vô ích, vì checkpoint tốt nhất được lưu tự động; tuy nhiên nó gợi ý early stopping (dừng sớm) có thể tiết kiệm thời gian ở lần chạy tương lai. Không nên chọn checkpoint dựa trên test để tránh test leakage (rò rỉ tập kiểm thử).
# 

# In[20]:


# ─────────────────────────────────────────────
# 4.4  Sao lưu model/checkpoint vào thư mục experiments/yolov8m
# ─────────────────────────────────────────────
# Cell này giúp bạn dễ tải best.pt / last.pt / toàn bộ kết quả sau khi train.
# Lưu ý: nếu notebook timeout ngay trong cell train, hãy mở output của Kaggle để lấy runs/...

run_dir = OUTPUT_DIR / RUN_NAME
weights_dir = run_dir / "weights"
best_weights = weights_dir / "best.pt"
last_weights = weights_dir / "last.pt"

if best_weights.exists():
    shutil.copy2(best_weights, BASE_DIR / f"best_{RUN_NAME}.pt")
    print("Đã copy best.pt →", BASE_DIR / f"best_{RUN_NAME}.pt")

if last_weights.exists():
    shutil.copy2(last_weights, BASE_DIR / f"last_{RUN_NAME}.pt")
    print("Đã copy last.pt →", BASE_DIR / f"last_{RUN_NAME}.pt")

if run_dir.exists():
    zip_base = BASE_DIR / f"{RUN_NAME}_outputs"
    zip_path = shutil.make_archive(str(zip_base), "zip", root_dir=str(run_dir))
    print("Đã nén toàn bộ run →", zip_path)
else:
    print("Chưa có thư mục run để sao lưu.")


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: sao lưu artifact huấn luyện
# 
# Cell sao chép checkpoint, biểu đồ và các artifact (tệp sản phẩm của thí nghiệm) quan trọng sang thư mục kết quả ổn định. Việc sao lưu giúp app và notebook so sánh không phụ thuộc thư mục chạy tạm của Ultralytics. Cần ưu tiên giữ `best.pt`, tệp `results.csv`, cấu hình huấn luyện và các hình đánh giá; đây là bằng chứng để tái lập kết quả mà không phải train lại.
# 

# ---
# ## PHẦN 5: ĐÁNH GIÁ & DỰ ĐOÁN

# In[21]:


# ─────────────────────────────────────────────
# 5.1  Load best model & đánh giá trên tập test v3
# ─────────────────────────────────────────────
run_dir = OUTPUT_DIR / RUN_NAME
best_weights = run_dir / "weights" / "best.pt"

if best_weights.exists():
    model_eval = YOLO(str(best_weights))
    metrics = model_eval.val(
        data=str(yaml_path),
        split="test",
        imgsz=640,
        batch=BATCH_SIZE,
        device=DEVICE,
        verbose=True,
        plots=True,
        save_json=True,
        project=str(OUTPUT_DIR),
        name="eval_test_v3",
        exist_ok=True,
    )

    print("\n" + "=" * 50)
    print("KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP TEST V3")
    print("=" * 50)
    box = metrics.box
    print(f"mAP@0.5      : {box.map50:.4f}")
    print(f"mAP@0.5:0.95 : {box.map:.4f}")
    print(f"Precision    : {box.mp:.4f}")
    print(f"Recall       : {box.mr:.4f}")

    print("\nPer-class mAP@0.5:")
    if hasattr(box, "ap50"):
        for i, cls in enumerate(CLASS_NAMES):
            print(f"  {cls:12s}: {box.ap50[i]:.4f}")

    target = 0.75
    status = "ĐẠT" if box.map50 >= target else "CHƯA ĐẠT"
    print(f"\nTarget mAP@0.5 ≥ {target:.0%}: {status} ({box.map50:.4f})")
else:
    print("Chưa tìm thấy best.pt — hãy chạy training trước (Phần 4).")


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: đánh giá YOLOv8m trên tập test
# 
# Cell nạp `best.pt` và chạy evaluation (đánh giá) đúng một lần trên test. Output cho biết số ảnh/instance, Precision, Recall, mAP@0.5, mAP@0.5:0.95 và metric theo lớp. mAP@0.5 cao cho thấy mô hình tìm đúng đối tượng ở mức chồng khít vừa phải; mAP@0.5:0.95 thấp hơn là bình thường vì yêu cầu định vị khung chính xác hơn.
# 
# Kết quả hiện có: mAP@0.5 khoảng 0,949 và mAP@0.5:0.95 khoảng 0,674. `phone` tốt hơn `smoke`, phù hợp với EDA: thuốc lá/hành vi hút thuốc có nhiều khung nhỏ. Đây là kết quả tốt nhất trong ba thí nghiệm hiện tại, nhưng YOLO được train 80 epoch và test đã lọc 5 khung cực nhỏ, nên cần nêu điều kiện này khi so sánh.
# 

# In[22]:


# ─────────────────────────────────────────────
# 5.2  Confusion Matrix
# ─────────────────────────────────────────────
cm_path = OUTPUT_DIR / "eval_test_v3" / "confusion_matrix_normalized.png"
if cm_path.exists():
    img_cm = Image.open(cm_path)
    plt.figure(figsize=(7, 6))
    plt.imshow(img_cm)
    plt.axis("off")
    plt.title("Confusion Matrix V3 (Normalized)", fontsize=14, fontweight="bold")
    plt.show()
else:
    print("Chưa tìm thấy confusion matrix. Hãy chạy cell đánh giá test trước.")


# <!-- CELL_EXPLANATION -->
# #### Giải thích biểu đồ: confusion matrix
# 
# Confusion matrix (ma trận nhầm lẫn) đối chiếu lớp thật và lớp dự đoán. Ô trên đường chéo là dự đoán đúng; ô ngoài đường chéo thể hiện nhầm `phone` thành `smoke`, nhầm ngược lại hoặc nhầm với background (nền). Nếu ma trận được normalized (chuẩn hóa), giá trị là tỷ lệ thay vì số lượng tuyệt đối.
# 
# Khi đọc biểu đồ, ngoài hai lớp cần chú ý hàng/cột background: dự đoán vật thể thành nền tương ứng bỏ sót, còn nền thành vật thể tương ứng phát hiện nhầm. Ma trận bổ sung thông tin mà mAP chung không thể hiện rõ lớp nào gây lỗi.
# 

# In[23]:


# ─────────────────────────────────────────────
# 5.3  Predict trên tập test & visualize kết quả
# ─────────────────────────────────────────────
test_img_dir = DATA_DIR / "test" / "images"
test_imgs    = sorted(test_img_dir.glob("*.*"))
sample_test  = random.sample(test_imgs, min(12, len(test_imgs)))

if best_weights.exists():
    preds = model_eval.predict(
        source=[str(p) for p in sample_test],
        imgsz=640,
        conf=0.25,
        iou=0.45,
        verbose=False,
    )

    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    fig.suptitle("Kết quả Predict trên tập Test (conf ≥ 0.25)",
                 fontsize=16, fontweight="bold")

    for ax, result in zip(axes.flat, preds):
        img_plot = result.plot(line_width=2, font_size=12)
        img_plot = cv2.cvtColor(img_plot, cv2.COLOR_BGR2RGB)
        ax.imshow(img_plot)
        n_det = len(result.boxes)
        ax.set_title(f"{Path(result.path).name[:22]} | {n_det} det", fontsize=8)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "predict_test_samples.png", dpi=120, bbox_inches="tight")
    plt.show()
else:
    print("  best.pt chưa tồn tại.")


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: trực quan hóa dự đoán trên ảnh test
# 
# Cell chọn 12 ảnh test, chạy inference (suy luận) và vẽ predicted bounding box (khung dự đoán), nhãn lớp cùng confidence score (độ tin cậy). Đây là đánh giá định tính để xem mô hình hoạt động trong các tình huống thực, như vật thể nhỏ, che khuất, ánh sáng yếu hoặc nhiều người.
# 
# Confidence cao không bảo đảm khung luôn đúng; cần so sánh vị trí với vật thể thật. Các ảnh đẹp không thay thế metric toàn tập, và việc chọn ngẫu nhiên giúp giảm cherry-picking (chỉ chọn ví dụ thuận lợi). Nên lưu thêm một số failure cases (trường hợp thất bại) nếu trình bày trước giảng viên.
# 

# In[24]:


# ─────────────────────────────────────────────
# 5.4  Benchmark tốc độ inference
# ─────────────────────────────────────────────
if best_weights.exists():
    import time

    # Warm-up
    dummy = test_imgs[:5]
    for _ in range(3):
        model_eval.predict(source=[str(p) for p in dummy],
                           imgsz=640, verbose=False)

    # Benchmark 50 ảnh
    bench_imgs = test_imgs[:50]
    t0 = time.perf_counter()
    model_eval.predict(source=[str(p) for p in bench_imgs],
                       imgsz=640, verbose=False)
    elapsed = time.perf_counter() - t0
    ms_per_frame = elapsed / len(bench_imgs) * 1000

    print(f"Benchmark inference ({len(bench_imgs)} ảnh):")
    print(f"  Tổng thời gian  : {elapsed*1000:.1f} ms")
    print(f"  Trung bình/frame: {ms_per_frame:.1f} ms")
    print(f"  FPS ước tính    : {1000/ms_per_frame:.1f}")
    status = " ĐẠT" if ms_per_frame <= 30 else " CHƯA ĐẠT"
    print(f"  Target ≤30ms    : {status}")


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: benchmark tốc độ YOLOv8m
# 
# Cell đo latency (độ trễ) trung bình trên 50 ảnh và quy đổi sang FPS. Kết quả khoảng 33,6 ms/ảnh, tương đương 29,8 FPS trong đúng môi trường đo hiện tại. Mục tiêu ≤30 ms chưa đạt nhẹ, nhưng tốc độ gần thời gian thực cho một luồng video khoảng 25–30 FPS.
# 
# Con số này phụ thuộc GPU, kích thước ảnh, warm-up (chạy làm nóng), tiền xử lý/hậu xử lý và cách lặp ảnh. Vì benchmark của ba notebook chưa dùng hoàn toàn cùng harness (quy trình đo), chỉ nên xem đây là so sánh thực nghiệm tương đối, không phải cam kết tốc độ trên mọi máy.
# 

# In[25]:


# ─────────────────────────────────────────────
# 5.5  Xuất kết quả cuối cùng
# ─────────────────────────────────────────────
if best_weights.exists():
    # Export ONNX (tùy chọn để deploy)
    # model_eval.export(format="onnx", imgsz=640, opset=11)

    # In tóm tắt file đầu ra
    print("=" * 50)
    print("FILES ĐẦU RA")
    print("=" * 50)
    output_files = [
        run_dir / "weights" / "best.pt",
        run_dir / "weights" / "last.pt",
        run_dir / "results.csv",
        OUTPUT_DIR / "train_curves.png",
        OUTPUT_DIR / "predict_test_samples.png",
    ]
    for f in output_files:
        exists = "✅" if f.exists() else "❌ (chưa tạo)"
        size = f"{f.stat().st_size/1e6:.1f} MB" if f.exists() else ""
        print(f"  {exists} {f.name:35s} {size}")

    print("\n Hoàn tất notebook!")


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: tổng hợp tệp đầu ra và xuất mô hình
# 
# Cell liệt kê các output (tệp đầu ra) quan trọng và cung cấp tùy chọn export ONNX (xuất sang định dạng trao đổi mô hình). ONNX giúp triển khai trên nhiều runtime (môi trường chạy) khác nhau, nhưng mô hình xuất phải được kiểm thử lại vì tốc độ/độ chính xác có thể thay đổi nhẹ.
# 
# Đối với bản nộp, cần giữ notebook có output, bản `.py`, `best.pt`, app và báo cáo. Nếu ONNX chưa được tạo/kiểm thử thì nên ghi là tùy chọn triển khai, không khẳng định đây là mô hình app đang dùng.
# 
