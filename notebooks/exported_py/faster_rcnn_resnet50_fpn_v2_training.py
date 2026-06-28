#!/usr/bin/env python
# coding: utf-8

# Chạy từ bất kỳ thư mục nào: python faster_rcnn_resnet50_fpn_v2_training.py
# Huấn luyện lại (rất nặng): đặt biến môi trường RUN_TRAINING=1 trước khi chạy.

# # Train Faster R-CNN ResNet50-FPN v2 trên dataset CCTV v3
# 
# Notebook này dùng Faster R-CNN ResNet50-FPN v2 để cải thiện kết quả so sánh với YOLOv8m và RT-DETR-L.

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
# - **Faster R-CNN (Faster Region-based Convolutional Neural Network - mạng tích chập phát hiện theo vùng hai giai đoạn)**: trước hết đề xuất vùng có đối tượng, sau đó phân loại và tinh chỉnh khung.
# - **Backbone (mạng trích xuất đặc trưng)**: mạng nền tạo đặc trưng từ ảnh; notebook dùng ResNet-50. **FPN (Feature Pyramid Network - mạng tháp đặc trưng)** kết hợp nhiều tỷ lệ để hỗ trợ vật thể lớn/nhỏ.
# - **RPN (Region Proposal Network - mạng đề xuất vùng)**: sinh các vùng nghi có đối tượng. **Anchor (khung neo)** là các khung mẫu theo kích thước/tỷ lệ để RPN tham chiếu.
# - **RoI (Region of Interest - vùng quan tâm)**: vùng đề xuất được đưa sang đầu phân loại và hồi quy khung.
# - **COCO format (định dạng chú thích COCO)**: định dạng JSON chứa ảnh, khung bao và category (danh mục/lớp).
# - **DataLoader (bộ nạp dữ liệu)**: gom mẫu thành batch và cấp dữ liệu cho mô hình.
# - **AMP (Automatic Mixed Precision - tính toán độ chính xác hỗn hợp)**: kết hợp số 16-bit và 32-bit để giảm bộ nhớ/tăng tốc trên GPU.
# - **Gradient accumulation (tích lũy gradient)**: cộng gradient qua nhiều batch nhỏ trước khi cập nhật trọng số, mô phỏng batch lớn hơn.
# - **Early stopping (dừng sớm)**: dừng huấn luyện khi metric không cải thiện sau một số epoch quy định.
# - **MAR (Mean Average Recall - độ bao phủ trung bình)**: recall trung bình theo các ngưỡng/thiết lập đánh giá.
# 

# In[1]:


# Import thư viện cần thiết (cài bằng requirements.txt ở thư mục gốc)
import sys


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: cài thư viện cho Faster R-CNN
# 
# Cell cài Roboflow, pycocotools (công cụ đọc/đánh giá định dạng COCO) và TorchMetrics (thư viện metric cho PyTorch). Faster R-CNN trong Torchvision dùng cấu trúc dữ liệu khác Ultralytics, nên cần bộ công cụ COCO và metric riêng. Đây là bước chuẩn bị môi trường, không thay đổi mô hình hoặc dữ liệu.
# 

# In[2]:


# Import thư viện
import os
import json
import time
import random
import shutil
import zipfile
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.transforms import functional as F

from torchmetrics.detection.mean_ap import MeanAveragePrecision


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: nhập các mô-đun cần thiết
# 
# Cell nhập PyTorch/Torchvision, thư viện xử lý ảnh, bảng dữ liệu, vẽ biểu đồ và các thành phần Faster R-CNN. Những mô-đun chính gồm backbone ResNet-50-FPN v2, FastRCNNPredictor (đầu phân loại/hồi quy khung) và AnchorGenerator (bộ sinh khung neo). Việc tập trung import ở đầu notebook giúp dễ kiểm tra phiên bản và phụ thuộc.
# 

# In[3]:


# Thiết lập đường dẫn và seed
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
YOLO_DATA_DIR = PROJECT_ROOT / "data" / "cctv_phone_smoking_yolo"
EXPERIMENT_DIR = PROJECT_ROOT / "experiments" / "faster_rcnn_resnet50_fpn_v2"
DATA_DIR = EXPERIMENT_DIR / "local_coco_annotations"
RUN_NAME = "fasterrcnn_resnet50fpn_v2_v3_cctv_10ep"
WORK_DIR = EXPERIMENT_DIR / "work_dirs" / RUN_NAME
FINAL_DIR = EXPERIMENT_DIR / "final_outputs"

DATA_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR.mkdir(parents=True, exist_ok=True)
FINAL_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEVICE)
print("gpu_count:", torch.cuda.device_count())


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: cấu hình seed, đường dẫn và device
# 
# Cell đặt random seed (hạt giống ngẫu nhiên), khai báo thư mục dữ liệu/kết quả và chọn GPU nếu có. Cấu hình tập trung giúp giảm sai đường dẫn và hỗ trợ tái lập. Faster R-CNN thường dùng nhiều bộ nhớ, vì vậy device và batch size phải được lựa chọn cùng nhau.
# 

# In[4]:


# Chuyển nhãn YOLO cục bộ sang COCO JSON mà không sao chép 28.140 ảnh.
def convert_yolo_split_to_coco(split: str) -> Path:
    image_dir = YOLO_DATA_DIR / split / "images"
    label_dir = YOLO_DATA_DIR / split / "labels"
    output_dir = DATA_DIR / split
    output_dir.mkdir(parents=True, exist_ok=True)
    output_json = output_dir / "_annotations.coco.json"

    if output_json.exists():
        return output_json
    if not image_dir.exists() or not label_dir.exists():
        raise FileNotFoundError(f"Thiếu dữ liệu YOLO tại {YOLO_DATA_DIR / split}")

    images = []
    annotations = []
    annotation_id = 1
    image_paths = sorted(
        path for path in image_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )

    for image_id, image_path in enumerate(image_paths, start=1):
        with Image.open(image_path) as image:
            width, height = image.size
        images.append(
            {"id": image_id, "file_name": image_path.name, "width": width, "height": height}
        )

        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            continue
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            class_id, cx, cy, box_w, box_h = map(float, parts)
            box_w_px = box_w * width
            box_h_px = box_h * height
            x_px = (cx - box_w / 2) * width
            y_px = (cy - box_h / 2) * height
            annotations.append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": int(class_id) + 1,
                    "bbox": [x_px, y_px, box_w_px, box_h_px],
                    "area": box_w_px * box_h_px,
                    "iscrowd": 0,
                }
            )
            annotation_id += 1

    coco = {
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": 1, "name": "dien_thoai"},
            {"id": 2, "name": "thuoc_la"},
        ],
    }
    output_json.write_text(json.dumps(coco, ensure_ascii=False), encoding="utf-8")
    return output_json


if not (YOLO_DATA_DIR / "data.yaml").exists():
    raise FileNotFoundError(
        f"Không tìm thấy dataset tại {YOLO_DATA_DIR}. "
        "Hãy giữ nguyên thư mục data/cctv_phone_smoking_yolo."
    )

for split_name in ["train", "valid", "test"]:
    converted_path = convert_yolo_split_to_coco(split_name)
    print(f"COCO {split_name}: {converted_path}")


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: tải dataset theo COCO format
# 
# Cell tải cùng dự án Roboflow nhưng ở COCO JSON format (định dạng COCO dạng JSON), phù hợp với pipeline (quy trình xử lý) Torchvision. Ảnh vẫn là dữ liệu CCTV của dự án; khác biệt là cách lưu nhãn. Cần xác nhận version và tên category để tránh vô tình so sánh trên bộ dữ liệu khác. API key nên được bảo vệ bằng secret/biến môi trường.
# 

# In[5]:


# Kiểm tra annotation và số lượng ảnh
for split in ["train", "valid", "test"]:
    ann_path = DATA_DIR / split / "_annotations.coco.json"
    img_dir = YOLO_DATA_DIR / split / "images"
    print(split, ann_path.exists(), img_dir.exists())

    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)
    print("images:", len(coco.get("images", [])), "annotations:", len(coco.get("annotations", [])))
    print("categories:", [cat.get("name") for cat in coco.get("categories", [])])


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: kiểm tra tệp chú thích COCO
# 
# Cell mở JSON và đếm `images`, `annotations`, `categories`. `images` là danh sách ảnh, `annotations` là các bounding box, còn `categories` ánh xạ ID sang tên lớp. Số annotation thường lớn hơn số ảnh vì một ảnh có thể có nhiều đối tượng.
# 
# Đây là bước kiểm tra tính toàn vẹn trước khi tạo Dataset. Nếu ID category của `phone`/`smoke` không đúng hoặc ảnh trong JSON không tồn tại, DataLoader sẽ lỗi hoặc mô hình học sai lớp.
# 

# In[6]:


# Dataset COCO, chỉ giữ 2 class cần nhận diện
ALLOWED_CLASS_NAMES = ["dien_thoai", "thuoc_la"]

class CocoDetectionDataset(Dataset):
    def __init__(self, image_dir, ann_file, train=False, max_images=None):
        self.image_dir = Path(image_dir)
        self.ann_file = Path(ann_file)
        self.train = train

        with open(self.ann_file, "r", encoding="utf-8") as f:
            coco = json.load(f)

        self.images = coco["images"]
        if max_images is not None:
            self.images = self.images[:max_images]

        self.categories = coco["categories"]
        self.annotations = coco["annotations"]

        kept_categories = [cat for cat in self.categories if cat["name"] in ALLOWED_CLASS_NAMES]
        kept_categories = sorted(kept_categories, key=lambda x: ALLOWED_CLASS_NAMES.index(x["name"]))

        self.cat_id_to_label = {cat["id"]: idx + 1 for idx, cat in enumerate(kept_categories)}
        self.label_to_name = {idx + 1: cat["name"] for idx, cat in enumerate(kept_categories)}

        self.valid_image_ids = {img["id"] for img in self.images}
        self.ann_by_image = defaultdict(list)

        for ann in self.annotations:
            if ann["image_id"] not in self.valid_image_ids:
                continue
            if ann.get("category_id") not in self.cat_id_to_label:
                continue
            self.ann_by_image[ann["image_id"]].append(ann)

    def __len__(self):
        return len(self.images)

    def _image_path(self, file_name):
        path = self.image_dir / file_name
        if path.exists():
            return path
        return self.image_dir / Path(file_name).name

    def __getitem__(self, idx):
        img_info = self.images[idx]
        image_id = img_info["id"]
        file_name = img_info["file_name"]
        image_path = self._image_path(file_name)

        image = Image.open(image_path).convert("RGB")
        width, height = image.size

        boxes = []
        labels = []
        areas = []
        iscrowd = []

        for ann in self.ann_by_image.get(image_id, []):
            x, y, w, h = ann["bbox"]
            x1 = max(0.0, float(x))
            y1 = max(0.0, float(y))
            x2 = min(float(width), float(x + w))
            y2 = min(float(height), float(y + h))

            if x2 <= x1 or y2 <= y1:
                continue
            if (x2 - x1) < 2 or (y2 - y1) < 2:
                continue

            boxes.append([x1, y1, x2, y2])
            labels.append(self.cat_id_to_label[ann["category_id"]])
            areas.append((x2 - x1) * (y2 - y1))
            iscrowd.append(int(ann.get("iscrowd", 0)))

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        areas = torch.as_tensor(areas, dtype=torch.float32)
        iscrowd = torch.as_tensor(iscrowd, dtype=torch.int64)

        if boxes.numel() == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            areas = torch.zeros((0,), dtype=torch.float32)
            iscrowd = torch.zeros((0,), dtype=torch.int64)

        image = F.to_tensor(image)

        # Augment nhẹ, không dùng flip dọc vì dữ liệu CCTV không phù hợp
        if self.train and boxes.shape[0] > 0:
            if random.random() < 0.5:
                image = F.hflip(image)
                boxes[:, [0, 2]] = width - boxes[:, [2, 0]]

            if random.random() < 0.25:
                factor = random.uniform(0.85, 1.15)
                image = F.adjust_brightness(image, factor)

            if random.random() < 0.25:
                factor = random.uniform(0.85, 1.15)
                image = F.adjust_contrast(image, factor)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([image_id], dtype=torch.int64),
            "area": areas,
            "iscrowd": iscrowd,
        }
        return image, target


def collate_fn(batch):
    return tuple(zip(*batch))


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: lớp Dataset tùy chỉnh
# 
# `CocoDetectionDataset` đọc ảnh và annotation COCO, lọc hai lớp cần thiết, chuyển bbox từ dạng `xywh` (góc trái, rộng, cao) sang `xyxy` (góc trái trên, góc phải dưới), rồi tạo target theo chuẩn Torchvision. Nhãn 0 được dành cho background (nền), còn hai lớp đối tượng được ánh xạ thành 1 và 2.
# 
# Cell cũng tạo `area` (diện tích khung), `iscrowd` (cờ vùng đông/khó tách) và `image_id`. Hàm `collate_fn` cần thiết vì mỗi ảnh có số bounding box khác nhau, nên không thể ghép target thành tensor hình chữ nhật thông thường.
# 

# In[7]:


# Tạo dataloader
MAX_TRAIN_IMAGES = None
MAX_VALID_IMAGES = None
MAX_TEST_IMAGES = None

train_dataset = CocoDetectionDataset(
    YOLO_DATA_DIR / "train" / "images",
    DATA_DIR / "train" / "_annotations.coco.json",
    train=True,
    max_images=MAX_TRAIN_IMAGES,
)
valid_dataset = CocoDetectionDataset(
    YOLO_DATA_DIR / "valid" / "images",
    DATA_DIR / "valid" / "_annotations.coco.json",
    train=False,
    max_images=MAX_VALID_IMAGES,
)
test_dataset = CocoDetectionDataset(
    YOLO_DATA_DIR / "test" / "images",
    DATA_DIR / "test" / "_annotations.coco.json",
    train=False,
    max_images=MAX_TEST_IMAGES,
)

NUM_CLASSES = len(ALLOWED_CLASS_NAMES) + 1
LABEL_TO_NAME = {1: "dien_thoai", 2: "thuoc_la"}

BATCH_SIZE = 2 if torch.cuda.is_available() else 1
ACCUM_STEPS = 2 if torch.cuda.is_available() else 1
NUM_WORKERS = 2 if torch.cuda.is_available() else 0

loader_kwargs = {
    "num_workers": NUM_WORKERS,
    "collate_fn": collate_fn,
    "pin_memory": torch.cuda.is_available(),
}
if NUM_WORKERS > 0:
    loader_kwargs["persistent_workers"] = True

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, **loader_kwargs)
valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False, **loader_kwargs)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, **loader_kwargs)

print("train:", len(train_dataset))
print("valid:", len(valid_dataset))
print("test:", len(test_dataset))
print("labels:", LABEL_TO_NAME)
print("num_classes:", NUM_CLASSES)
print("batch_size:", BATCH_SIZE)
print("accum_steps:", ACCUM_STEPS)


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: tạo DataLoader cho ba split
# 
# Cell khởi tạo Dataset/DataLoader cho train, valid và test, in số lượng ảnh, rồi đặt batch size phù hợp bộ nhớ GPU. Train được shuffle (xáo trộn) để giảm phụ thuộc thứ tự; valid/test không xáo trộn để đánh giá ổn định.
# 
# Batch vật lý là 2 ảnh và gradient accumulation (tích lũy gradient) là 2 bước, tạo effective batch size (kích thước lô hiệu dụng) gần 4 ảnh. `num_workers` điều khiển số tiến trình nạp dữ liệu; giá trị phù hợp giúp GPU ít phải chờ.
# 

# In[8]:


# Tạo model Faster R-CNN ResNet50-FPN v2
weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
model = fasterrcnn_resnet50_fpn_v2(
    weights=weights,
    min_size=640,
    max_size=640,
    box_score_thresh=0.05,
    box_nms_thresh=0.5,
    box_detections_per_img=100,
)

# Anchor nhỏ hơn để hỗ trợ vật thể nhỏ như thuốc lá
model.rpn.anchor_generator = AnchorGenerator(
    sizes=((8,), (16,), (32,), (64,), (128,)),
    aspect_ratios=((0.5, 1.0, 2.0),) * 5,
)

in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)
model.to(DEVICE)

print("model ready")


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: xây dựng Faster R-CNN ResNet50-FPN v2
# 
# Cell tải model pretrained trên COCO, thay đầu dự đoán thành 3 nhãn gồm background, `phone`, `smoke`, rồi tùy chỉnh anchor (khung neo) có kích thước từ 8 đến 128 pixel để chú ý vật thể nhỏ. `min_size/max_size=640` chuẩn hóa kích thước ảnh đầu vào gần thiết lập hai mô hình còn lại.
# 
# ResNet-50 là backbone (mạng trích xuất đặc trưng), FPN kết hợp nhiều tầng tỷ lệ, RPN đề xuất vùng và RoI head (đầu xử lý vùng quan tâm) phân loại/tinh chỉnh khung. Tùy chỉnh anchor nhỏ có cơ sở từ EDA, vì lớp `smoke` có nhiều bounding box nhỏ.
# 

# In[9]:


# Hàm đánh giá mAP
@torch.no_grad()
def evaluate_map(model, data_loader, device, max_batches=None):
    model.eval()
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=True)

    for batch_idx, (images, targets) in enumerate(data_loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        images = [img.to(device) for img in images]
        outputs = model(images)

        preds = []
        gts = []

        for output, target in zip(outputs, targets):
            preds.append({
                "boxes": output["boxes"].detach().cpu(),
                "scores": output["scores"].detach().cpu(),
                "labels": output["labels"].detach().cpu(),
            })
            gts.append({
                "boxes": target["boxes"].detach().cpu(),
                "labels": target["labels"].detach().cpu(),
            })

        metric.update(preds, gts)

    return metric.compute()


def metric_to_float(value):
    if hasattr(value, "item"):
        return float(value.item())
    return float(value)


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: hàm đánh giá mAP
# 
# Cell dùng TorchMetrics MeanAveragePrecision để gom prediction (dự đoán) và target (nhãn thật) trên toàn bộ DataLoader. Mô hình được chuyển sang `eval()` (chế độ đánh giá), tắt gradient để tiết kiệm bộ nhớ, rồi kết quả được đưa về CPU cho bộ metric.
# 
# Metric theo chuẩn COCO gồm mAP@0.5:0.95, mAP@0.5, mAP@0.75 và MAR. Do thư viện đánh giá khác Ultralytics, các con số rất gần về ý nghĩa nhưng quy trình tiền/hậu xử lý có thể khác; đây là một caveat (điểm cần thận trọng) trong so sánh.
# 

# In[10]:


# Train model. Mặc định bỏ qua để tránh vô tình train nhiều ngày trên CPU.
RUN_TRAINING = os.environ.get("RUN_TRAINING", "0") == "1"
EPOCHS = 10 if RUN_TRAINING else 0
if not RUN_TRAINING:
    print(
        "Bỏ qua huấn luyện Faster R-CNN. "
        "Đặt RUN_TRAINING=1 nếu thực sự muốn huấn luyện lại."
    )
LR = 0.0025
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0005
PATIENCE = 3

params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.SGD(params, lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[6, 8], gamma=0.1)

scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
use_amp = torch.cuda.is_available()

best_map50 = -1.0
bad_epochs = 0
history = []
start_time = time.time()

last_path = WORK_DIR / "last_fasterrcnn_resnet50fpn_v2_v3_cctv_10ep.pt"
best_path = WORK_DIR / "best_fasterrcnn_resnet50fpn_v2_v3_cctv_10ep.pt"
results_path = WORK_DIR / "results_fasterrcnn_resnet50fpn_v2_v3_cctv_10ep.csv"

for epoch in range(1, EPOCHS + 1):
    model.train()
    optimizer.zero_grad(set_to_none=True)

    epoch_loss = 0.0
    batch_count = 0
    step_count = 0

    for images, targets in train_loader:
        images = [img.to(DEVICE) for img in images]
        targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]

        with torch.cuda.amp.autocast(enabled=use_amp):
            loss_dict = model(images, targets)
            raw_loss = sum(loss for loss in loss_dict.values())
            loss = raw_loss / ACCUM_STEPS

        scaler.scale(loss).backward()

        batch_count += 1
        epoch_loss += float(raw_loss.detach().cpu())

        if batch_count % ACCUM_STEPS == 0 or batch_count == len(train_loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step_count += 1

        if batch_count % 200 == 0:
            print(f"epoch {epoch}/{EPOCHS} - batch {batch_count}/{len(train_loader)} - loss {epoch_loss / batch_count:.4f}")

    lr_scheduler.step()
    avg_loss = epoch_loss / max(batch_count, 1)

    val_metrics = evaluate_map(model, valid_loader, DEVICE, max_batches=None)
    val_map = metric_to_float(val_metrics["map"])
    val_map50 = metric_to_float(val_metrics["map_50"])
    val_mar100 = metric_to_float(val_metrics["mar_100"])

    row = {
        "epoch": epoch,
        "train_loss": avg_loss,
        "val_map": val_map,
        "val_map50": val_map50,
        "val_mar100": val_mar100,
        "lr": optimizer.param_groups[0]["lr"],
    }
    history.append(row)
    print(row)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "label_to_name": LABEL_TO_NAME,
        "num_classes": NUM_CLASSES,
        "metrics": row,
        "run_name": RUN_NAME,
    }
    torch.save(checkpoint, last_path)

    if val_map50 > best_map50:
        best_map50 = val_map50
        bad_epochs = 0
        shutil.copy(last_path, best_path)
        print("saved best:", best_map50)
    else:
        bad_epochs += 1

    pd.DataFrame(history).to_csv(results_path, index=False)

    if bad_epochs >= PATIENCE:
        print("early stop")
        break

elapsed_hours = (time.time() - start_time) / 3600
print(f"Training completed in {elapsed_hours:.2f} hours")
print("best_map50:", best_map50)


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: vòng lặp huấn luyện Faster R-CNN
# 
# Cell cấu hình SGD (stochastic gradient descent - hạ gradient ngẫu nhiên), learning rate, momentum (đà cập nhật), weight decay (suy giảm trọng số), lịch giảm learning rate và AMP. Loss của Faster R-CNN gồm loss phân loại, hồi quy khung, objectness (xác suất có đối tượng) và RPN box regression (hồi quy khung vùng đề xuất).
# 
# Sau mỗi epoch, mô hình được đánh giá trên validation và lưu checkpoint tốt nhất theo mAP@0.5. Early stopping với patience 3 dừng khi không cải thiện đủ lâu; lịch giảm learning rate ở epoch 6 và 8 giúp tinh chỉnh cuối quá trình. Notebook hiện dùng 10 epoch, nên ngân sách ngắn hơn YOLO 80 epoch.
# 

# In[11]:


# Đánh giá trên test set
best_path = WORK_DIR / "best_fasterrcnn_resnet50fpn_v2_v3_cctv_10ep.pt"
checkpoint = torch.load(best_path, map_location=DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)

test_metrics = evaluate_map(model, test_loader, DEVICE, max_batches=None)

summary = {
    "map": metric_to_float(test_metrics["map"]),
    "map_50": metric_to_float(test_metrics["map_50"]),
    "map_75": metric_to_float(test_metrics["map_75"]),
    "mar_100": metric_to_float(test_metrics["mar_100"]),
}

pd.DataFrame([summary]).to_csv(WORK_DIR / "test_metrics_fasterrcnn_resnet50fpn_v2_v3_cctv_10ep.csv", index=False)
print(summary)

if "map_per_class" in test_metrics:
    per_class_rows = []
    map_per_class = test_metrics["map_per_class"].detach().cpu().numpy().tolist()
    mar_per_class = test_metrics["mar_100_per_class"].detach().cpu().numpy().tolist()
    classes = test_metrics.get("classes", torch.arange(1, len(map_per_class) + 1))
    classes = classes.detach().cpu().numpy().tolist() if hasattr(classes, "detach") else classes

    for cls_id, cls_map, cls_mar in zip(classes, map_per_class, mar_per_class):
        cls_id = int(cls_id)
        per_class_rows.append({
            "label": cls_id,
            "class_name": LABEL_TO_NAME.get(cls_id, str(cls_id)),
            "map": cls_map,
            "mar_100": cls_mar,
        })

    per_class_df = pd.DataFrame(per_class_rows)
    per_class_df.to_csv(WORK_DIR / "test_metrics_per_class_fasterrcnn_resnet50fpn_v2_v3_cctv_10ep.csv", index=False)
    print(per_class_df)


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: đánh giá Faster R-CNN trên test
# 
# Cell nạp checkpoint tốt nhất và tính metric trên test. Kết quả hiện có mAP@0.5 khoảng 0,929 và mAP@0.5:0.95 khoảng 0,588; `phone` tốt hơn `smoke`. mAP@0.75 và MAR bổ sung thông tin về độ chính xác định vị và khả năng tìm đủ đối tượng.
# 
# Precision/Recall tổng không được lưu cùng dạng như Ultralytics nên bảng so sánh để trống thay vì tự suy diễn. Faster R-CNN đứng giữa YOLO và RT-DETR về hai mAP trong kết quả hiện tại, nhưng chỉ train 10 epoch và dùng evaluator (bộ đánh giá) TorchMetrics/COCO.
# 

# In[12]:


# Predict vài ảnh test
@torch.no_grad()
def predict_and_save(model, dataset, save_dir, device, n=12, score_thr=0.4):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    indices = list(range(len(dataset)))
    random.shuffle(indices)
    indices = indices[:n]

    for idx in indices:
        image_tensor, target = dataset[idx]
        output = model([image_tensor.to(device)])[0]

        image_np = (image_tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        image = Image.fromarray(image_np)
        draw = ImageDraw.Draw(image)

        boxes = output["boxes"].detach().cpu()
        scores = output["scores"].detach().cpu()
        labels = output["labels"].detach().cpu()

        for box, score, label in zip(boxes, scores, labels):
            if float(score) < score_thr:
                continue
            x1, y1, x2, y2 = box.tolist()
            name = LABEL_TO_NAME.get(int(label), str(int(label)))
            text = f"{name} {float(score):.2f}"
            draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
            draw.text((x1, max(0, y1 - 12)), text, fill="red")

        image.save(save_dir / f"pred_{idx}.jpg")

predict_dir = WORK_DIR / "predict_samples"
predict_and_save(model, test_dataset, predict_dir, DEVICE, n=12, score_thr=0.4)
print("saved:", predict_dir)


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: trực quan hóa dự đoán Faster R-CNN
# 
# Cell chọn 12 ảnh test, chạy inference và chỉ vẽ các khung có score (điểm tin cậy) từ 0,4. Mỗi khung hiển thị lớp và độ tin cậy, giúp quan sát lỗi bỏ sót, phát hiện nhầm, khung lệch và nhầm lớp.
# 
# Threshold (ngưỡng) 0,4 là lựa chọn hiển thị, không phải ngưỡng dùng để tính toàn bộ mAP. Hạ ngưỡng thường tăng số phát hiện và Recall nhưng cũng tăng false positive. Nên dùng hình minh họa cùng metric toàn tập để tránh kết luận từ vài mẫu thuận lợi.
# 

# In[13]:


# Benchmark tốc độ inference
@torch.no_grad()
def benchmark_model(model, dataset, device, n=100):
    model.eval()
    indices = list(range(len(dataset)))
    random.shuffle(indices)
    indices = indices[:min(n, len(indices))]

    for idx in indices[:10]:
        image, _ = dataset[idx]
        _ = model([image.to(device)])

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start = time.time()

    for idx in indices:
        image, _ = dataset[idx]
        _ = model([image.to(device)])

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    elapsed = time.time() - start
    avg_ms = elapsed / len(indices) * 1000
    fps = 1000 / avg_ms
    return avg_ms, fps

avg_ms, fps = benchmark_model(model, test_dataset, DEVICE, n=100)

benchmark_df = pd.DataFrame([{
    "model": "Faster R-CNN ResNet50-FPN v2",
    "avg_ms_per_image": avg_ms,
    "fps": fps,
}])
benchmark_df.to_csv(WORK_DIR / "benchmark_fasterrcnn_resnet50fpn_v2_v3_cctv_10ep.csv", index=False)
print(benchmark_df)


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: benchmark Faster R-CNN
# 
# Cell chạy warm-up 10 lượt, đồng bộ CUDA trước/sau phép đo, sau đó đo 100 ảnh ngẫu nhiên. Kết quả khoảng 120,66 ms/ảnh, tương đương 8,29 FPS, chậm nhất trong ba mô hình của dự án.
# 
# Độ trễ cao là đặc trưng thường gặp của two-stage detector (mô hình hai giai đoạn) vì phải đề xuất rồi xử lý vùng. Tuy vậy, số liệu còn phụ thuộc GPU và harness đo; Faster R-CNN dùng 100 ảnh trong khi YOLO/RT-DETR dùng 50, nên đây chưa phải benchmark hoàn toàn đồng nhất.
# 

# In[14]:


# Vẽ biểu đồ train
import matplotlib.pyplot as plt

results_path = WORK_DIR / "results_fasterrcnn_resnet50fpn_v2_v3_cctv_10ep.csv"
if results_path.exists():
    df = pd.read_csv(results_path)

    plt.figure(figsize=(8, 5))
    plt.plot(df["epoch"], df["train_loss"], marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Train loss")
    plt.title("Train loss")
    plt.grid(True)
    plt.savefig(WORK_DIR / "train_loss.png", dpi=150, bbox_inches="tight")
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(df["epoch"], df["val_map50"], marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("mAP@0.5")
    plt.title("Validation mAP@0.5")
    plt.grid(True)
    plt.savefig(WORK_DIR / "val_map50.png", dpi=150, bbox_inches="tight")
    plt.show()


# <!-- CELL_EXPLANATION -->
# #### Giải thích biểu đồ: train loss và validation mAP@0.5
# 
# Biểu đồ loss có trục X là epoch, trục Y là tổng hàm mất mát; xu hướng giảm cho thấy mô hình đang học. Biểu đồ validation mAP@0.5 cho biết khả năng tổng quát hóa trên dữ liệu không dùng cập nhật trọng số; điểm cao nhất quyết định checkpoint tốt nhất.
# 
# Nếu loss giảm nhưng validation mAP không tăng, mô hình có thể overfit (quá khớp) hoặc metric dao động do tập validation. Với 10 epoch, đường cong ngắn nên chỉ kết luận xu hướng trong phạm vi đã chạy, không khẳng định mô hình đã đạt cực đại.
# 

# In[15]:


# Gom output cần tải
FINAL_DIR.mkdir(parents=True, exist_ok=True)

files_to_copy = [
    WORK_DIR / "best_fasterrcnn_resnet50fpn_v2_v3_cctv_10ep.pt",
    WORK_DIR / "last_fasterrcnn_resnet50fpn_v2_v3_cctv_10ep.pt",
    WORK_DIR / "results_fasterrcnn_resnet50fpn_v2_v3_cctv_10ep.csv",
    WORK_DIR / "test_metrics_fasterrcnn_resnet50fpn_v2_v3_cctv_10ep.csv",
    WORK_DIR / "test_metrics_per_class_fasterrcnn_resnet50fpn_v2_v3_cctv_10ep.csv",
    WORK_DIR / "benchmark_fasterrcnn_resnet50fpn_v2_v3_cctv_10ep.csv",
    WORK_DIR / "train_loss.png",
    WORK_DIR / "val_map50.png",
]

for src in files_to_copy:
    if src.exists():
        shutil.copy(src, FINAL_DIR / src.name)
        print("copied:", src.name)
    else:
        print("missing:", src.name)

zip_path = FINAL_DIR / "predict_samples_fasterrcnn_resnet50fpn_v2_v3_cctv_10ep.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    predict_dir = WORK_DIR / "predict_samples"
    if predict_dir.exists():
        for file in predict_dir.glob("*.jpg"):
            zf.write(file, arcname=file.name)

run_zip = FINAL_DIR / "fasterrcnn_resnet50fpn_v2_v3_cctv_10ep.zip"
with zipfile.ZipFile(run_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    for file in WORK_DIR.rglob("*"):
        if file.is_file():
            zf.write(file, arcname=file.relative_to(WORK_DIR))

print("final_outputs:")
for file in sorted(FINAL_DIR.iterdir()):
    print(file.name)


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: thu thập và nén output Faster R-CNN
# 
# Cell tập hợp checkpoint tốt nhất, lịch sử huấn luyện, biểu đồ và tệp kết quả rồi tạo ZIP. Đây là bước bảo quản artifact (sản phẩm thí nghiệm) để nộp hoặc chuyển máy mà không train lại. Trước khi đóng gói cần kiểm tra đường dẫn, tránh đưa cả dataset hoặc tệp tạm làm đĩa nộp quá lớn.
# 

# In[16]:


# Dữ liệu cục bộ là dữ liệu gốc của đồ án và tuyệt đối không được xóa.
DELETE_DATASET_BEFORE_COMMIT = False

if DELETE_DATASET_BEFORE_COMMIT and DATA_DIR.exists():
    shutil.rmtree(DATA_DIR)
    print("deleted:", DATA_DIR)
else:
    print("dataset kept or already deleted")


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: dọn dữ liệu tạm trên Kaggle
# 
# Cell xóa dataset tải tạm trước khi lưu phiên bản notebook trên Kaggle để giảm dung lượng. Chỉ nên chạy trong môi trường tạm và sau khi đã sao lưu checkpoint/output. Với cấu trúc đồ án cục bộ, không cần chạy cell này; dữ liệu gốc trong thư mục `data/` phải được giữ nguyên.
# 
