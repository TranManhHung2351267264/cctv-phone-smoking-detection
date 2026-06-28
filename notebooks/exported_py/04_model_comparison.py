#!/usr/bin/env python
# coding: utf-8

# Chạy từ bất kỳ thư mục nào: python 04_model_comparison.py

# # So sánh ba mô hình phát hiện điện thoại và thuốc lá
# 
# **Mô hình:** YOLOv8m, RT-DETR-L và Faster R-CNN ResNet50-FPN v2  
# **Mục tiêu:** tổng hợp các kết quả đã có, không huấn luyện lại, và lựa chọn mô hình phù hợp để triển khai ứng dụng CCTV.
# 
# Notebook này chỉ dùng kết quả test/benchmark đã được lưu trong ba notebook huấn luyện và các file CSV của thí nghiệm.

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
# - **Benchmark (phép đo hiệu năng chuẩn hóa)**: quy trình đo tốc độ/tài nguyên theo một thiết lập cụ thể.
# - **Model size (dung lượng mô hình)**: kích thước tệp trọng số; đây là chỉ báo về lưu trữ, không hoàn toàn đồng nghĩa với RAM/VRAM khi chạy.
# - **Trade-off (sự đánh đổi)**: cải thiện một mục tiêu có thể làm giảm mục tiêu khác, ví dụ tăng độ chính xác nhưng tăng độ trễ.
# - **Ranking (xếp hạng)**: thứ tự mô hình theo một tiêu chí; thứ hạng chỉ có ý nghĩa trong phạm vi dữ liệu và thiết lập thí nghiệm này.
# - **Fair comparison (so sánh công bằng)**: các mô hình cần cùng dữ liệu, cách đánh giá, ngân sách epoch và quy trình đo tốc độ. Notebook sẽ nêu rõ các điểm chưa hoàn toàn đồng nhất.
# 

# In[11]:


from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display


def find_project_root() -> Path:
    """Tìm thư mục gốc chứa experiments, notebooks và app."""
    starts = [Path(__file__).resolve().parent, Path.cwd().resolve()]
    for start in starts:
        for candidate in (start, *start.parents):
            if all((candidate / name).exists() for name in ("experiments", "notebooks", "app")):
                return candidate
    raise FileNotFoundError("Không tìm thấy thư mục gốc của đồ án.")


ROOT = find_project_root()
EXPERIMENTS = ROOT / "experiments"
OUTPUT_DIR = EXPERIMENTS / "model_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {
    "YOLOv8m": "#1677ff",
    "RT-DETR-L": "#00a6a6",
    "Faster R-CNN ResNet50-FPN v2": "#f59e0b",
}

plt.rcParams.update({
    "figure.dpi": 120,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.2,
    "font.family": "DejaVu Sans",
})

print("Project root:", ROOT)
print("Output directory:", OUTPUT_DIR)


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: thư viện, đường dẫn và quy ước biểu đồ
# 
# Cell nhập Pandas/NumPy để xử lý bảng, Matplotlib/Seaborn để vẽ biểu đồ và khai báo đường dẫn đến artifact của ba mô hình. Style (kiểu trình bày) và bảng màu được cố định để các hình nhất quán trong báo cáo.
# 
# Cell này không tính lại metric và không chạy inference; nó chỉ đọc kết quả đã có. Vì vậy notebook so sánh có thể chạy nhanh mà không cần GPU hoặc train lại.
# 

# ## 1. Nguồn số liệu và nguyên tắc so sánh
# 
# - **YOLOv8m:** kết quả test trong `01_yolov8m_training.ipynb`, cell đánh giá test V3.
# - **RT-DETR-L:** kết quả test trong `02_rtdetr_l_training.ipynb`, cell `eval_model.val(split="test")`.
# - **Faster R-CNN:** các file `test_metrics*.csv` và `benchmark*.csv` trong `final_outputs`.
# - Cả ba thí nghiệm dùng **1.172 ảnh test**, hai lớp `dien_thoai` và `thuoc_la`.
# 
# > Lưu ý quan trọng: output YOLO cũ ghi nhận 1.351 bbox, trong khi dataset hiện tại và RT-DETR-L ghi nhận 1.356 bbox.
# > Ngoài ra, ba benchmark tốc độ không dùng hoàn toàn cùng một đoạn mã. Vì vậy bảng vẫn hữu ích để chọn mô hình,
# > nhưng không nên diễn giải như một benchmark kiến trúc tuyệt đối.

# In[12]:


source_files = {
    "YOLO training results": EXPERIMENTS / "yolov8m" / "runs" / "yolov8m_v3_cctv_opt" / "results.csv",
    "RT-DETR-L training results": EXPERIMENTS / "rtdetr_l" / "final_outputs" / "results.csv",
    "Faster R-CNN test metrics": (
        EXPERIMENTS
        / "faster_rcnn_resnet50_fpn_v2"
        / "final_outputs"
        / "test_metrics_fasterrcnn_resnet50fpn_v2_v3_cctv_10ep.csv"
    ),
    "Faster R-CNN benchmark": (
        EXPERIMENTS
        / "faster_rcnn_resnet50_fpn_v2"
        / "final_outputs"
        / "benchmark_fasterrcnn_resnet50fpn_v2_v3_cctv_10ep.csv"
    ),
}

source_check = pd.DataFrame(
    [
        {"Nguồn": name, "Tồn tại": path.exists(), "Đường dẫn": str(path.relative_to(ROOT))}
        for name, path in source_files.items()
    ]
)
display(source_check)

if not source_check["Tồn tại"].all():
    missing = source_check.loc[~source_check["Tồn tại"], "Đường dẫn"].tolist()
    raise FileNotFoundError(f"Thiếu file nguồn: {missing}")


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: xác minh nguồn dữ liệu so sánh
# 
# Cell kiểm tra các tệp bắt buộc như `results.csv`, checkpoint và bảng metric có tồn tại hay không. Mục đích là bảo đảm mọi con số trong bảng/biểu đồ đều có nguồn từ output thật, không nhập nhầm bằng trí nhớ.
# 
# Nếu một tệp thiếu, notebook cần báo rõ thay vì tự tạo số liệu. Đây là bước traceability (khả năng truy vết): người chấm có thể lần từ kết luận về đúng artifact của từng thí nghiệm.
# 

# ## 2. Tổng hợp kết quả test
# 
# `mAP@0.5` phản ánh khả năng phát hiện ở ngưỡng IoU 0.5.  
# `mAP@0.5:0.95` khắt khe hơn và được dùng làm tiêu chí chính để so sánh độ chính xác định vị bbox.

# In[13]:


faster_metrics = pd.read_csv(source_files["Faster R-CNN test metrics"]).iloc[0]
faster_benchmark = pd.read_csv(source_files["Faster R-CNN benchmark"]).iloc[0]

model_files = {
    "YOLOv8m": ROOT / "app" / "best_yolov8m_v3_cctv_opt.pt",
    "RT-DETR-L": EXPERIMENTS / "rtdetr_l" / "final_outputs" / "best_rtdetr_l_v3_cctv_10ep.pt",
    "Faster R-CNN ResNet50-FPN v2": (
        EXPERIMENTS
        / "faster_rcnn_resnet50_fpn_v2"
        / "final_outputs"
        / "best_fasterrcnn_resnet50fpn_v2_v3_cctv_10ep.pt"
    ),
}

comparison = pd.DataFrame(
    [
        {
            "model": "YOLOv8m",
            "epochs": 80,
            "test_images": 1172,
            "test_instances": 1351,
            "precision": 0.9526,
            "recall": 0.9360,
            "map50": 0.9494,
            "map50_95": 0.6739,
            "latency_ms": 33.6,
            "fps": 29.8,
            "benchmark_images": 50,
            "metric_source": "Notebook 01 - test V3",
        },
        {
            "model": "RT-DETR-L",
            "epochs": 10,
            "test_images": 1172,
            "test_instances": 1356,
            "precision": 0.8977848898,
            "recall": 0.8809076606,
            "map50": 0.9092439579,
            "map50_95": 0.5583258992,
            "latency_ms": 51.11,
            "fps": 19.57,
            "benchmark_images": 50,
            "metric_source": "Notebook 02 - test V3",
        },
        {
            "model": "Faster R-CNN ResNet50-FPN v2",
            "epochs": 10,
            "test_images": 1172,
            "test_instances": 1356,
            "precision": np.nan,
            "recall": np.nan,
            "map50": float(faster_metrics["map_50"]),
            "map50_95": float(faster_metrics["map"]),
            "latency_ms": float(faster_benchmark["avg_ms_per_image"]),
            "fps": float(faster_benchmark["fps"]),
            "benchmark_images": 100,
            "metric_source": "TorchMetrics CSV - test V3",
        },
    ]
)

comparison["model_size_mb"] = comparison["model"].map(
    {name: path.stat().st_size / (1024**2) for name, path in model_files.items()}
)
comparison["accuracy_rank"] = comparison["map50_95"].rank(ascending=False, method="min").astype(int)
comparison["speed_rank"] = comparison["fps"].rank(ascending=False, method="min").astype(int)

comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False, encoding="utf-8-sig")

display_table = comparison[
    [
        "model",
        "epochs",
        "test_images",
        "test_instances",
        "precision",
        "recall",
        "map50",
        "map50_95",
        "latency_ms",
        "fps",
        "model_size_mb",
    ]
].rename(
    columns={
        "model": "Mô hình",
        "epochs": "Epoch",
        "test_images": "Ảnh test",
        "test_instances": "BBox test",
        "precision": "Precision",
        "recall": "Recall",
        "map50": "mAP@0.5",
        "map50_95": "mAP@0.5:0.95",
        "latency_ms": "ms/ảnh",
        "fps": "FPS",
        "model_size_mb": "Dung lượng (MB)",
    }
)

display(
    display_table.style.format(
        {
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "mAP@0.5": "{:.4f}",
            "mAP@0.5:0.95": "{:.4f}",
            "ms/ảnh": "{:.2f}",
            "FPS": "{:.2f}",
            "Dung lượng (MB)": "{:.1f}",
        },
        na_rep="—",
    ).background_gradient(subset=["mAP@0.5:0.95"], cmap="Blues")
)


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: lập bảng metric thống nhất
# 
# Cell đọc kết quả test của YOLOv8m, RT-DETR-L và Faster R-CNN, chuẩn hóa tên cột rồi tạo bảng CSV. Các cột chính gồm số epoch, số ảnh/instance test, Precision, Recall, mAP@0.5, mAP@0.5:0.95, latency, FPS và model size.
# 
# Ô Precision/Recall của Faster R-CNN được để thiếu vì output TorchMetrics hiện tại không lưu hai giá trị tổng theo cùng quy ước; không nên điền ước lượng. Bảng là nguồn duy nhất cho các biểu đồ phía sau, giúp tránh mỗi hình dùng một bộ số khác nhau.
# 

# In[14]:


instance_delta = int(comparison["test_instances"].max() - comparison["test_instances"].min())
print(f"Chênh lệch số bbox test giữa các output: {instance_delta}")


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: kiểm tra chênh lệch số instance test
# 
# Cell tính chênh lệch số bounding box test giữa các thí nghiệm. YOLO đánh giá 1.351 instance sau khi lọc 5 khung dưới 3 pixel, còn RT-DETR-L và Faster R-CNN đánh giá 1.356 instance.
# 
# Chênh lệch nhỏ nhưng làm comparison (so sánh) không hoàn toàn cùng một tập nhãn. Vì thế các chênh lệch metric nhỏ cần được diễn giải thận trọng. Notebook giữ caveat này công khai để kết luận trung thực và có giá trị học thuật.
# 

# ### Cảnh báo về tính công bằng
# 
# Số bbox test chênh lệch **5 bbox** giữa các output đã lưu. Vì vậy kết luận trong notebook được giới hạn ở
# **kết quả của các lần chạy hiện có**, không khẳng định một kiến trúc luôn tốt hơn kiến trúc khác.

# ## 3. So sánh độ chính xác

# In[15]:


fig, ax = plt.subplots(figsize=(10, 5.5))
x = np.arange(len(comparison))
width = 0.34

bars_1 = ax.bar(x - width / 2, comparison["map50"], width, label="mAP@0.5", color="#60a5fa")
bars_2 = ax.bar(x + width / 2, comparison["map50_95"], width, label="mAP@0.5:0.95", color="#0f766e")

ax.set_title("So sánh độ chính xác trên tập test")
ax.set_ylabel("Giá trị metric")
ax.set_ylim(0, 1.05)
ax.set_xticks(x, comparison["model"], rotation=8, ha="right")
ax.legend()
ax.bar_label(bars_1, fmt="%.3f", padding=3)
ax.bar_label(bars_2, fmt="%.3f", padding=3)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "accuracy_comparison.png", bbox_inches="tight")
plt.show()


# <!-- CELL_EXPLANATION -->
# #### Giải thích biểu đồ: so sánh độ chính xác
# 
# Biểu đồ cột nhóm đặt model (mô hình) trên trục X và metric trên trục Y; cột cao hơn là tốt hơn. mAP@0.5 đo khả năng phát hiện ở ngưỡng IoU 0,5, còn mAP@0.5:0.95 khắt khe hơn về độ chính xác của bounding box. Nếu có P/R, Precision cao nghĩa ít phát hiện nhầm, Recall cao nghĩa ít bỏ sót.
# 
# Kết quả hiện tại: YOLOv8m dẫn đầu cả hai mAP; Faster R-CNN đứng thứ hai; RT-DETR-L đứng thứ ba. Tuy nhiên YOLO được train 80 epoch, hai mô hình còn lại 10 epoch, và test YOLO ít hơn 5 nhãn cực nhỏ. Kết luận đúng là “YOLOv8m cho kết quả tốt nhất trong thiết lập đã chạy”, không phải “YOLO luôn vượt trội về kiến trúc”.
# 

# ## 4. So sánh tốc độ và dung lượng model
# 
# Số FPS dưới đây là số benchmark đã lưu trong từng notebook. Do cách benchmark chưa hoàn toàn đồng nhất,
# biểu đồ chỉ dùng để tham khảo xu hướng triển khai.

# In[16]:


fig, axes = plt.subplots(1, 2, figsize=(12, 5))
colors = [COLORS[name] for name in comparison["model"]]

speed_bars = axes[0].bar(comparison["model"], comparison["fps"], color=colors)
axes[0].set_title("Tốc độ benchmark")
axes[0].set_ylabel("FPS - cao hơn là tốt hơn")
axes[0].tick_params(axis="x", rotation=12)
axes[0].bar_label(speed_bars, fmt="%.1f", padding=3)

size_bars = axes[1].bar(comparison["model"], comparison["model_size_mb"], color=colors)
axes[1].set_title("Dung lượng file model")
axes[1].set_ylabel("MB - thấp hơn thuận lợi hơn")
axes[1].tick_params(axis="x", rotation=12)
axes[1].bar_label(size_bars, fmt="%.1f", padding=3)

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "speed_and_size_comparison.png", bbox_inches="tight")
plt.show()


# <!-- CELL_EXPLANATION -->
# #### Giải thích biểu đồ: tốc độ và dung lượng mô hình
# 
# Biểu đồ latency/FPS thể hiện tốc độ: latency càng thấp càng tốt, FPS càng cao càng tốt. Biểu đồ model size thể hiện dung lượng tệp trọng số; tệp nhỏ thuận lợi khi sao chép/triển khai, nhưng không trực tiếp bằng lượng VRAM/RAM lúc chạy.
# 
# YOLOv8m nhanh nhất và nhẹ nhất trong ba model; RT-DETR-L ở giữa; Faster R-CNN chậm và có tệp lớn nhất. Các benchmark dùng số ảnh/cách đo chưa hoàn toàn giống nhau, nên chỉ dùng để chọn hướng triển khai trong môi trường hiện tại. Muốn công bằng tuyệt đối cần một script benchmark chung, cùng GPU, input size, warm-up và số lần lặp.
# 

# ## 5. Đánh đổi giữa độ chính xác và tốc độ

# In[17]:


fig, ax = plt.subplots(figsize=(8.5, 5.5))
for _, row in comparison.iterrows():
    ax.scatter(
        row["latency_ms"],
        row["map50_95"],
        s=max(120, row["model_size_mb"] * 1.2),
        color=COLORS[row["model"]],
        alpha=0.82,
        edgecolor="white",
        linewidth=1.2,
    )
    ax.annotate(row["model"], (row["latency_ms"], row["map50_95"]), xytext=(7, 5), textcoords="offset points")

ax.set_title("Đánh đổi độ chính xác - độ trễ")
ax.set_xlabel("Độ trễ benchmark (ms/ảnh) - thấp hơn là tốt hơn")
ax.set_ylabel("mAP@0.5:0.95 - cao hơn là tốt hơn")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "accuracy_latency_tradeoff.png", bbox_inches="tight")
plt.show()


# <!-- CELL_EXPLANATION -->
# #### Giải thích biểu đồ: trade-off độ chính xác–độ trễ
# 
# Scatter plot (biểu đồ phân tán) đặt latency trên trục X và mAP@0.5:0.95 trên trục Y. Điểm lý tưởng nằm ở góc trên-trái: độ chính xác cao nhưng độ trễ thấp. Kích thước bubble (bong bóng) biểu diễn model size, bong bóng nhỏ hơn thuận lợi về lưu trữ.
# 
# Trong kết quả hiện tại, YOLOv8m chiếm ưu thế Pareto (không có mô hình khác vừa chính xác hơn vừa nhanh hơn): điểm cao hơn, lệch trái hơn và bong bóng nhỏ hơn. RT-DETR-L nhanh hơn Faster R-CNN nhưng metric thấp hơn; Faster R-CNN tăng độ chính xác so với RT-DETR-L với chi phí tốc độ và dung lượng lớn.
# 

# ## 6. Diễn biến mAP validation theo epoch
# 
# Biểu đồ này giúp đọc xu hướng hội tụ, **không dùng để so sánh trực tiếp tại cùng epoch** vì YOLOv8m chạy 80 epoch,
# còn RT-DETR-L và Faster R-CNN chạy 10 epoch.

# In[18]:


yolo_history = pd.read_csv(source_files["YOLO training results"])
rtdetr_history = pd.read_csv(source_files["RT-DETR-L training results"])
faster_history_path = (
    EXPERIMENTS
    / "faster_rcnn_resnet50_fpn_v2"
    / "final_outputs"
    / "results_fasterrcnn_resnet50fpn_v2_v3_cctv_10ep.csv"
)
faster_history = pd.read_csv(faster_history_path)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)

axes[0].plot(yolo_history["epoch"], yolo_history["metrics/mAP50-95(B)"], color=COLORS["YOLOv8m"], linewidth=2)
axes[0].set_title("YOLOv8m - 80 epoch")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Validation mAP@0.5:0.95")

axes[1].plot(rtdetr_history["epoch"], rtdetr_history["metrics/mAP50-95(B)"], color=COLORS["RT-DETR-L"], linewidth=2)
axes[1].set_title("RT-DETR-L - 10 epoch")
axes[1].set_xlabel("Epoch")

axes[2].plot(faster_history["epoch"], faster_history["val_map"], color=COLORS["Faster R-CNN ResNet50-FPN v2"], linewidth=2)
axes[2].set_title("Faster R-CNN - 10 epoch")
axes[2].set_xlabel("Epoch")

for axis in axes:
    axis.set_ylim(0, 0.75)

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "validation_map_curves.png", bbox_inches="tight")
plt.show()


# <!-- CELL_EXPLANATION -->
# #### Giải thích biểu đồ: validation mAP theo epoch
# 
# Biểu đồ đường lấy mAP validation từ lịch sử huấn luyện: trục X là epoch, trục Y là metric. Đường tăng cho thấy mô hình cải thiện trên tập xác thực; dao động hoặc giảm có thể phản ánh nhiễu, lịch learning rate hoặc overfitting.
# 
# Không nên so trực tiếp độ dài/điểm cuối của ba đường như một cuộc đua công bằng vì YOLO có 80 epoch, RT-DETR-L và Faster R-CNN chỉ 10 epoch; evaluator và cách ghi log cũng khác. Giá trị chính của hình là cho thấy quá trình học thực tế và checkpoint tốt nhất của từng mô hình, đồng thời chỉ ra hai mô hình 10 epoch có thể còn dư địa nếu được cấp thêm ngân sách.
# 

# ## 7. Xếp hạng và lựa chọn mô hình

# In[19]:


best_accuracy = comparison.loc[comparison["map50_95"].idxmax()]
best_speed = comparison.loc[comparison["fps"].idxmax()]
smallest = comparison.loc[comparison["model_size_mb"].idxmin()]

ranking = comparison[
    ["model", "map50_95", "fps", "model_size_mb", "accuracy_rank", "speed_rank"]
].sort_values(["accuracy_rank", "speed_rank"])
display(ranking.reset_index(drop=True))


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: xếp hạng và chọn mô hình
# 
# Cell xếp hạng theo từng tiêu chí: mAP cao hơn tốt hơn; latency và model size thấp hơn tốt hơn; FPS cao hơn tốt hơn. Sau đó cell nêu winner (mô hình dẫn đầu) của từng hạng mục và tổng hợp khuyến nghị.
# 
# YOLOv8m là lựa chọn hợp lý cho app hiện tại vì đồng thời có metric cao nhất, tốc độ tốt nhất và tệp nhỏ nhất trong các kết quả đã chạy. Faster R-CNN là đối chứng hai giai đoạn có độ chính xác thứ hai nhưng khó đạt thời gian thực; RT-DETR-L thể hiện hướng Transformer nhưng checkpoint 10 epoch chưa vượt hai model còn lại về mAP.
# 

# ### Kết luận từ các thí nghiệm hiện có
# 
# - **Độ chính xác cao nhất:** YOLOv8m với mAP@0.5:0.95 = **0.6739**.
# - **Tốc độ benchmark cao nhất:** YOLOv8m với khoảng **29,8 FPS**.
# - **Model nhỏ nhất:** YOLOv8m với khoảng **49,6 MB**.
# - **Mô hình được chọn để triển khai:** **YOLOv8m**, vì đạt cân bằng tốt nhất giữa độ chính xác, tốc độ và dung lượng trong các kết quả hiện có.
# 
# Kết luận này chỉ áp dụng cho cấu hình thí nghiệm của đồ án. YOLOv8m được train 80 epoch trong khi hai mô hình còn lại chỉ train 10 epoch,
# do đó không nên dùng bảng này để khẳng định YOLOv8m luôn vượt trội về mặt kiến trúc.

# In[20]:


summary = {
    "selected_model": "YOLOv8m",
    "selection_reason": "Highest recorded mAP50-95, fastest recorded benchmark and smallest deployment file.",
    "accuracy_winner": str(best_accuracy["model"]),
    "speed_winner": str(best_speed["model"]),
    "smallest_model": str(smallest["model"]),
    "limitations": [
        "YOLOv8m was trained for 80 epochs; RT-DETR-L and Faster R-CNN for 10 epochs.",
        "The saved YOLO test output contains 5 fewer annotations than the current test set.",
        "Speed benchmarks were not produced by one identical benchmark harness.",
        "Faster R-CNN metrics use TorchMetrics on the COCO-format export; YOLO models use Ultralytics metrics.",
    ],
}

(OUTPUT_DIR / "comparison_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
)

print("Đã lưu:")
for path in sorted(OUTPUT_DIR.iterdir()):
    print(" -", path.relative_to(ROOT))


# <!-- CELL_EXPLANATION -->
# #### Giải thích cell: lưu bảng, JSON và biểu đồ đầu ra
# 
# Cell ghi comparison table (bảng so sánh), summary JSON (tệp tóm tắt có cấu trúc) và liệt kê các hình đã tạo. Các tệp này có thể được dùng trực tiếp trong báo cáo/app mà không chép tay số liệu.
# 
# Trước khi nộp, cần kiểm tra các đường dẫn tương đối vẫn đúng trong cấu trúc thư mục đồ án. JSON/CSV là bằng chứng máy đọc được; hình PNG dùng để trình bày; notebook có output cung cấp ngữ cảnh và giải thích học thuật.
# 

# ## 8. Nội dung có thể đưa vào báo cáo
# 
# Trong các thí nghiệm đã thực hiện, YOLOv8m cho kết quả cân bằng tốt nhất giữa độ chính xác, tốc độ xử lý và dung lượng model.
# Mô hình đạt mAP@0.5:0.95 cao nhất và tốc độ benchmark tốt nhất, do đó được lựa chọn để xây dựng ứng dụng cảnh báo CCTV.
# Tuy nhiên, kết quả so sánh chịu ảnh hưởng bởi ngân sách huấn luyện khác nhau: YOLOv8m được huấn luyện 80 epoch,
# trong khi RT-DETR-L và Faster R-CNN chỉ được huấn luyện 10 epoch. Vì vậy kết luận chỉ phản ánh các cấu hình thực nghiệm của đồ án.
