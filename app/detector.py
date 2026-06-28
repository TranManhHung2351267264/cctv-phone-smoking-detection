"""Lõi phát hiện và quản lý sự kiện cho ứng dụng CCTV.

Module này không phụ thuộc Streamlit để có thể tái sử dụng khi chạy từ giao diện,
script dòng lệnh hoặc notebook.
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
from ultralytics import YOLO


APP_DIR = Path(__file__).resolve().parent

APP_TITLE = "Hệ thống cảnh báo hành vi nghi vấn qua CCTV"
APP_SUBTITLE = (
    "Phát hiện điện thoại và thuốc lá bằng YOLOv8m, sau đó xác nhận sự kiện "
    "dựa trên thời gian xuất hiện liên tục."
)

LOG_COLUMNS = [
    "Thời gian",
    "Loại cảnh báo",
    "Đối tượng phát hiện",
    "Độ tin cậy (%)",
    "Thời gian xuất hiện (giây)",
    "Nguồn dữ liệu",
    "Đường dẫn ảnh",
]

CLASS_RULES = {
    "dien_thoai": {
        "icon": "📱",
        "object_label": "Điện thoại",
        "short_label": "Sử dụng điện thoại",
        "alert_label": "Nghi vấn sử dụng điện thoại",
        "file_tag": "nghi_van_dung_dien_thoai",
    },
    "thuoc_la": {
        "icon": "🚬",
        "object_label": "Thuốc lá",
        "short_label": "Hút thuốc lá",
        "alert_label": "Nghi vấn hút thuốc lá",
        "file_tag": "nghi_van_hut_thuoc",
    },
}

MODEL_CANDIDATES = [
    APP_DIR / "best_yolov8m_v3_cctv_opt.pt",
    APP_DIR / "models" / "best_yolov8m_v3_cctv_opt.pt",
    APP_DIR / "runs" / "detect" / "yolov8m_v3_cctv_opt" / "weights" / "best.pt",
    APP_DIR / "runs" / "yolov8m_run1" / "weights" / "best.pt",
]


def _select_log_dir() -> Path: #hàm chọn thư mục lưu log tự động
    """Ưu tiên thư mục app; tự chuyển sang Documents nếu nguồn chỉ đọc như CD."""
    preferred = APP_DIR / "logs"
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        probe = preferred / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return preferred
    except OSError:
        fallback = Path.home() / "Documents" / "CCTV_Behavior_Logs"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


LOG_DIR = _select_log_dir()
IMG_DIR = LOG_DIR / "images"
CSV_PATH = LOG_DIR / "behavior_alert_log.csv"


def init_storage() -> None:
    """Tạo thư mục và CSV nhật ký; sao lưu log cũ nếu sai cấu trúc."""
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    if not CSV_PATH.exists():
        _create_empty_log()
        return

    try:
        with CSV_PATH.open(mode="r", encoding="utf-8-sig", newline="") as file:
            current_header = next(csv.reader(file), [])
        if current_header != LOG_COLUMNS:
            backup = LOG_DIR / f"behavior_alert_log_backup_{datetime.now():%Y%m%d_%H%M%S}.csv"
            CSV_PATH.replace(backup)
            _create_empty_log()
    except (OSError, csv.Error):
        backup = LOG_DIR / f"behavior_alert_log_backup_{datetime.now():%Y%m%d_%H%M%S}.csv"
        if CSV_PATH.exists():
            CSV_PATH.replace(backup)
        _create_empty_log()


def _create_empty_log() -> None:
    with CSV_PATH.open(mode="w", newline="", encoding="utf-8-sig") as file:
        csv.writer(file).writerow(LOG_COLUMNS)


def find_default_model_path() -> str:
    """Tìm model theo vị trí của file nguồn, không phụ thuộc thư mục đang chạy."""
    for path in MODEL_CANDIDATES:
        if path.exists():
            return str(path)
    return str(MODEL_CANDIDATES[0])


def resolve_model_path(model_path: str | Path) -> Path:
    path = Path(model_path).expanduser()
    if path.is_absolute():
        return path
    return (APP_DIR / path).resolve()


def load_detector_model(model_path: str | Path) -> YOLO:
    """Nạp trọng số YOLO; việc cache được quản lý ở lớp giao diện."""
    return YOLO(str(resolve_model_path(model_path)))


def normalize_class_name(raw_name: str) -> str: #Hàm chuẩn hóa tên lớp về tiếng Việt không dấu, ví dụ: "phone" -> "dien_thoai", "cigarette" -> "thuoc_la"
    name = str(raw_name).strip().lower()
    aliases = {
        "phone": "dien_thoai",
        "cell phone": "dien_thoai",
        "mobile": "dien_thoai",
        "mobile_phone": "dien_thoai",
        "cigarette": "thuoc_la",
        "smoking": "thuoc_la",
        "smoke": "thuoc_la",
    }
    return aliases.get(name, name)


def _class_name(model: YOLO, class_id: int) -> str:
    names = model.names
    raw_name = names.get(class_id, str(class_id)) if isinstance(names, dict) else names[class_id]
    return normalize_class_name(raw_name)


def filter_results_by_threshold(results: list[Any], model: YOLO, thresholds: dict[str, float]) -> list[Any]:
    """Lọc bbox theo ngưỡng riêng từng lớp để giảm nhầm thuốc lá/điện thoại."""
    if not results or results[0].boxes is None:
        return results

    boxes = results[0].boxes
    keep: list[int] = []
    for index, box in enumerate(boxes):
        class_name = _class_name(model, int(box.cls[0]))
        if class_name not in CLASS_RULES:
            continue
        if float(box.conf[0]) >= thresholds.get(class_name, 0.5):
            keep.append(index)

    results[0].boxes = boxes[keep]
    return results


def get_detected_classes(results: list[Any], model: YOLO) -> dict[str, dict[str, float | int]]:
    """Gộp các bbox hợp lệ thành confidence cao nhất và số lượng theo lớp."""
    detected: dict[str, dict[str, float | int]] = {}
    if not results or results[0].boxes is None:
        return detected

    for box in results[0].boxes:
        class_name = _class_name(model, int(box.cls[0]))
        if class_name not in CLASS_RULES:
            continue

        confidence = float(box.conf[0])
        if class_name not in detected:
            detected[class_name] = {"conf": confidence, "count": 1}
        else:
            detected[class_name]["conf"] = max(float(detected[class_name]["conf"]), confidence)
            detected[class_name]["count"] = int(detected[class_name]["count"]) + 1
    return detected


class BehaviorTracker:
    """Xác nhận theo thời gian và chỉ phát một cảnh báo cho mỗi sự kiện liên tục."""

    def __init__(self) -> None:
        self.state = {class_name: self._empty_state() for class_name in CLASS_RULES}

    @staticmethod
    def _empty_state() -> dict[str, float | bool | None]:
        return {"first_seen": None, "last_seen": 0.0, "max_conf": 0.0, "alerted": False}
    """gồm bốn trường: first_seen (thời điểm phát hiện đầu tiên) là thời điểm đầu tiên phát hiện, 
        last_seen (thời điểm phát hiện gần nhất) là frame (khung hình) gần nhất còn thấy, 
        max_conf (max confidence — độ tin cậy cao nhất ghi được) là confidence (độ tin cậy) cao nhất trong chuỗi xuất hiện, 
        và alerted (cờ boolean — True/False đánh dấu đã ghi cảnh báo chưa) là cờ đánh dấu đã ghi cảnh báo chưa."""
    def update(
        self,
        detected: dict[str, dict[str, float | int]],
        timestamp: float,
        confirm_seconds: float,
        reset_seconds: float,
    ) -> list[dict[str, float | str]]:
        events: list[dict[str, float | str]] = []

        for class_name in CLASS_RULES:
            class_state = self.state[class_name]
            if class_name in detected:
                confidence = float(detected[class_name]["conf"])
                if class_state["first_seen"] is None:
                    class_state["first_seen"] = timestamp
                class_state["last_seen"] = timestamp
                class_state["max_conf"] = max(float(class_state["max_conf"]), confidence)

                duration = max(0.0, timestamp - float(class_state["first_seen"]))
                if duration >= confirm_seconds and not bool(class_state["alerted"]):
                    class_state["alerted"] = True
                    events.append(
                        {
                            "class_name": class_name,
                            "duration": duration,
                            "confidence": float(class_state["max_conf"]),
                        }
                    )
            elif (
                class_state["first_seen"] is not None
                and timestamp - float(class_state["last_seen"]) > reset_seconds
            ):
                self.state[class_name] = self._empty_state()

        return events

    def status_rows(self, timestamp: float, confirm_seconds: float) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for class_name, rule in CLASS_RULES.items():
            class_state = self.state[class_name]
            first_seen = class_state["first_seen"]
            if first_seen is None:
                status = "Chưa phát hiện"
                duration = 0.0
            else:
                duration = max(0.0, timestamp - float(first_seen))
                status = "Đã cảnh báo" if class_state["alerted"] else "Đang xác nhận"
            rows.append(
                {
                    "class_name": class_name,
                    "label": rule["short_label"],
                    "icon": rule["icon"],
                    "status": status,
                    "duration": duration,
                    "progress": min(duration / confirm_seconds, 1.0) if confirm_seconds else 1.0,
                    "confidence": float(class_state["max_conf"]),
                }
            )
        return rows


def save_alert_image(annotated_frame: Any, class_name: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"{CLASS_RULES[class_name]['file_tag']}_{timestamp}.jpg"
    filepath = IMG_DIR / filename
    cv2.imwrite(str(filepath), annotated_frame)
    return str(filepath)


def write_log(
    alert_label: str,
    object_label: str,
    confidence: float,
    duration: float,
    source_label: str,
    image_path: str,
) -> None:
    with CSV_PATH.open(mode="a", newline="", encoding="utf-8-sig") as file:
        csv.writer(file).writerow(
            [
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                alert_label,
                object_label,
                f"{confidence * 100:.1f}",
                f"{duration:.1f}",
                source_label,
                image_path,
            ]
        )


def resolve_logged_image(image_path: str) -> Path:
    path = Path(image_path)
    if path.is_absolute() and path.exists():
        return path
    # Nhật ký cũ có thể chứa đường dẫn tuyệt đối trước khi đổi cấu trúc thư mục.
    # Khi đó dùng tên file để tìm lại trong thư mục log hiện tại.
    for candidate in (
        APP_DIR / path,
        LOG_DIR / path,
        IMG_DIR / path.name,
        APP_DIR / "logs" / "images" / path.name,
        path,
    ):
        if candidate.exists():
            return candidate.resolve()
    return IMG_DIR / path.name
