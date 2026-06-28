"""Giao diện Streamlit cho hệ thống cảnh báo hành vi nghi vấn qua CCTV."""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
from PIL import Image

from detector import (
    APP_SUBTITLE,
    APP_TITLE,
    CLASS_RULES,
    CSV_PATH,
    LOG_COLUMNS,
    BehaviorTracker,
    filter_results_by_threshold,
    find_default_model_path,
    get_detected_classes,
    init_storage,
    load_detector_model,
    resolve_logged_image,
    resolve_model_path,
    save_alert_image,
    write_log,
)


st.set_page_config(page_title=APP_TITLE, page_icon="🛡️", layout="wide")

st.markdown(
    """
    <style>
        :root {
            --navy: #102a43;
            --blue: #1677ff;
            --cyan: #00a6a6;
            --soft: #f4f8fc;
            --border: #dce8f3;
            --muted: #5b6b7f;
            --sidebar: #111827;
        }

        /* Khóa màu phần nội dung để không bị ảnh hưởng bởi Dark/Light theme của máy. */
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {
            background: linear-gradient(180deg, #f7fbff 0%, #ffffff 34%);
            color: var(--navy);
        }
        [data-testid="stHeader"] {
            background: rgba(247, 251, 255, 0.92);
            border-bottom: 1px solid rgba(220, 232, 243, 0.8);
        }
        [data-testid="stMainBlockContainer"] {
            padding-top: 3.4rem;
            padding-bottom: 3rem;
        }
        [data-testid="stMainBlockContainer"] h1,
        [data-testid="stMainBlockContainer"] h2,
        [data-testid="stMainBlockContainer"] h3,
        [data-testid="stMainBlockContainer"] h4,
        [data-testid="stMainBlockContainer"] h5,
        [data-testid="stMainBlockContainer"] h6,
        [data-testid="stMainBlockContainer"] p,
        [data-testid="stMainBlockContainer"] label,
        [data-testid="stMainBlockContainer"] li,
        [data-testid="stMainBlockContainer"] [data-testid="stMarkdownContainer"] {
            color: var(--navy);
        }
        [data-testid="stMainBlockContainer"] [data-testid="stCaptionContainer"],
        [data-testid="stMainBlockContainer"] small {
            color: var(--muted) !important;
        }

        /* Sidebar tối có độ tương phản ổn định ở mọi theme. */
        [data-testid="stSidebar"] {
            background: var(--sidebar);
            border-right: 1px solid #263247;
        }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] h4,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
            color: #e8eef7 !important;
        }
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
            color: #aebdce !important;
        }
        [data-testid="stSidebar"] hr {
            border-color: #334155;
        }
        [data-testid="stSidebar"] [data-testid="stExpander"] {
            background: #172033;
            border-color: #3a465a;
            border-radius: 10px;
        }

        [data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 14px 16px;
            box-shadow: 0 6px 18px rgba(16, 42, 67, 0.05);
        }
        [data-testid="stMetricLabel"] p {
            color: #5b6b7f !important;
            font-weight: 600;
        }
        [data-testid="stMetricValue"] {
            color: var(--navy) !important;
        }
        [data-testid="stMetricDelta"] {
            color: #15803d !important;
        }
        .system-kicker {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            color: #075985;
            background: #e0f2fe;
            border: 1px solid #bae6fd;
            padding: 5px 11px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }
        .explain-card {
            background: linear-gradient(135deg, #102a43 0%, #164e63 100%);
            color: #ffffff !important;
            border-radius: 18px;
            padding: 18px 22px;
            margin: 10px 0 20px 0;
            box-shadow: 0 12px 30px rgba(16, 42, 67, 0.15);
        }
        .explain-card strong { color: #7dd3fc !important; }
        .status-card {
            background: #ffffff;
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 12px 14px;
            margin-bottom: 10px;
            color: var(--navy);
        }
        .status-idle { color: #64748b; }
        .status-watch { color: #b45309; font-weight: 700; }
        .status-alert { color: #b91c1c; font-weight: 700; }

        /* Tab, uploader và input của phần nội dung. */
        [data-testid="stMainBlockContainer"] [data-baseweb="tab-list"] {
            gap: 0.35rem;
            border-bottom: 1px solid var(--border);
        }
        [data-testid="stMainBlockContainer"] [data-baseweb="tab"] {
            color: #52657a !important;
            font-weight: 600;
        }
        [data-testid="stMainBlockContainer"] [data-baseweb="tab"] p {
            color: #52657a !important;
        }
        [data-testid="stMainBlockContainer"] [data-baseweb="tab"][aria-selected="true"] {
            color: #075985 !important;
        }
        [data-testid="stMainBlockContainer"] [data-baseweb="tab"][aria-selected="true"] p {
            color: #075985 !important;
        }
        [data-testid="stFileUploaderDropzone"] {
            background: #f8fbff !important;
            border: 1px dashed #9bbbd5 !important;
            border-radius: 14px;
        }
        [data-testid="stFileUploaderDropzone"] span,
        [data-testid="stFileUploaderDropzone"] small,
        [data-testid="stFileUploaderDropzone"] div {
            color: #334155 !important;
        }
        [data-testid="stMainBlockContainer"] input,
        [data-testid="stMainBlockContainer"] textarea,
        [data-testid="stMainBlockContainer"] [data-baseweb="select"] > div {
            color: var(--navy) !important;
            background: #ffffff !important;
        }
        [data-testid="stMainBlockContainer"] [data-testid="stExpander"] {
            background: #ffffff;
            border-color: var(--border);
        }
        div.stButton > button,
        div.stDownloadButton > button {
            border-radius: 10px;
            font-weight: 650;
        }
        #MainMenu, footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Đang nạp mô hình YOLOv8m...")
def load_model_cached(model_path: str):
    return load_detector_model(model_path)


def render_status(tracker: BehaviorTracker, timestamp: float, confirm_seconds: float, target) -> None:
    cards = []
    for row in tracker.status_rows(timestamp, confirm_seconds):
        status = row["status"]
        if status == "Chưa phát hiện":
            status_class = "status-idle"
            detail = "Chưa phát hiện trong khung hình"
        elif status == "Đang xác nhận":
            status_class = "status-watch"
            detail = f"{row['duration']:.1f}/{confirm_seconds:.1f} giây · {row['confidence'] * 100:.1f}%"
        else:
            status_class = "status-alert"
            detail = f"Đã ghi sự kiện · {row['confidence'] * 100:.1f}%"

        cards.append(
            f"""
            <div class="status-card">
                <div><b>{row['icon']} {row['label']}</b></div>
                <div class="{status_class}">{status}</div>
                <small>{detail}</small>
            </div>
            """
        )
    target.markdown("".join(cards), unsafe_allow_html=True)


def process_video_stream(
    cap: cv2.VideoCapture,
    model,
    source_label: str,
    thresholds: dict[str, float],
    confirm_seconds: float,
    reset_seconds: float,
    process_every_n_frames: int,
    mirror_webcam: bool = False,
    webcam_limit_seconds: int | None = None,
) -> tuple[int, int]:
    """Phân tích webcam/video và trả về (số frame xử lý, số sự kiện mới)."""
    is_webcam = source_label == "Webcam trực tiếp"
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_webcam else 0
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0

    col_video, col_status = st.columns([3, 1], gap="large")
    with col_video:
        video_box = st.empty()
        progress_box = st.empty()
    with col_status:
        st.markdown("#### Trạng thái thời gian thực")
        status_box = st.empty()
        st.markdown("#### Cảnh báo mới nhất")
        alert_box = st.empty()
        fps_box = st.empty()

    tracker = BehaviorTracker()
    frame_index = 0
    processed_frames = 0
    event_count = 0
    fps_window_frames = 0
    fps_window_start = time.monotonic()
    webcam_started = time.monotonic()
    inference_conf = min(thresholds.values())

    while cap.isOpened():
        if is_webcam and webcam_limit_seconds is not None:
            if time.monotonic() - webcam_started >= webcam_limit_seconds:
                break

        ok, frame = cap.read()
        if not ok:
            break

        frame_index += 1
        if frame_index % process_every_n_frames != 0:
            continue

        if is_webcam and mirror_webcam:
            frame = cv2.flip(frame, 1)

        if is_webcam:
            tracking_time = time.monotonic()
        else:
            tracking_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if tracking_time <= 0 and source_fps > 0:
                tracking_time = frame_index / source_fps

        results = model.predict(frame, conf=inference_conf, verbose=False)
        results = filter_results_by_threshold(results, model, thresholds)
        detected = get_detected_classes(results, model)
        annotated_frame = results[0].plot()

        events = tracker.update(detected, tracking_time, confirm_seconds, reset_seconds)
        for event in events:
            class_name = str(event["class_name"])
            rule = CLASS_RULES[class_name]
            image_path = save_alert_image(annotated_frame, class_name)
            write_log(
                alert_label=rule["alert_label"],
                object_label=rule["object_label"],
                confidence=float(event["confidence"]),
                duration=float(event["duration"]),
                source_label=source_label,
                image_path=image_path,
            )
            event_count += 1
            alert_box.error(
                f"{rule['icon']} **{rule['alert_label']}**\n\n"
                f"Xuất hiện liên tục: `{float(event['duration']):.1f}s`  \n"
                f"Độ tin cậy cao nhất: `{float(event['confidence']) * 100:.1f}%`"
            )

        render_status(tracker, tracking_time, confirm_seconds, status_box)

        processed_frames += 1
        fps_window_frames += 1
        elapsed = time.monotonic() - fps_window_start
        if elapsed >= 1.0:
            fps_box.caption(f"Tốc độ xử lý: {fps_window_frames / elapsed:.1f} FPS")
            fps_window_frames = 0
            fps_window_start = time.monotonic()

        if total_frames > 0:
            progress_box.progress(min(frame_index / total_frames, 1.0), text=f"Đã quét {frame_index:,}/{total_frames:,} frame")
        elif is_webcam and webcam_limit_seconds:
            elapsed_session = time.monotonic() - webcam_started
            progress_box.progress(
                min(elapsed_session / webcam_limit_seconds, 1.0),
                text=f"Phiên webcam: {elapsed_session:.0f}/{webcam_limit_seconds} giây",
            )

        rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        video_box.image(rgb_frame, channels="RGB", width="stretch")

    return processed_frames, event_count


def process_static_image(image: Image.Image, model, thresholds: dict[str, float]) -> None:
    st.info(
        "Ảnh tĩnh chỉ xác nhận **đối tượng liên quan**, không đủ chuỗi thời gian để kết luận hành vi."
    )
    results = model.predict(image, conf=min(thresholds.values()), verbose=False)
    results = filter_results_by_threshold(results, model, thresholds)
    detected = get_detected_classes(results, model)
    annotated = results[0].plot()

    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Kết quả phát hiện", width="stretch")
    if not detected:
        st.warning("Không phát hiện điện thoại hoặc thuốc lá ở các ngưỡng hiện tại.")
        return

    rows = []
    for class_name, info in detected.items():
        rule = CLASS_RULES[class_name]
        rows.append(
            {
                "Đối tượng": rule["object_label"],
                "Số bbox": int(info["count"]),
                "Độ tin cậy cao nhất (%)": round(float(info["conf"]) * 100, 1),
                "Diễn giải": f"Dấu hiệu liên quan đến {rule['short_label'].lower()}",
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    if st.button("💾 Lưu kết quả vào nhật ký", key="save_static_result", width="stretch"):
        for class_name, info in detected.items():
            rule = CLASS_RULES[class_name]
            image_path = save_alert_image(annotated, class_name)
            write_log(
                alert_label=f"Dấu hiệu {rule['short_label'].lower()} trong ảnh tĩnh",
                object_label=rule["object_label"],
                confidence=float(info["conf"]),
                duration=0.0,
                source_label="Ảnh tĩnh",
                image_path=image_path,
            )
        st.success("Đã lưu kết quả ảnh tĩnh vào nhật ký.")


try:
    init_storage()
except OSError as error:
    st.error(f"Không thể tạo nơi lưu nhật ký: {error}")
    st.stop()


with st.sidebar:
    st.markdown("### 🛡️ Trung tâm điều khiển")
    st.caption("Chọn nguồn dữ liệu và cấu hình phiên phân tích.")

    source_type = st.radio(
        "Nguồn dữ liệu",
        ["Video CCTV", "Ảnh tĩnh", "Webcam trực tiếp"],
        captions=["Khuyến nghị khi demo", "Kiểm tra một khung hình", "Phiên giám sát có giới hạn"],
    )

    st.divider()
    st.markdown("#### Ngưỡng cảnh báo")

    if "smoke_demo_mode" not in st.session_state:
        st.session_state.smoke_demo_mode = False
    if "smoke_confidence" not in st.session_state:
        st.session_state.smoke_confidence = 0.74

    def apply_smoke_profile() -> None:
        st.session_state.smoke_confidence = (
            0.12 if st.session_state.smoke_demo_mode else 0.74
        )

    st.toggle(
        "Tăng độ nhạy thuốc lá (demo)",
        key="smoke_demo_mode",
        on_change=apply_smoke_profile,
        help=(
            "Dùng cho hai video hút thuốc trong thư mục demo. Chế độ này hạ ngưỡng "
            "xuống 0,12 nên có thể tăng phát hiện nhầm trên video ngoài tập huấn luyện."
        ),
    )
    phone_confidence = st.slider("📱 Điện thoại", 0.30, 0.95, 0.50, 0.05)
    smoke_confidence = st.slider(
        "🚬 Thuốc lá",
        0.05,
        0.95,
        step=0.01,
        key="smoke_confidence",
        help=(
            "Chế độ thường dùng 0,74 để hạn chế nhầm; chế độ demo dùng 0,12 "
            "để tăng khả năng thấy các vật thể thuốc lá rất nhỏ."
        ),
    )
    if st.session_state.smoke_demo_mode:
        st.warning(
            "Đang dùng chế độ nhạy cao cho video demo thuốc lá. "
            "Hãy tắt chế độ này khi kiểm tra video điện thoại hoặc cảnh CCTV khác."
        )
    else:
        st.caption("Ngưỡng 0,74 ưu tiên hạn chế cảnh báo nhầm thuốc lá.")
    confirm_seconds = st.slider("Thời gian xác nhận (giây)", 0.5, 10.0, 2.0, 0.5)

    with st.expander("⚙️ Cài đặt nâng cao"):
        reset_seconds = st.slider("Mất dấu để kết thúc sự kiện (giây)", 0.5, 5.0, 1.0, 0.5)
        process_every_n_frames = st.slider("Xử lý mỗi N frame", 1, 5, 1)
        mirror_webcam = st.checkbox("Lật ảnh webcam như gương", value=True)
        webcam_session_seconds = st.slider("Thời lượng phiên webcam (giây)", 10, 120, 30, 10)
        model_path = st.text_input("Đường dẫn model", value=find_default_model_path())

    st.divider()
    st.caption("Mỗi sự kiện liên tục chỉ được ghi **một lần**. Sự kiện mới bắt đầu sau khi đối tượng mất dấu đủ lâu.")


st.markdown('<span class="system-kicker">● Computer Vision · YOLOv8m</span>', unsafe_allow_html=True)
st.title(f"🛡️ {APP_TITLE}")
st.caption(APP_SUBTITLE)
st.markdown(
    """
    <div class="explain-card">
        Mô hình phát hiện <strong>điện thoại</strong> và <strong>thuốc lá</strong> trong từng khung hình.
        Bộ theo dõi thời gian chỉ tạo cảnh báo khi dấu hiệu tồn tại liên tục đủ lâu — đây là
        <strong>cảnh báo nghi vấn</strong>, không phải nhận dạng hành động tuyệt đối.
    </div>
    """,
    unsafe_allow_html=True,
)

thresholds = {"dien_thoai": phone_confidence, "thuoc_la": smoke_confidence}
resolved_model_path = resolve_model_path(model_path)
if not resolved_model_path.exists():
    st.error(
        f"Không tìm thấy model tại `{resolved_model_path}`. Hãy đặt file "
        "`best_yolov8m_v3_cctv_opt.pt` cùng thư mục với `app.py`."
    )
    st.stop()

try:
    model = load_model_cached(str(resolved_model_path))
except Exception as error:
    st.error(f"Không thể nạp model: {error}")
    st.stop()

metric_model, metric_confirm, metric_source = st.columns(3)
metric_model.metric("Mô hình đang dùng", "YOLOv8m", Path(resolved_model_path).name)
metric_confirm.metric("Xác nhận sự kiện", f"{confirm_seconds:.1f} giây", "một log / sự kiện")
metric_source.metric("Nguồn phân tích", source_type, "sẵn sàng")

tab_monitor, tab_log, tab_guide = st.tabs(
    ["🎥 Giám sát", "📋 Nhật ký cảnh báo", "ℹ️ Phương pháp & hướng dẫn"]
)


with tab_monitor:
    st.subheader("Phân tích dữ liệu camera")

    if source_type == "Video CCTV":
        st.write("Tải video lên để hệ thống quét theo **timestamp thật của video**, không phụ thuộc tốc độ máy.")
        uploaded_video = st.file_uploader("Chọn video CCTV", type=["mp4", "avi", "mov", "mkv"])
        if uploaded_video is not None:
            st.video(uploaded_video)
            if st.button("▶️ Bắt đầu quét video", type="primary", width="stretch"):
                temp_video_path = ""
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_video.name).suffix) as temp_file:
                        temp_file.write(uploaded_video.getvalue())
                        temp_video_path = temp_file.name

                    cap = cv2.VideoCapture(temp_video_path)
                    if not cap.isOpened():
                        st.error("Không đọc được video. Hãy thử file MP4/H.264 khác.")
                    else:
                        with st.spinner("Đang phân tích video..."):
                            frames, events = process_video_stream(
                                cap,
                                model,
                                "Video CCTV",
                                thresholds,
                                confirm_seconds,
                                reset_seconds,
                                process_every_n_frames,
                            )
                        cap.release()
                        st.success(f"Hoàn tất: đã xử lý {frames:,} frame và ghi {events} sự kiện mới.")
                finally:
                    if temp_video_path:
                        try:
                            os.remove(temp_video_path)
                        except OSError:
                            pass

    elif source_type == "Ảnh tĩnh":
        uploaded_image = st.file_uploader("Chọn ảnh", type=["jpg", "jpeg", "png", "bmp", "webp"])
        if uploaded_image is not None:
            image = Image.open(uploaded_image).convert("RGB")
            if st.button("🔎 Phân tích ảnh", type="primary", width="stretch"):
                process_static_image(image, model, thresholds)

    else:
        st.warning(
            "Webcam chạy theo phiên có giới hạn để nút giao diện không bị treo vô thời hạn. "
            "Khi bảo vệ đồ án, nguồn Video CCTV ổn định hơn."
        )
        if st.button(
            f"📷 Chạy webcam trong {webcam_session_seconds} giây",
            type="primary",
            width="stretch",
        ):
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("Không mở được webcam. Hãy kiểm tra quyền camera hoặc thiết bị camera.")
            else:
                frames, events = process_video_stream(
                    cap,
                    model,
                    "Webcam trực tiếp",
                    thresholds,
                    confirm_seconds,
                    reset_seconds,
                    process_every_n_frames,
                    mirror_webcam=mirror_webcam,
                    webcam_limit_seconds=webcam_session_seconds,
                )
                cap.release()
                st.success(f"Đã kết thúc phiên webcam: {frames:,} frame, {events} sự kiện mới.")


with tab_log:
    st.subheader("Nhật ký sự kiện")
    st.caption(f"Dữ liệu được lưu tại: `{CSV_PATH}`")

    try:
        log_df = pd.read_csv(CSV_PATH)
    except (OSError, pd.errors.ParserError) as error:
        st.error(f"Không đọc được nhật ký: {error}")
        log_df = pd.DataFrame(columns=LOG_COLUMNS)

    for column in LOG_COLUMNS:
        if column not in log_df.columns:
            log_df[column] = ""

    if log_df.empty:
        st.info("Chưa có sự kiện nào được ghi nhận.")
    else:
        log_df["Thời gian"] = pd.to_datetime(log_df["Thời gian"], errors="coerce")
        log_df = log_df.sort_values("Thời gian", ascending=False)
        alert_text = log_df["Loại cảnh báo"].astype(str)
        phone_count = alert_text.str.contains("điện thoại", case=False, na=False).sum()
        smoke_count = alert_text.str.contains("thuốc lá|hút thuốc", case=False, na=False).sum()

        log_total, log_phone, log_smoke = st.columns(3)
        log_total.metric("Tổng bản ghi", len(log_df))
        log_phone.metric("Điện thoại", int(phone_count))
        log_smoke.metric("Thuốc lá", int(smoke_count))

        search_col, type_col = st.columns([2, 1])
        with search_col:
            keyword = st.text_input("Tìm trong nhật ký", placeholder="Thời gian, nguồn, loại cảnh báo...")
        with type_col:
            object_filter = st.selectbox("Lọc đối tượng", ["Tất cả", "Điện thoại", "Thuốc lá"])

        shown_df = log_df.copy()
        if keyword:
            mask = shown_df.astype(str).apply(
                lambda row: row.str.contains(keyword, case=False, na=False).any(), axis=1
            )
            shown_df = shown_df[mask]
        if object_filter != "Tất cả":
            shown_df = shown_df[
                shown_df["Đối tượng phát hiện"].astype(str).str.contains(object_filter, case=False, na=False)
            ]

        st.download_button(
            "⬇️ Tải nhật ký CSV đang lọc",
            data=shown_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="behavior_alert_log.csv",
            mime="text/csv",
            width="stretch",
        )
        st.caption("Phiên bản hiện tại ghi một lần cho mỗi sự kiện; nhật ký cũ có thể còn các bản ghi lặp.")

        for _, row in shown_df.head(100).iterrows():
            time_value = row["Thời gian"]
            time_text = time_value.strftime("%d/%m/%Y %H:%M:%S") if pd.notna(time_value) else "Không rõ thời gian"
            alert_type = str(row["Loại cảnh báo"])
            icon = "📱" if "điện thoại" in alert_type.lower() else "🚬" if "thuốc" in alert_type.lower() else "⚠️"
            with st.expander(f"{icon} {time_text} · {alert_type}"):
                detail_1, detail_2, detail_3 = st.columns(3)
                detail_1.metric("Độ tin cậy", f"{row['Độ tin cậy (%)']}%")
                detail_2.metric("Xuất hiện", f"{row['Thời gian xuất hiện (giây)']} giây")
                detail_3.metric("Nguồn", str(row["Nguồn dữ liệu"]))
                image_path = resolve_logged_image(str(row["Đường dẫn ảnh"]))
                if image_path.exists():
                    st.image(Image.open(image_path), caption="Khung hình tại thời điểm cảnh báo", width="stretch")
                else:
                    st.warning("Không còn tìm thấy ảnh đi kèm bản ghi này.")


with tab_guide:
    st.subheader("Phương pháp và hướng dẫn sử dụng")
    st.markdown(
        """
        #### Hệ thống hoạt động như thế nào?

        1. **YOLOv8m** phát hiện bbox của `dien_thoai` và `thuoc_la`.
        2. Mỗi lớp có một **ngưỡng tin cậy riêng** để giảm nhầm lẫn.
        3. Bộ theo dõi dùng timestamp của webcam/video để xác nhận đối tượng xuất hiện liên tục.
        4. Khi đủ thời gian, hệ thống ghi **một log cho sự kiện**. Chỉ sau khi mất dấu đủ lâu,
           lần xuất hiện tiếp theo mới được xem là sự kiện mới.

        Dataset của đề tài được gán nhãn bbox đối tượng, chưa phải dataset action recognition.
        Vì vậy cách diễn đạt đúng là **cảnh báo hành vi nghi vấn**.

        #### Chạy trên máy Windows

        1. Sao chép toàn bộ thư mục ứng dụng từ CD vào ổ cứng.
        2. Nhấp đúp `run_app.bat`, hoặc chạy lệnh dưới đây.
        """
    )
    st.code("python -m pip install -r requirements.txt\npython -m streamlit run app.py", language="bash")
    st.info(
        "`detector.py` chứa lõi AI và quy tắc sự kiện; `app.py` chứa giao diện. "
        "Cách tách này giúp mã dễ đọc, dễ kiểm thử và phù hợp hơn khi nộp source code."
    )
