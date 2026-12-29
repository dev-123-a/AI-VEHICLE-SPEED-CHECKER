"""
AI VEHICLE SPEED ZONE CHECKER
School project edition | Streamlit + YOLOv8 + ByteTrack + OpenCV

Educational demonstration only. The displayed speed is an illustrative estimate
based on image movement and a configurable scale, NOT verified real-world speed.
"""

import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
from ultralytics import YOLO

# ----------------------------- PAGE CONFIG -----------------------------
st.set_page_config(
    page_title="AI Vehicle Speed Zone Checker",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- PROJECT SETTINGS -----------------------------
MODEL_NAME = "yolov8n.pt"
DEFAULT_CONFIDENCE = 0.40
TRACKER = "bytetrack.yaml"
DEFAULT_PIXEL_SPEED_SCALE = 0.22
SMOOTHING_FACTOR = 0.25
MAX_DISPLAY_SPEED_KMH = 140.0
MIN_MOVEMENT_PIXELS = 1.5

SPEED_LIMITS = {
    "School": 25,
    "Hospital": 30,
    "Residential": 30,
    "Market": 30,
    "City": 50,
    "Rural": 60,
    "Highway": 80,
    "Expressway": 100,
}

# Default speed limits (km/h) per vehicle type
DEFAULT_VEHICLE_LIMITS = {
    "Motorcycle": 50,
    "Car": 60,
    "Bus": 45,
    "Truck": 40,
}

# Optional zone scaling so changing Road Zone also reflects road-type risk
ZONE_FACTORS = {
    "School": 0.50,
    "Hospital": 0.55,
    "Residential": 0.60,
    "Market": 0.60,
    "City": 0.85,
    "Rural": 1.00,
    "Highway": 1.25,
    "Expressway": 1.45,
}

ZONE_DESCRIPTIONS = {
    "School": "High pedestrian zone near schools & crossings",
    "Hospital": "Quiet & slow safety zone near medical centres",
    "Residential": "Neighbourhood streets with local traffic",
    "Market": "Crowded commercial & shopping areas",
    "City": "Standard urban main roads & avenues",
    "Rural": "Open countryside & connecting roads",
    "Highway": "Multi-lane intercity corridors",
    "Expressway": "High-speed controlled-access highways",
}

VEHICLE_CLASSES = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}
VIDEO_EXTENSIONS = ["mp4", "avi", "mov", "mkv", "mpeg", "mpg", "wmv", "m4v"]
CSV_PATH = Path("vehicle_records.csv")

NAV_ITEMS = [
    ("Overview", "🏠", "Overview"),
    ("Video Analysis", "🎥", "Video Analysis"),
    ("Webcam Live", "📷", "Webcam Live"),
    ("Manual Speed Check", "🧮", "Manual Speed Check"),
    ("Speed Zones", "🛣️", "Speed Zones"),
    ("Records & Reports", "📊", "Records & Reports"),
]

# ----------------------------- STYLE (BLACKISH + SEA-BLUE GREENISH) -----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    font-size: 16px;
}

.stApp {
    background:
        radial-gradient(circle at 85% 4%, rgba(20, 184, 166, 0.20), transparent 32%),
        radial-gradient(circle at 10% 88%, rgba(6, 182, 212, 0.14), transparent 36%),
        radial-gradient(circle at 50% 50%, rgba(13, 148, 136, 0.05), transparent 60%),
        linear-gradient(155deg, #03070b 0%, #06111a 48%, #051922 100%);
    color: #e6f4f1;
}

.block-container {
    padding-top: 1.4rem;
    padding-bottom: 3rem;
    max-width: 1440px;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #f0fdf9;
    letter-spacing: -0.015em;
}

/* Larger, easy-to-use Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #04090e 0%, #07141f 100%);
    border-right: 1px solid rgba(45, 212, 191, 0.22);
    min-width: 285px !important;
    max-width: 315px !important;
}

[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    text-align: left;
    justify-content: flex-start;
    min-height: 3.4rem;
    padding: 0.72rem 1.05rem;
    font-size: 1rem;
    font-weight: 600;
    border-radius: 13px;
    margin-bottom: 6px;
    background: rgba(8, 22, 32, 0.90);
    border: 1px solid rgba(45, 212, 191, 0.16);
    color: #c7e5e0;
    box-shadow: none;
    transition: all 0.16s ease;
}

[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(13, 148, 136, 0.25);
    border-color: rgba(45, 212, 191, 0.60);
    color: #ffffff;
    transform: translateX(3px);
}

/* Active nav button marker */
.nav-active-marker {
    display: none;
}
div[data-testid="stSidebar"] div.stElementContainer:has(.nav-active-marker) + div.stElementContainer .stButton > button {
    background: linear-gradient(95deg, rgba(13, 148, 136, 0.48), rgba(8, 145, 178, 0.40)) !important;
    border: 1px solid #2dd4bf !important;
    color: #ffffff !important;
    box-shadow: 0 0 20px rgba(45, 212, 191, 0.24) !important;
}

/* Main action & download buttons */
.stButton > button, .stDownloadButton > button {
    border-radius: 12px;
    border: 1px solid rgba(45, 212, 191, 0.45);
    background: linear-gradient(95deg, #0d9488, #0891b2);
    color: #f8fafc;
    font-weight: 700;
    font-size: 0.98rem;
    min-height: 3rem;
    box-shadow: 0 6px 20px rgba(13, 148, 136, 0.24);
    transition: all 0.16s ease;
}

.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: #5eead4;
    color: #ffffff;
    filter: brightness(1.12);
    transform: translateY(-1px);
}

[data-testid="stMetric"] {
    background: linear-gradient(155deg, rgba(8, 26, 37, 0.96), rgba(4, 14, 21, 0.97));
    border: 1px solid rgba(45, 212, 191, 0.24);
    border-top: 3px solid #2dd4bf;
    padding: 18px 20px;
    border-radius: 16px;
    box-shadow: 0 12px 26px rgba(0, 0, 0, 0.28);
}

[data-testid="stMetricLabel"] {
    color: #8ab8b4 !important;
    font-size: 0.9rem;
}

[data-testid="stMetricValue"] {
    color: #f0fdf9 !important;
    font-family: 'Space Grotesk', sans-serif;
}

div[data-baseweb="select"] > div, .stTextInput input, .stNumberInput input {
    background: #081823;
    color: #f0fdf9;
    border-color: #194454;
    min-height: 2.8rem;
    border-radius: 10px;
}

/* Hero Banner */
.hero {
    position: relative;
    padding: 32px 36px;
    border-radius: 24px;
    margin-bottom: 18px;
    background:
        radial-gradient(circle at 92% 18%, rgba(45, 212, 191, 0.22), transparent 40%),
        radial-gradient(circle at 75% 95%, rgba(6, 182, 212, 0.14), transparent 45%),
        linear-gradient(125deg, rgba(5, 32, 44, 0.98), rgba(4, 14, 23, 0.98) 55%, rgba(8, 52, 60, 0.94));
    border: 1px solid rgba(45, 212, 191, 0.35);
    box-shadow: 0 22px 54px rgba(0, 0, 0, 0.45);
}

.hero-top-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
}

.eyebrow {
    color: #2dd4bf;
    letter-spacing: 2.2px;
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
}

.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(2.1rem, 4.1vw, 3.25rem);
    font-weight: 700;
    line-height: 1.05;
    margin: 10px 0 12px;
    background: linear-gradient(90deg, #f0fdf9 0%, #99f6e4 50%, #38bdf8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-sub {
    color: #bddad6;
    font-size: 1.03rem;
    max-width: 780px;
    line-height: 1.55;
}

.hero-stats-bar {
    margin-top: 20px;
    padding-top: 16px;
    border-top: 1px solid rgba(45, 212, 191, 0.18);
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    justify-content: space-between;
}

.pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}

.pill {
    display: inline-block;
    padding: 6px 13px;
    border-radius: 999px;
    background: rgba(20, 184, 166, 0.14);
    color: #5eead4;
    font-size: 0.78rem;
    border: 1px solid rgba(45, 212, 191, 0.34);
    font-weight: 700;
}

.section-tag {
    display: inline-block;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 1.6px;
    text-transform: uppercase;
    color: #2dd4bf;
    margin-bottom: 3px;
}

.warning {
    background: rgba(13, 148, 136, 0.10);
    border: 1px solid rgba(45, 212, 191, 0.34);
    color: #ccf1ec;
    padding: 14px 18px;
    border-radius: 14px;
    font-size: 0.94rem;
}

.guide-box {
    background: linear-gradient(90deg, rgba(13, 148, 136, 0.16), rgba(6, 20, 30, 0.92));
    border: 1px solid rgba(45, 212, 191, 0.30);
    border-left: 4px solid #2dd4bf;
    padding: 14px 18px;
    border-radius: 14px;
    margin-bottom: 20px;
    color: #d9f3ef;
    font-size: 0.95rem;
}

.zone-mini-card {
    background: linear-gradient(155deg, rgba(8, 26, 37, 0.92), rgba(5, 15, 22, 0.95));
    border: 1px solid rgba(45, 212, 191, 0.22);
    border-radius: 14px;
    padding: 14px 16px;
    margin-bottom: 10px;
    transition: border-color 0.15s ease;
}

.zone-mini-card:hover {
    border-color: rgba(45, 212, 191, 0.55);
}

.zone-mini-card-active {
    background: linear-gradient(155deg, rgba(13, 148, 136, 0.22), rgba(6, 22, 32, 0.96));
    border: 1px solid #2dd4bf;
    border-radius: 14px;
    padding: 14px 16px;
    margin-bottom: 10px;
    box-shadow: 0 0 18px rgba(45, 212, 191, 0.18);
}

.zone-mini-title {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 1.05rem;
    color: #f0fdf9;
}

.zone-mini-speed {
    color: #2dd4bf;
    font-weight: 700;
    font-size: 1.25rem;
    margin: 4px 0;
}

.zone-mini-desc {
    color: #8fb5b1;
    font-size: 0.84rem;
}

hr {
    border-color: rgba(45, 212, 191, 0.18);
}
</style>
""", unsafe_allow_html=True)

# ----------------------------- SESSION STATE -----------------------------
if "records" not in st.session_state:
    st.session_state.records = []
if "processed_summary" not in st.session_state:
    st.session_state.processed_summary = None
if "page" not in st.session_state:
    st.session_state.page = "Overview"
if "webcam_active" not in st.session_state:
    st.session_state.webcam_active = False
if "vehicle_limits" not in st.session_state:
    st.session_state.vehicle_limits = dict(DEFAULT_VEHICLE_LIMITS)
if "use_zone_scaling" not in st.session_state:
    st.session_state.use_zone_scaling = True


# ----------------------------- HELPERS -----------------------------
def get_effective_limit(zone: str, vehicle: str) -> float:
    """Compute the speed limit (km/h) for a given vehicle type in a road zone."""
    base = float(st.session_state.vehicle_limits.get(vehicle, DEFAULT_VEHICLE_LIMITS.get(vehicle, 50)))
    if st.session_state.use_zone_scaling:
        factor = ZONE_FACTORS.get(zone, 1.0)
        return round(max(10.0, base * factor), 1)
    return base


def load_saved_records():
    if CSV_PATH.exists():
        try:
            return pd.read_csv(CSV_PATH)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def save_record(record):
    st.session_state.records.append(record)
    exists = CSV_PATH.exists()
    with CSV_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(record.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(record)


def create_record(zone, speed, vehicle, track_id, source):
    limit = get_effective_limit(zone, vehicle)
    return {
        "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Source": source,
        "Vehicle": vehicle,
        "Vehicle ID": track_id,
        "Road Zone": zone,
        "Estimated Speed (km/h)": round(float(speed), 2),
        "Speed Limit (km/h)": limit,
        "Status": "Within limit" if speed <= limit else "Above limit",
    }


@st.cache_resource
def get_model():
    return YOLO(MODEL_NAME)


def draw_overlay(frame, zone, total_count, source_label, measured_count):
    cv2.putText(frame, "AI VEHICLE SPEED ZONE CHECKER", (18, 30),
                cv2.FONT_HERSHEY_SIMPLEX, .72, (94, 234, 212), 2)
    cv2.putText(frame, f"Source: {source_label}", (18, 58),
                cv2.FONT_HERSHEY_SIMPLEX, .5, (245, 245, 245), 1)
    cv2.putText(frame, f"Zone: {zone} | Per-Vehicle Limits Active",
                (18, 84), cv2.FONT_HERSHEY_SIMPLEX, .52, (245, 245, 245), 1)
    cv2.putText(frame, f"Tracked: {total_count} | Recorded: {measured_count}",
                (18, 110), cv2.FONT_HERSHEY_SIMPLEX, .5, (245, 245, 245), 1)
    cv2.putText(frame, "APPROXIMATE SPEED - EDUCATIONAL DEMO ONLY",
                (18, frame.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX,
                .48, (45, 212, 191), 1)
    return frame


def annotate_tracked_frame(
    frame,
    model,
    zone,
    timestamp,
    confidence,
    speed_scale,
    previous_positions,
    smoothed_speeds,
    recorded_ids,
    run_records,
    total_count,
    source_label,
):
    """Run YOLOv8 + ByteTrack on a single frame and return annotated BGR frame + updated count."""
    result = model.track(
        frame, persist=True, tracker=TRACKER,
        conf=confidence, verbose=False
    )[0]
    if result.boxes is not None and result.boxes.id is not None:
        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        ids = result.boxes.id.int().cpu().tolist()
        for box, class_id, track_id in zip(boxes, classes, ids):
            if class_id not in VEHICLE_CLASSES:
                continue
            vehicle = VEHICLE_CLASSES[class_id]
            v_limit = get_effective_limit(zone, vehicle)
            x1, y1, x2, y2 = map(int, box)
            cx, cy = (x1 + x2) / 2.0, float(y2)
            if track_id not in previous_positions:
                total_count += 1
                previous_positions[track_id] = (cx, cy, timestamp)
                label, color = f"{vehicle} ID:{track_id} (Lim {v_limit:.0f}) | Est...", (45, 212, 191)
            else:
                ox, oy, old_time = previous_positions[track_id]
                elapsed = timestamp - old_time
                distance = ((cx - ox) ** 2 + (cy - oy) ** 2) ** .5
                if elapsed > 0 and distance >= MIN_MOVEMENT_PIXELS:
                    raw = min((distance / elapsed) * speed_scale, MAX_DISPLAY_SPEED_KMH)
                    smooth = (
                        SMOOTHING_FACTOR * raw
                        + (1 - SMOOTHING_FACTOR) * smoothed_speeds.get(track_id, raw)
                    )
                    smoothed_speeds[track_id] = smooth
                previous_positions[track_id] = (cx, cy, timestamp)
                if track_id in smoothed_speeds:
                    speed = smoothed_speeds[track_id]
                    label = f"{vehicle} ID:{track_id} | ~{speed:.1f}/{v_limit:.0f} km/h"
                    color = (0, 80, 255) if speed > v_limit else (45, 225, 145)
                    if track_id not in recorded_ids and speed >= 1.0:
                        record = create_record(zone, speed, vehicle, track_id, source_label)
                        run_records.append(record)
                        recorded_ids.add(track_id)
                else:
                    label, color = f"{vehicle} ID:{track_id} (Lim {v_limit:.0f}) | Est...", (45, 212, 191)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.circle(frame, (int(cx), int(cy)), 4, (94, 234, 212), -1)
            cv2.putText(
                frame, label, (x1, max(20, y1 - 9)),
                cv2.FONT_HERSHEY_SIMPLEX, .46, color, 2
            )

    frame = draw_overlay(frame, zone, total_count, source_label, len(recorded_ids))
    return frame, total_count


def process_uploaded_video(uploaded_file, zone, confidence, speed_scale, progress_bar, status_box):
    """Process a video upload and return an annotated MP4 plus run records."""
    temp_path = Path("streamlit_input_video" + Path(uploaded_file.name).suffix.lower())
    temp_path.write_bytes(uploaded_file.getbuffer())
    cap = cv2.VideoCapture(str(temp_path))
    if not cap.isOpened():
        raise RuntimeError("The uploaded video could not be opened. Try an MP4 or AVI file.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    width = max(2, width - width % 2)
    height = max(2, height - height % 2)

    output_path = Path("annotated_vehicle_output.mp4")
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    model = get_model()
    previous_positions, smoothed_speeds, recorded_ids = {}, {}, set()
    run_records = []
    total_count = 0
    frame_index = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height))
            timestamp = frame_index / fps
            frame, total_count = annotate_tracked_frame(
                frame,
                model,
                zone,
                timestamp,
                confidence,
                speed_scale,
                previous_positions,
                smoothed_speeds,
                recorded_ids,
                run_records,
                total_count,
                uploaded_file.name,
            )
            writer.write(frame)
            frame_index += 1
            if total_frames > 0 and frame_index % 3 == 0:
                progress_bar.progress(min(frame_index / total_frames, 1.0))
                status_box.caption(f"Analysing frame {frame_index:,} of {total_frames:,}…")
        progress_bar.progress(1.0)
    finally:
        cap.release()
        writer.release()
        try:
            temp_path.unlink(missing_ok=True)
        except Exception:
            pass

    for rec in run_records:
        save_record(rec)
    return output_path, run_records, total_count, frame_index


def current_records_df():
    return pd.DataFrame(st.session_state.records)


def show_header(active_page, total_logged):
    st.markdown(f"""
    <div class="hero">
      <div class="hero-top-row">
        <div class="eyebrow">SMART MOBILITY • SCHOOL INNOVATION PROJECT</div>
        <span class="pill">ACTIVE VIEW: {active_page.upper()}</span>
      </div>
      <div class="hero-title">AI Vehicle Speed Zone Checker</div>
      <div class="hero-sub">A computer-vision demonstration that detects and tracks vehicles in traffic footage,
      estimates their movement, and checks each vehicle type against its speed limit.</div>
      <div class="hero-stats-bar">
        <div class="pill-row">
          <span class="pill">YOLOV8 DETECTION</span>
          <span class="pill">BYTETRACK TRACKING</span>
          <span class="pill">PER-VEHICLE LIMITS</span>
          <span class="pill">{len(SPEED_LIMITS)} ROAD ZONES</span>
        </div>
        <span class="pill">SESSION LOGGED: {total_logged} VEHICLES</span>
      </div>
    </div>
    """, unsafe_allow_html=True)


def show_quick_guide(page_name):
    guides = {
        "Overview": "<b>Quick start:</b> Click any module card below or customize <b>Vehicle Speed Limits</b>, then test <b>Video Analysis</b>, <b>Webcam Live</b>, or <b>Manual Speed Check</b>.",
        "Video Analysis": "<b>Step-by-step:</b> 1) Pick a road zone &rarr; 2) Upload a short traffic video &rarr; 3) Click <b>Analyse video</b> to check each vehicle type against its speed limit.",
        "Webcam Live": "<b>Live camera demo:</b> Select your camera index & road zone, click <b>Start Webcam</b> to detect vehicles & check per-vehicle limits in real time.",
        "Manual Speed Check": "<b>Interactive test:</b> Pick a <b>Vehicle Type</b>, <b>Road Zone</b>, and <b>Speed</b> to see how that specific vehicle is evaluated.",
        "Speed Zones": "<b>Zone & vehicle limits:</b> Set custom speed limits for Cars, Motorcycles, Buses, and Trucks, and inspect road zones.",
        "Records & Reports": "<b>Export data:</b> Filter logged vehicles by zone, vehicle type, or status, and download CSV reports.",
    }
    st.markdown(f'<div class="guide-box">{guides.get(page_name, "")}</div>', unsafe_allow_html=True)


def render_vehicle_limit_editor():
    """Allow users to configure speed limits for each vehicle type."""
    st.markdown("#### 🚗 Vehicle Type Speed Limits (Base km/h)")
    st.caption("Different vehicle classes can have different speed limits (e.g., Trucks & Buses lower than Cars & Motorcycles).")

    cols = st.columns(4)
    for col, v_name in zip(cols, ["Car", "Motorcycle", "Bus", "Truck"]):
        with col:
            new_val = st.number_input(
                f"{v_name} limit (km/h)",
                min_value=10,
                max_value=200,
                value=int(st.session_state.vehicle_limits[v_name]),
                step=5,
                key=f"vlim_{v_name}",
            )
            st.session_state.vehicle_limits[v_name] = int(new_val)

    st.session_state.use_zone_scaling = st.checkbox(
        "Adjust vehicle limits automatically by Road Zone severity (e.g., slower in School/Hospital zones, faster on Expressway)",
        value=st.session_state.use_zone_scaling,
        key="zone_scaling_toggle",
    )


# ----------------------------- SIDEBAR -----------------------------
with st.sidebar:
    st.markdown("## 🚦 Control Centre")
    st.caption("Tap or click a section below")
    st.write("")

    for page_key, icon, label in NAV_ITEMS:
        is_active = st.session_state.page == page_key
        if is_active:
            st.markdown('<span class="nav-active-marker"></span>', unsafe_allow_html=True)
        button_label = f"●  {icon}  {label}" if is_active else f"   {icon}  {label}"
        if st.button(button_label, key=f"nav_{page_key}"):
            st.session_state.webcam_active = False
            st.session_state.page = page_key
            st.rerun()

    page = st.session_state.page

    st.divider()
    with st.expander("⚙️ Demo Calibration", expanded=False):
        confidence = st.slider(
            "Detection confidence",
            min_value=0.20,
            max_value=0.85,
            value=DEFAULT_CONFIDENCE,
            step=0.05,
        )
        speed_scale = st.slider(
            "Pixel-to-km/h scale",
            min_value=0.05,
            max_value=1.00,
            value=DEFAULT_PIXEL_SPEED_SCALE,
            step=0.01,
        )

    st.divider()
    st.markdown("**Project status**")
    st.markdown('<span class="pill">● READY TO ANALYSE</span>', unsafe_allow_html=True)
    st.caption("Model: YOLOv8 Nano")
    st.caption("Tracker: ByteTrack")
    st.caption("Build: School Project Edition")
    st.divider()
    st.caption("Created for educational demonstration. Not for real traffic enforcement.")

# ----------------------------- PAGES -----------------------------
data = current_records_df()
show_header(page, len(data))
show_quick_guide(page)

if page == "Overview":
    st.markdown('<div class="section-tag">Live Session Metrics</div>', unsafe_allow_html=True)
    st.subheader("Project dashboard")
    total = len(data)
    safe = int((data["Status"] == "Within limit").sum()) if total else 0
    above = total - safe
    avg = data["Estimated Speed (km/h)"].mean() if total else 0
    over_pct = (above / total * 100) if total else 0
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Vehicles recorded", f"{total}")
    c2.metric("Within limit", f"{safe}")
    c3.metric("Above limit", f"{above}")
    c4.metric("Over-limit rate", f"{over_pct:.0f}%" if total else "0%")
    c5.metric("Average estimate", f"{avg:.1f} km/h" if total else "—")

    st.markdown("")
    with st.container(border=True):
        render_vehicle_limit_editor()

    st.markdown("")
    st.markdown('<div class="section-tag">Quick Launch</div>', unsafe_allow_html=True)
    st.subheader("Interactive modules")
    q1, q2, q3 = st.columns(3, gap="medium")
    with q1:
        with st.container(border=True):
            st.markdown("### 🎥 Video Analysis")
            st.write("Upload traffic footage to run YOLOv8 + ByteTrack detection and check per-vehicle speed limits.")
            if st.button("Open Video Analysis →", key="quick_video", use_container_width=True):
                st.session_state.page = "Video Analysis"
                st.rerun()
    with q2:
        with st.container(border=True):
            st.markdown("### 📷 Webcam Live")
            st.write("Detect vehicles and check vehicle-type speed limits in real time using a connected webcam.")
            if st.button("Open Webcam Live →", key="quick_webcam", use_container_width=True):
                st.session_state.page = "Webcam Live"
                st.rerun()
    with q3:
        with st.container(border=True):
            st.markdown("### 📊 Records & Reports")
            st.write("Inspect logged vehicles, compliance status, and export a CSV file for your project.")
            if st.button("Open Reports →", key="quick_reports", use_container_width=True):
                st.session_state.page = "Records & Reports"
                st.rerun()

    st.markdown("")
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        with st.container(border=True):
            st.markdown('<div class="section-tag">Architecture</div>', unsafe_allow_html=True)
            st.markdown("### How the system works")
            st.write("The application analyses each video or webcam frame and follows detected vehicles across frames.")
            st.markdown("""
            1. **Detect:** YOLOv8 identifies cars, motorcycles, buses and trucks.
            2. **Track:** ByteTrack assigns an ID to each detected vehicle.
            3. **Estimate:** movement between frames is converted into an illustrative speed value.
            4. **Compare:** each vehicle type is checked against its own speed limit.
            5. **Record:** results are saved in a CSV report.
            """)
    with right:
        with st.container(border=True):
            st.markdown('<div class="section-tag">Active Vehicle Limits</div>', unsafe_allow_html=True)
            st.markdown("### Current base limits by type")
            for v_name in ["Car", "Motorcycle", "Bus", "Truck"]:
                st.markdown(f"- **{v_name}:** `{st.session_state.vehicle_limits[v_name]} km/h` base limit")
    st.markdown("")
    st.markdown('<div class="warning">Important: speed values are illustrative estimates based on pixel movement and a configurable scale. They are not calibrated real-world measurements.</div>', unsafe_allow_html=True)

elif page == "Webcam Live":
    st.markdown('<div class="section-tag">Real-Time Camera Detection</div>', unsafe_allow_html=True)
    st.subheader("📷 Live webcam speed checker")
    st.write("Stream live camera input, track vehicles across frames, and compare each vehicle type against its speed limit.")

    with st.container(border=True):
        c1, c2, c3 = st.columns([1.4, 1, 1])
        with c1:
            webcam_zone = st.selectbox("Select road zone", list(SPEED_LIMITS.keys()), key="webcam_zone")
            st.caption(ZONE_DESCRIPTIONS[webcam_zone])
        with c2:
            camera_index = st.number_input("Camera index", min_value=0, max_value=5, value=0, step=1)
            st.caption("Use `0` for default webcam.")
        with c3:
            st.metric("Car limit in zone", f"{get_effective_limit(webcam_zone, 'Car'):.0f} km/h")
            st.caption(
                f"Moto: {get_effective_limit(webcam_zone, 'Motorcycle'):.0f} · "
                f"Bus: {get_effective_limit(webcam_zone, 'Bus'):.0f} · "
                f"Truck: {get_effective_limit(webcam_zone, 'Truck'):.0f}"
            )

        b1, b2 = st.columns(2)
        with b1:
            if st.button("▶ Start Webcam", type="primary", use_container_width=True, disabled=st.session_state.webcam_active):
                st.session_state.webcam_active = True
                st.rerun()
        with b2:
            if st.button("⏹ Stop Webcam", use_container_width=True, disabled=not st.session_state.webcam_active):
                st.session_state.webcam_active = False
                st.rerun()

    st.markdown("")
    st.markdown('<div class="warning">Tip: For classroom demos, you can point the webcam at a screen playing a traffic video or toy/model vehicles moving across the frame.</div>', unsafe_allow_html=True)
    st.markdown("")

    m_col1, m_col2, m_col3 = st.columns(3)
    tracked_placeholder = m_col1.empty()
    logged_placeholder = m_col2.empty()
    fps_placeholder = m_col3.empty()

    tracked_placeholder.metric("Vehicles tracked", 0)
    logged_placeholder.metric("Speeds logged", 0)
    fps_placeholder.metric("Live FPS", "—")

    frame_placeholder = st.empty()
    log_placeholder = st.empty()

    if st.session_state.webcam_active:
        cap = cv2.VideoCapture(int(camera_index))
        if not cap.isOpened():
            st.session_state.webcam_active = False
            st.error(f"Could not open camera index {camera_index}. Check camera permissions or try index 0/1.")
        else:
            model = get_model()
            previous_positions, smoothed_speeds, recorded_ids = {}, {}, set()
            run_records = []
            total_count = 0
            start_time = time.time()
            frame_count = 0
            source_label = f"Webcam #{int(camera_index)}"

            try:
                while st.session_state.webcam_active:
                    ok, frame = cap.read()
                    if not ok:
                        st.warning("Lost webcam frame stream. Stopping camera.")
                        st.session_state.webcam_active = False
                        break

                    frame_count += 1
                    elapsed_total = max(time.time() - start_time, 1e-3)
                    live_fps = frame_count / elapsed_total

                    frame, total_count = annotate_tracked_frame(
                        frame,
                        model,
                        webcam_zone,
                        elapsed_total,
                        confidence,
                        speed_scale,
                        previous_positions,
                        smoothed_speeds,
                        recorded_ids,
                        run_records,
                        total_count,
                        source_label,
                    )

                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

                    tracked_placeholder.metric("Vehicles tracked", total_count)
                    logged_placeholder.metric("Speeds logged", len(run_records))
                    fps_placeholder.metric("Live FPS", f"{live_fps:.1f}")

                    if run_records:
                        log_placeholder.dataframe(
                            pd.DataFrame(run_records).tail(8),
                            use_container_width=True,
                            hide_index=True,
                        )
            finally:
                cap.release()
                for rec in run_records:
                    save_record(rec)

elif page == "Video Analysis":
    st.markdown('<div class="section-tag">Computer Vision Pipeline</div>', unsafe_allow_html=True)
    st.subheader("🎥 Traffic video analysis")
    st.write("Upload a short traffic clip. The system will detect and track supported vehicles and check each vehicle type against its speed limit.")
    with st.container(border=True):
        a, b = st.columns([1.4, 1])
        with a:
            zone = st.selectbox("Select road zone", list(SPEED_LIMITS.keys()), key="video_zone")
            st.caption(ZONE_DESCRIPTIONS[zone])
        with b:
            st.metric("Car limit in zone", f"{get_effective_limit(zone, 'Car'):.0f} km/h")
            st.caption(
                f"Moto: {get_effective_limit(zone, 'Motorcycle'):.0f} · "
                f"Bus: {get_effective_limit(zone, 'Bus'):.0f} · "
                f"Truck: {get_effective_limit(zone, 'Truck'):.0f}"
            )
        uploaded = st.file_uploader("Choose a traffic video", type=VIDEO_EXTENSIONS, help="Recommended: a short, clear MP4 clip.")
    st.markdown("")
    st.markdown('<div class="warning">For best results, use a short video with visible vehicles and a mostly fixed camera. Perspective and camera movement can affect the estimate.</div>', unsafe_allow_html=True)
    st.markdown("")
    if uploaded:
        st.video(uploaded)
        if st.button("▶  Analyse video", type="primary", use_container_width=True):
            progress = st.progress(0)
            status = st.empty()
            try:
                with st.spinner("Loading AI model and analysing video…"):
                    output, run_records, tracked, frames = process_uploaded_video(
                        uploaded, zone, confidence, speed_scale, progress, status
                    )
                st.success("Video analysis completed.")
                st.session_state.processed_summary = {
                    "tracked": tracked, "frames": frames, "records": len(run_records)
                }
                st.markdown("### Analysis summary")
                x1, x2, x3 = st.columns(3)
                x1.metric("Vehicles tracked", tracked)
                x2.metric("Speed records", len(run_records))
                x3.metric("Frames analysed", f"{frames:,}")
                if output.exists() and output.stat().st_size:
                    st.video(output.read_bytes())
                    st.download_button(
                        "⬇ Download annotated video",
                        data=output.read_bytes(),
                        file_name="annotated_vehicle_output.mp4",
                        mime="video/mp4",
                        use_container_width=True,
                    )
                if run_records:
                    st.dataframe(pd.DataFrame(run_records), use_container_width=True, hide_index=True)
                else:
                    st.info("No vehicle speed estimates were recorded. Try a clearer or longer traffic clip.")
            except Exception as e:
                st.error(f"Could not analyse this video: {e}")
                st.info("Check that the required packages are installed and that the video file is valid.")
    else:
        st.info("Your uploaded video preview and analysis controls will appear here.")

elif page == "Manual Speed Check":
    st.markdown('<div class="section-tag">Interactive Simulator</div>', unsafe_allow_html=True)
    st.subheader("🧮 Manual speed checker")
    st.write("Select a vehicle type and road zone to test how different vehicles have different speed limits.")
    with st.container(border=True):
        with st.form("manual_speed_form"):
            c1, c2, c3 = st.columns(3)
            vehicle_type = c1.selectbox("Vehicle type", ["Car", "Motorcycle", "Bus", "Truck"])
            zone = c2.selectbox("Road zone", list(SPEED_LIMITS.keys()))
            speed = c3.number_input("Vehicle speed (km/h)", min_value=0.0, max_value=300.0, value=45.0, step=1.0)
            submitted = st.form_submit_button("Check speed", use_container_width=True)
    if submitted:
        record = create_record(zone, speed, vehicle_type, "—", "Manual Entry")
        save_record(record)
        limit = get_effective_limit(zone, vehicle_type)
        ratio = min(speed / max(limit, 1.0), 1.0)
        with st.container(border=True):
            r1, r2, r3 = st.columns(3)
            r1.metric("Entered Speed", f"{speed:.1f} km/h")
            r2.metric(f"{vehicle_type} Limit ({zone})", f"{limit:.1f} km/h")
            diff = speed - limit
            r3.metric("Difference", f"{diff:+.1f} km/h")
            st.progress(ratio)
            if record["Status"] == "Within limit":
                st.success(f"**{vehicle_type}** is within limit — {speed:.1f} km/h (limit: {limit:.1f} km/h in {zone}).")
            else:
                st.warning(f"**{vehicle_type}** is above limit — {speed:.1f} km/h (limit: {limit:.1f} km/h in {zone}).")
        st.dataframe(pd.DataFrame([record]), use_container_width=True, hide_index=True)

elif page == "Speed Zones":
    st.markdown('<div class="section-tag">Zone & Vehicle Limits</div>', unsafe_allow_html=True)
    st.subheader("🛣️ Vehicle & road-zone speed limits")
    st.write("Configure speed limits per vehicle type and compare them across road zones.")

    with st.container(border=True):
        render_vehicle_limit_editor()

    st.markdown("")
    highlight_zone = st.selectbox("Highlight a zone to inspect", list(SPEED_LIMITS.keys()), key="highlight_zone")
    st.caption(f"**{highlight_zone}:** {ZONE_DESCRIPTIONS[highlight_zone]}")

    v_cols = st.columns(4)
    for col, v_name in zip(v_cols, ["Car", "Motorcycle", "Bus", "Truck"]):
        with col:
            st.metric(f"{v_name} limit in {highlight_zone}", f"{get_effective_limit(highlight_zone, v_name):.1f} km/h")

    st.markdown("")
    zone_items = list(SPEED_LIMITS.items())
    for row_start in range(0, len(zone_items), 4):
        cols = st.columns(4)
        for col, (z_name, z_limit) in zip(cols, zone_items[row_start:row_start + 4]):
            with col:
                card_class = "zone-mini-card-active" if z_name == highlight_zone else "zone-mini-card"
                st.markdown(
                    f"""
                    <div class="{card_class}">
                        <div class="zone-mini-title">{z_name}</div>
                        <div class="zone-mini-speed">Car: {get_effective_limit(z_name, "Car"):.0f} · Truck: {get_effective_limit(z_name, "Truck"):.0f} km/h</div>
                        <div class="zone-mini-desc">{ZONE_DESCRIPTIONS[z_name]}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown("")
    matrix_rows = []
    for z_name in SPEED_LIMITS:
        matrix_rows.append({
            "Road Zone": z_name,
            "Car (km/h)": get_effective_limit(z_name, "Car"),
            "Motorcycle (km/h)": get_effective_limit(z_name, "Motorcycle"),
            "Bus (km/h)": get_effective_limit(z_name, "Bus"),
            "Truck (km/h)": get_effective_limit(z_name, "Truck"),
        })
    matrix_df = pd.DataFrame(matrix_rows)

    c_tbl, c_cht = st.columns([1.2, 1.2], gap="large")
    with c_tbl:
        with st.container(border=True):
            st.markdown("#### Speed Limits Matrix by Vehicle & Zone")
            st.dataframe(matrix_df, use_container_width=True, hide_index=True)
    with c_cht:
        with st.container(border=True):
            st.markdown("#### Comparison Across Zones")
            st.bar_chart(matrix_df.set_index("Road Zone"))

elif page == "Records & Reports":
    st.markdown('<div class="section-tag">Data & Export</div>', unsafe_allow_html=True)
    st.subheader("📊 Records & reports")
    session_df = current_records_df()
    saved_df = load_saved_records()
    if not session_df.empty:
        with st.container(border=True):
            st.markdown("### Current session")
            c1, c2, c3 = st.columns(3)
            c1.metric("Total records", len(session_df))
            c2.metric("Within limit", int((session_df["Status"] == "Within limit").sum()))
            c3.metric("Above limit", int((session_df["Status"] == "Above limit").sum()))

            f1, f2, f3 = st.columns(3)
            zone_filter = f1.selectbox("Filter by road zone", ["All Zones"] + sorted(session_df["Road Zone"].unique().tolist()))
            vehicle_filter = f2.selectbox("Filter by vehicle type", ["All Vehicles"] + sorted(session_df["Vehicle"].unique().tolist()))
            status_filter = f3.selectbox("Filter by status", ["All Statuses", "Within limit", "Above limit"])

            filtered_df = session_df.copy()
            if zone_filter != "All Zones":
                filtered_df = filtered_df[filtered_df["Road Zone"] == zone_filter]
            if vehicle_filter != "All Vehicles":
                filtered_df = filtered_df[filtered_df["Vehicle"] == vehicle_filter]
            if status_filter != "All Statuses":
                filtered_df = filtered_df[filtered_df["Status"] == status_filter]

            st.dataframe(filtered_df, use_container_width=True, hide_index=True)

            if "Vehicle" in session_df.columns:
                avg_by_type = session_df.groupby("Vehicle", as_index=False)["Estimated Speed (km/h)"].mean()
                st.markdown("#### Average estimated speed by vehicle type")
                st.bar_chart(avg_by_type.set_index("Vehicle"), y="Estimated Speed (km/h)", color="#2dd4bf")

            csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
            st.download_button("⬇ Download filtered CSV", csv_bytes, "vehicle_session_records.csv", "text/csv")
    else:
        st.info("No records have been created in this session yet.")
    if not saved_df.empty:
        with st.container(border=True):
            st.markdown("### Saved history")
            st.dataframe(saved_df, use_container_width=True, hide_index=True)
            st.download_button("⬇ Download all saved records", saved_df.to_csv(index=False).encode("utf-8"),
                               "vehicle_records.csv", "text/csv", key="download_all")
    else:
        st.caption("The saved history file will be created automatically when the first record is saved.")

st.divider()
st.markdown(
    '<div style="text-align:center;color:#6fa09c;font-size:.85rem;padding:8px 0">'
    'AI VEHICLE SPEED ZONE CHECKER • SCHOOL INNOVATION PROJECT<br>'
    'Educational prototype · Approximate speed estimates only</div>',
    unsafe_allow_html=True,
)