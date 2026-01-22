import streamlit as st
import cv2
import time
import numpy as np
from ultralytics import YOLO
from collections import deque

from utils.helper import draw_box, get_center
from utils.pothole import pothole_alert
from utils.blindspot import check_blindspot

# -----------------------------
# Page Config + Styling
# -----------------------------
st.set_page_config(page_title="ADAS Safety System", layout="wide")

st.markdown("""
<style>
.main-title {
    font-size: 44px;
    font-weight: 900;
    margin-bottom: 0px;
}
.sub-title {
    color: #6b7280;
    font-size: 16px;
    margin-top: -5px;
    margin-bottom: 14px;
}
.card {
    padding: 14px 16px;
    border-radius: 18px;
    border: 1px solid rgba(0,0,0,0.08);
    background: rgba(255,255,255,0.9);
    box-shadow: 0px 6px 16px rgba(0,0,0,0.06);
    margin-bottom: 12px;
}
.card h3 {
    margin: 0px;
    font-size: 14px;
    font-weight: 800;
    color: #111827;
    opacity: 0.85;
    text-transform: uppercase;
    letter-spacing: 0.8px;
}
.card p {
    margin: 8px 0px 0px 0px;
    font-size: 26px;
    font-weight: 900;
}
.small {
    font-size: 14px !important;
    font-weight: 600 !important;
    color: #374151 !important;
}
.badge {
    display: inline-block;
    padding: 7px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 800;
    margin-top: 10px;
    border: 1px solid rgba(0,0,0,0.07);
    background: rgba(255,255,255,0.7);
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">ADAS Safety System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Forward Collision Warning (TTC) • Pothole Detection • Blind Spot Detection</div>', unsafe_allow_html=True)

# -----------------------------
# Load Models (cached)
# -----------------------------
@st.cache_resource
def load_models():
    vehicle = YOLO("yolov8n.pt")
    pothole = YOLO("models/pothole.pt")
    return vehicle, pothole

vehicle_model, pothole_model = load_models()

# -----------------------------
# Sidebar Controls
# -----------------------------
st.sidebar.header("⚙️ Controls")

video_file = st.sidebar.file_uploader(
    "Upload Road Video",
    type=["mp4", "avi", "mov"],
    key="road_video_uploader"
)

conf_vehicle = st.sidebar.slider("Vehicle Confidence", 0.10, 0.90, 0.35, 0.05)
conf_pothole = st.sidebar.slider("Pothole Confidence", 0.01, 0.90, 0.10, 0.01)

speed_mode = st.sidebar.selectbox("Speed Mode", ["Fast", "Balanced", "Accurate"], index=1)

show_boxes = st.sidebar.checkbox("Show Bounding Boxes", True)
show_roi = st.sidebar.checkbox("Show Blind Spot ROI", True)

start = st.sidebar.button("▶ Start")
stop = st.sidebar.button("⏹ Stop")

if "run_detection" not in st.session_state:
    st.session_state.run_detection = False

if start:
    st.session_state.run_detection = True
if stop:
    st.session_state.run_detection = False

# Speed mode settings
if speed_mode == "Fast":
    vehicle_imgsz = 480
    pothole_imgsz = 640
elif speed_mode == "Balanced":
    vehicle_imgsz = 640
    pothole_imgsz = 960
else:
    vehicle_imgsz = 960
    pothole_imgsz = 1280

# -----------------------------
# Helpers (smoothing + TTC)
# -----------------------------
pothole_history = deque(maxlen=8)
fps_list = deque(maxlen=15)
ttc_history = deque(maxlen=8)

prev_area = None
prev_time = None

def color_text_fcw(state):
    if state == "DANGER":
        return "rgb(220,38,38)"
    if state == "WARNING":
        return "rgb(234,179,8)"
    return "rgb(34,197,94)"

def get_fcw_state_from_ttc(ttc_value):
    if ttc_value is None:
        return "SAFE"
    if ttc_value < 1.5:
        return "DANGER"
    elif ttc_value < 3.0:
        return "WARNING"
    return "SAFE"

# -----------------------------
# UI Layout
# -----------------------------
left, right = st.columns([2.2, 1])

frame_placeholder = left.empty()

fcw_card = right.empty()
pothole_card = right.empty()
blindspot_card = right.empty()
stats_card = right.empty()

# -----------------------------
# Main Run
# -----------------------------
if video_file is None:
    st.info("📌 Upload a video from the sidebar to begin.")
    st.stop()

if not st.session_state.run_detection:
    #xst.info("Click ▶start")
    st.stop()

with open("temp_video.mp4", "wb") as f:
    f.write(video_file.read())

cap = cv2.VideoCapture("temp_video.mp4")

while cap.isOpened() and st.session_state.run_detection:
    ret, frame = cap.read()
    if not ret:
        break

    start_t = time.time()

    frame_h, frame_w, _ = frame.shape

    # -----------------------------
    # Vehicle detection
    # -----------------------------
    vehicle_results = vehicle_model.predict(frame, conf=conf_vehicle, imgsz=vehicle_imgsz, verbose=False)[0]

    # -----------------------------
    # Pothole detection
    # -----------------------------
    pothole_results = pothole_model.predict(frame, conf=conf_pothole, imgsz=pothole_imgsz, verbose=False)[0]

    # -----------------------------
    # TTC FCW: choose best target near center
    # -----------------------------
    best_score = 0
    best_target = None
    vehicle_count = 0

    for box in vehicle_results.boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])

        if cls in [0, 2, 3, 5, 7] and conf >= conf_vehicle:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            area = (x2 - x1) * (y2 - y1)
            cx, cy = get_center(x1, y1, x2, y2)

            vehicle_count += 1

            center_weight = 1 - (abs(cx - frame_w / 2) / (frame_w / 2))
            score = area * max(center_weight, 0.2)

            if score > best_score:
                best_score = score
                best_target = (x1, y1, x2, y2, cls, conf)

            if show_boxes:
                draw_box(frame, x1, y1, x2, y2,
                         f"{vehicle_model.names[cls]} {conf:.2f}", (255, 0, 0))

    ttc = None
    if best_target is not None:
        x1, y1, x2, y2, cls, conf = best_target
        current_area = (x2 - x1) * (y2 - y1)
        now = time.time()

        if prev_area is not None and prev_time is not None:
            dt = now - prev_time
            dA = current_area - prev_area
            if dt > 0 and dA > 0:
                ttc = current_area / (dA / dt)

        prev_area = current_area
        prev_time = now

    if ttc is not None and ttc < 20:
        ttc_history.append(ttc)

    ttc_smooth = float(np.median(ttc_history)) if len(ttc_history) > 0 else None
    fcw_state = get_fcw_state_from_ttc(ttc_smooth)

    # -----------------------------
    # Pothole detection + smoothing
    # -----------------------------
    pothole_count = 0
    for box in pothole_results.boxes:
        conf = float(box.conf[0])
        if conf >= conf_pothole:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            pothole_count += 1
            if show_boxes:
                draw_box(frame, x1, y1, x2, y2, f"POTHOLE {conf:.2f}", (0, 0, 255))

    pothole_history.append(pothole_count)
    smoothed_potholes = int(np.mean(pothole_history))
    pothole_state, _ = pothole_alert(smoothed_potholes)

    # -----------------------------
    # Blind spot detection
    # -----------------------------
    blindspot_state = "CLEAR"

    if show_roi:
        cv2.rectangle(frame, (0, int(frame_h * 0.4)),
                      (int(frame_w * 0.25), frame_h), (255, 255, 0), 2)
        cv2.rectangle(frame, (int(frame_w * 0.75), int(frame_h * 0.4)),
                      (frame_w, frame_h), (255, 255, 0), 2)

    for box in vehicle_results.boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])

        if cls in [2, 3, 5, 7] and conf >= conf_vehicle:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx, cy = get_center(x1, y1, x2, y2)

            blindspot_state, _ = check_blindspot(cx, cy, frame_w, frame_h)
            if blindspot_state != "CLEAR":
                if show_boxes:
                    draw_box(frame, x1, y1, x2, y2, blindspot_state, (0, 0, 255))
                break

    # -----------------------------
    # FPS
    # -----------------------------
    end_t = time.time()
    fps = 1 / max((end_t - start_t), 1e-6)
    fps_list.append(fps)
    avg_fps = int(np.mean(fps_list))

    cv2.putText(frame, f"FPS: {avg_fps}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # Convert to RGB for Streamlit
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

    # -----------------------------
    # UI Cards
    # -----------------------------
    fcw_card.markdown(f"""
    <div class="card">
        <h3>Forward Collision Warning (TTC)</h3>
        <p style="color:{color_text_fcw(fcw_state)};">{fcw_state}</p>
        <span class="badge small">TTC: <b>{'N/A' if ttc_smooth is None else f'{ttc_smooth:.2f} sec'}</b></span>
    </div>
    """, unsafe_allow_html=True)

    pothole_card.markdown(f"""
    <div class="card">
        <h3>Pothole Detection</h3>
        <p style="color:{'rgb(220,38,38)' if pothole_state!='ROAD OK' else 'rgb(34,197,94)'};">{pothole_state}</p>
        <span class="badge small">Detected (smoothed): <b>{smoothed_potholes}</b></span>
    </div>
    """, unsafe_allow_html=True)

    blindspot_card.markdown(f"""
    <div class="card">
        <h3>Blind Spot</h3>
        <p style="color:{'rgb(220,38,38)' if blindspot_state!='CLEAR' else 'rgb(34,197,94)'};">{blindspot_state}</p>
        <span class="badge small">ROI based zone detection</span>
    </div>
    """, unsafe_allow_html=True)

    stats_card.markdown(f"""
    <div class="card">
        <h3>Live Stats</h3>
        <p class="small">Vehicles Detected: <b>{vehicle_count}</b></p>
        <p class="small">Potholes Detected: <b>{smoothed_potholes}</b></p>
        <p class="small">FPS (avg): <b>{avg_fps}</b></p>
        <p class="small">Speed Mode: <b>{speed_mode}</b></p>
    </div>
    """, unsafe_allow_html=True)

cap.release()
st.session_state.run_detection = False
st.warning("✅ Video ended or detection stopped.")
