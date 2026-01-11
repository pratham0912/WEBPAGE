from flask import Flask, Response, render_template, jsonify, request, redirect, url_for, session, send_file
import cv2, threading, time, io, numpy as np, serial
from datetime import datetime
import pyrealsense2 as rs

app = Flask(__name__)
app.secret_key = "team_automatons_secret_key"

# ---------------- GLOBALS ----------------
latest_data = {"latitude": "N/A", "longitude": "N/A"}
saved_coords = []
astrobio_sensors = {
    "NPK": "80 mg/kg",
    "AHT21": "25°C / 58%",
    "MQ2": "Clean air",
    "MQ7": "Low CO",
    "BMP180": "1012 hPa"
}
timer_start_time = None
TOTAL_SECONDS = 30 * 60  # 30 minutes

# ============================================================
#              REALSENSE (Viewer-assisted + Direction logic)
# ============================================================
rs_frames = {"rgb": None, "depth": None}
rs_lock = threading.Lock()

def analyze_depth_direction(depth_frame, color_img):
    """
    Analyze RealSense depth to determine free direction (LEFT, STRAIGHT, RIGHT, STOP)
    and overlay on the RGB frame with adaptive thresholds.
    """
    depth_img = np.asanyarray(depth_frame.get_data()).astype(np.float32)
    height, width = depth_img.shape
    thirds = [0, width // 3, 2 * width // 3, width]
    names = ["LEFT", "STRAIGHT", "RIGHT"]
    available = []

    # --- Adaptive thresholding based on average depth ---
    mean_depth = np.mean(depth_img[depth_img > 0])
    if np.isnan(mean_depth) or mean_depth == 0:
        mean_depth = 1500
    distance_thresh = max(800, min(2000, mean_depth * 0.8))  # dynamic based on scene depth

    # --- Analyze each region ---
    for i in range(3):
        section = depth_img[:, thirds[i]:thirds[i + 1]]
        valid = (section > 0)
        if np.count_nonzero(valid) == 0:
            continue
        close_ratio = np.sum((section < distance_thresh) & valid) / np.count_nonzero(valid)

        # 🟢 Consider region free if <40% pixels are too close
        if close_ratio < 0.4:
            available.append(names[i])

        # Draw rectangle with zone status
        color = (0, 255, 0) if close_ratio < 0.4 else (0, 0, 255)
        cv2.rectangle(color_img, (thirds[i], 0), (thirds[i + 1], 40), color, -1)
        text = f"{names[i]} {int(close_ratio*100)}%"
        cv2.putText(color_img, text, (thirds[i] + 10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # --- Decide motion ---
    if len(available) == 0:
        cv2.putText(color_img, "STOP", (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)
    else:
        best = available[len(available)//2]  # Prefer middle-most free region
        cv2.putText(color_img, f"GO {best}", (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 5)

    return color_img


def realsense_thread():
    """Handles RealSense RGB + Depth with direction overlay."""
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    align = rs.align(rs.stream.color)
    colorizer = rs.colorizer()

    try:
        pipeline.start(config)
        print("✅ RealSense started (with direction detection)")
    except Exception as e:
        print(f"⚠️ RealSense start failed: {e}")
        return

    while True:
        try:
            frames = pipeline.wait_for_frames(timeout_ms=5000)
            aligned = align.process(frames)
            depth_frame = aligned.get_depth_frame()
            color_frame = aligned.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            color_img = np.asanyarray(color_frame.get_data())
            depth_colored = np.asanyarray(colorizer.colorize(depth_frame).get_data())

            # 🔹 Direction overlay on RGB frame
            color_img = analyze_depth_direction(depth_frame, color_img)

            with rs_lock:
                rs_frames["rgb"] = color_img
                rs_frames["depth"] = depth_colored

        except Exception as e:
            print(f"⚠️ RealSense frame error: {e}")
            time.sleep(0.5)

# ============================================================
#              WEBCAM (confirmed index 2)
# ============================================================
webcam_frame = None
webcam_lock = threading.Lock()

def webcam_thread():
    """Handles PC webcam separately."""
    global webcam_frame
    cam_index = 2
    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("⚠️ Webcam not accessible.")
        return
    print(f"✅ Webcam started at index {cam_index}")
    while True:
        ret, frame = cap.read()
        if ret:
            with webcam_lock:
                webcam_frame = frame.copy()
        time.sleep(0.03)

# ============================================================
#              GPS (Arduino COM6)
# ============================================================
try:
    arduino = serial.Serial(port='COM6', baudrate=9600, timeout=1)
    print("✅ Arduino serial connected on COM6")
except Exception as e:
    arduino = None
    print(f"⚠️ Serial init error (ignored): {e}")

def gps_thread():
    """Continuously read GPS data."""
    while True:
        try:
            if arduino and arduino.in_waiting > 0:
                line = arduino.readline().decode('utf-8', errors='ignore').strip()
                if "Latitude" in line and "Longitude" in line:
                    parts = line.split(",")
                    lat = parts[0].split(":")[-1].strip()
                    lon = parts[1].split(":")[-1].strip()
                    latest_data.update({"latitude": lat, "longitude": lon})
        except Exception:
            pass
        time.sleep(0.5)

# ============================================================
#              STREAM GENERATOR
# ============================================================
def generate_frames(camera_id):
    while True:
        try:
            frame = None
            if camera_id == 0:
                with rs_lock:
                    frame = rs_frames["rgb"].copy() if rs_frames["rgb"] is not None else None
            elif camera_id == 1:
                with rs_lock:
                    frame = rs_frames["depth"].copy() if rs_frames["depth"] is not None else None
            elif camera_id == 2:
                with webcam_lock:
                    frame = webcam_frame.copy() if webcam_frame is not None else None

            if frame is None:
                time.sleep(0.05)
                continue

            ok, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if not ok:
                continue

            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        except Exception as e:
            print(f"Stream error ({camera_id}): {e}")
            time.sleep(0.1)

# ============================================================
#              TIMER ROUTES
# ============================================================
@app.route('/start_timer', methods=['POST'])
def start_timer():
    global timer_start_time
    if timer_start_time is None:
        timer_start_time = time.time()
        return jsonify({"ok": True, "msg": "Timer started"})
    return jsonify({"ok": False, "msg": "Timer already running"})

@app.route('/timer_status')
def timer_status():
    global timer_start_time
    if timer_start_time is None:
        return jsonify({"running": False, "remaining": TOTAL_SECONDS})
    elapsed = int(time.time() - timer_start_time)
    remaining = max(TOTAL_SECONDS - elapsed, 0)
    return jsonify({"running": True, "remaining": remaining, "done": remaining == 0})

# ============================================================
#              FLASK GUI ROUTES
# ============================================================
@app.route('/')
def index():
    """Main dashboard — loads current selected camera."""
    selected = session.get("selected_camera", 0)
    if selected not in [0, 1, 2]:
        selected = 0
    return render_template("index.html", camera_id=selected, saved_coords=saved_coords)

@app.route('/all_cameras')
def all_cameras():
    """List all camera sources."""
    cameras = [
        (0, "RealSense RGB (with Direction)"),
        (1, "RealSense Depth"),
        (2, "PC Webcam")
    ]
    return render_template("all_cameras.html", cameras=cameras)

@app.route('/select_camera/<int:camera_id>')
def select_camera(camera_id):
    """Select camera and redirect back to dashboard."""
    if camera_id not in [0, 1, 2]:
        return redirect(url_for('all_cameras'))
    session["selected_camera"] = camera_id
    return redirect(url_for("index"))

@app.route('/camera/<int:camera_id>')
def camera_feed(camera_id):
    if camera_id not in [0, 1, 2]:
        return "Invalid camera", 404
    return Response(generate_frames(camera_id), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/capture/<int:camera_id>')
def capture(camera_id):
    frame = None
    if camera_id == 0:
        with rs_lock:
            frame = rs_frames["rgb"].copy() if rs_frames["rgb"] is not None else None
    elif camera_id == 1:
        with rs_lock:
            frame = rs_frames["depth"].copy() if rs_frames["depth"] is not None else None
    elif camera_id == 2:
        with webcam_lock:
            frame = webcam_frame.copy() if webcam_frame is not None else None

    if frame is None:
        return "No frame available", 400

    overlay = f"Lat: {latest_data['latitude']}, Lon: {latest_data['longitude']}"
    cv2.putText(frame, overlay, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
    _, buf = cv2.imencode('.jpg', frame)
    return send_file(io.BytesIO(buf.tobytes()), mimetype='image/jpeg',
                     as_attachment=True, download_name=f"capture_{camera_id}_{datetime.now().strftime('%H%M%S')}.jpg")

@app.route('/data')
def data():
    return jsonify(latest_data)

@app.route('/sensors')
def sensors():
    return jsonify(astrobio_sensors)

# ============================================================
#              MAIN
# ============================================================
if __name__ == "__main__":
    print("🚀 TEAM AUTOMATONS Base Station running at http://127.0.0.1:5000")
    threading.Thread(target=realsense_thread, daemon=True).start()
    threading.Thread(target=webcam_thread, daemon=True).start()
    threading.Thread(target=gps_thread, daemon=True).start()
    app.run(host="0.0.0.0", port=5000, threaded=True)
