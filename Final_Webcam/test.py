from flask import Flask, Response, render_template, jsonify, request, send_file
import cv2, threading, time, io, numpy as np, serial, platform, subprocess, glob, signal, sys
from datetime import datetime
import pyrealsense2 as rs

# ============================================================
# Flask setup
# ============================================================
app = Flask(__name__)
app.secret_key = "team_automatons_secret_key"

# ============================================================
# Global state
# ============================================================
latest_data = {"latitude": "N/A", "longitude": "N/A"}
saved_coords = []

astrobio_sensors = {
    "NPK": "80 mg/kg",
    "AHT21": "25°C / 58%",
    "MQ2": "Clean air",
    "MQ7": "Low CO",
    "BMP180": "1012 hPa"
}

# ============================================================
# Panorama state
# ============================================================
panorama_frames = []
panorama_lock = threading.Lock()

# ============================================================
# RealSense (EXCLUSIVE ownership)
# ============================================================
rs_frames = {"rgb": None, "depth": None}
rs_lock = threading.Lock()
rs_pipeline = None  # Store pipeline for cleanup

def realsense_thread():
    global rs_pipeline
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    colorizer = rs.colorizer()

    try:
        pipeline.start(config)
        rs_pipeline = pipeline  # Store for cleanup
        print("✅ RealSense started")
    except Exception as e:
        print("❌ RealSense failed:", e)
        return

    while True:
        try:
            frames = pipeline.wait_for_frames(timeout_ms=5000)
            color = frames.get_color_frame()
            depth = frames.get_depth_frame()
            
            # Only update if both frames are valid
            if color and depth:
                with rs_lock:
                    rs_frames["rgb"] = np.asanyarray(color.get_data())
                    rs_frames["depth"] = np.asanyarray(
                        colorizer.colorize(depth).get_data()
                    )

        except Exception as e:
            print("⚠️ RealSense runtime error:", e)
            time.sleep(1)

# ============================================================
# OpenCV Webcams (IMPROVED IMPLEMENTATION)
# ============================================================
opencv_frames = {}  # key: device path
opencv_caps = {}  # key: device path
camera_id_map = {}  # numeric_id -> device path
opencv_lock = threading.Lock()
stop_webcam_threads = False  # Flag for graceful thread shutdown

def webcam_reader(dev, cap):
    """Read frames from webcam with frame skipping to reduce bandwidth"""
    frame_skip = 0
    consecutive_failures = 0
    max_failures = 30  # Stop after 30 consecutive failures
    
    while not stop_webcam_threads:
        ret, frame = cap.read()
        frame_skip += 1

        if ret and frame is not None and frame.size > 0:
            consecutive_failures = 0  # Reset failure counter
            # Skip every other frame to reduce load
            if frame_skip % 2 == 0:
                with opencv_lock:
                    opencv_frames[dev] = frame.copy()
        else:
            consecutive_failures += 1
            if consecutive_failures >= max_failures:
                print(f"⚠️ Camera {dev} failed {max_failures} times, stopping thread")
                break
            time.sleep(0.03)  # Small delay to reduce CPU load

def try_camera_with_formats(dev):
    """Try multiple format combinations for stubborn cameras"""
    
    # List of resolution/fps combinations to try (from lowest to highest)
    configs = [
        (160, 120, 10),   # Ultra low
        (176, 144, 10),   # QCIF
        (320, 240, 10),   # QVGA low fps
        (320, 240, 15),   # QVGA medium fps
        (352, 288, 15),   # CIF
        (640, 480, 10),   # VGA low fps
    ]

    for width, height, fps in configs:
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)

        if not cap.isOpened():
            continue

        # Try MJPEG format first (often more compatible)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M','J','P','G'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        time.sleep(0.4)  # Longer settle time

        # Try to read multiple frames
        for attempt in range(10):
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                print(f"   ✅ SUCCESS with {width}x{height} @ {fps}fps (MJPEG)")
                return cap, frame
            time.sleep(0.15)

        # If MJPEG failed, try YUYV
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('Y','U','Y','V'))
        time.sleep(0.3)

        for attempt in range(10):
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                print(f"   ✅ SUCCESS with {width}x{height} @ {fps}fps (YUYV)")
                return cap, frame
            time.sleep(0.15)

        cap.release()

    return None, None

def init_webcams():
    """Initialize all available webcams with aggressive format testing"""
    video_devices = []

    # Method 1: Try by-id first (more reliable naming)
    by_id_devices = sorted(glob.glob("/dev/v4l/by-id/*"))
    print("🔍 Scanning /dev/v4l/by-id/...")

    seen_bases = set()
    for dev in by_id_devices:
        # Extract base name without index suffix
        base = dev.replace("-video-index1", "").replace("-video-index0", "")

        # Only add each physical camera once (index0 is the main video stream)
        if base not in seen_bases and "index0" in dev:
            video_devices.append(dev)
            seen_bases.add(base)
            print(f"   Found: {dev}")

    # Method 2: Fallback to /dev/video* if by-id has few results
    if len(video_devices) < 3:
        print("🔍 Fallback to /dev/video* devices...")
        video_num_devices = sorted(glob.glob("/dev/video[0-9]*"))

        # Filter out devices already captured by by-id
        for dev in video_num_devices:
            # Skip if it's a metadata device (usually odd numbers)
            dev_num = int(dev.replace("/dev/video", ""))
            if dev_num % 2 == 0:  # Only even numbers (video streams)
                video_devices.append(dev)
                print(f"   Found: {dev}")

    print(f"\n🎥 Attempting to initialize {len(video_devices)} camera devices:")
    print("=" * 60)

    cam_id = 10
    successful_cams = 0

    for dev in video_devices:
        print(f"\n📹 Testing: {dev}")
        print("   ⚙️ Trying multiple format combinations...")

        # Use aggressive format testing
        cap, test_frame = try_camera_with_formats(dev)

        if cap is None or test_frame is None:
            print(f"   ❌ Failed all format combinations")
            if cap:
                cap.release()
            continue

        # Success! Store the camera
        actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = int(cap.get(cv2.CAP_PROP_FPS))

        print(f"   📐 Final Resolution: {actual_width}x{actual_height} @ {actual_fps}fps")
        print(f"   🆔 Assigned ID: {cam_id}")

        opencv_caps[dev] = cap
        camera_id_map[cam_id] = dev

        # Start reader thread
        threading.Thread(
            target=webcam_reader,
            args=(dev, cap),
            daemon=True
        ).start()

        cam_id += 1
        successful_cams += 1

        # Longer delay between camera initializations to prevent USB bus saturation
        time.sleep(0.8)

    print("\n" + "=" * 60)
    print(f"✅ Successfully initialized {successful_cams}/{len(video_devices)} cameras")
    print("=" * 60 + "\n")

    if successful_cams < len(video_devices):
        failed = len(video_devices) - successful_cams
        print(f"⚠️ {failed} camera(s) failed to initialize")
        print("   Possible causes:")
        print("   • USB bandwidth exhaustion (try different USB ports)")
        print("   • Incompatible camera firmware")
        print("   • Camera requires specific driver settings")
        print("   • USB hub power limitation")
        print("\n   Try running: v4l2-ctl --list-formats-ext -d [device]")
        print("   to see supported formats for each camera\n")

# ============================================================
# GPS (IMPROVED ERROR HANDLING)
# ============================================================
arduino = None

def init_gps():
    """Initialize GPS serial connection with better error handling"""
    global arduino
    try:
        # Try different common ports
        ports_to_try = ["COM6", "/dev/ttyUSB0", "/dev/ttyACM0"]
        for port in ports_to_try:
            try:
                arduino = serial.Serial(port, 9600, timeout=1)
                print(f"✅ GPS connected on {port}")
                return
            except:
                continue
        print("⚠️ GPS not connected (no valid port found)")
    except Exception as e:
        print(f"⚠️ GPS initialization error: {e}")

def gps_thread():
    """GPS reading thread with better error handling"""
    while True:
        try:
            if arduino and arduino.is_open and arduino.in_waiting:
                line = arduino.readline().decode(errors="ignore").strip()
                if "Latitude" in line and "Longitude" in line:
                    parts = line.split(",")
                    if len(parts) >= 2:
                        latest_data["latitude"] = parts[0].split(":")[-1].strip()
                        latest_data["longitude"] = parts[1].split(":")[-1].strip()
        except Exception as e:
            print(f"⚠️ GPS read error: {e}")
            time.sleep(2)  # Longer delay on error
            continue
        time.sleep(0.5)

# ============================================================
# MJPEG generator
# ============================================================
def generate_frames(camera_id):
    """Generate MJPEG stream for a specific camera"""
    empty_frame_count = 0
    max_empty_frames = 100  # Stop after 100 empty frames
    
    while True:
        frame = None

        if camera_id == 0:
            with rs_lock:
                frame = rs_frames["rgb"]

        elif camera_id == 1:
            with rs_lock:
                frame = rs_frames["depth"]

        elif camera_id >= 10:
            dev = camera_id_map.get(camera_id)
            if dev:
                with opencv_lock:
                    frame = opencv_frames.get(dev)

        if frame is None:
            empty_frame_count += 1
            if empty_frame_count >= max_empty_frames:
                print(f"⚠️ Camera {camera_id} stopped producing frames")
                break
            time.sleep(0.05)
            continue
        
        empty_frame_count = 0  # Reset counter when we get a frame

        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" +
            buf.tobytes() +
            b"\r\n"
        )

# ============================================================
# Routes (ALL PRESERVED WITH IMPROVEMENTS)
# ============================================================
@app.route("/")
def index():
    cam = request.args.get("camera", default=0, type=int)
    return render_template("index.html", selected_camera=cam)

@app.route("/all_cameras")
def all_cameras():
    return render_template("all_cameras.html")

@app.route("/camera/<int:camera_id>")
def camera_feed(camera_id):
    return Response(
        generate_frames(camera_id),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

@app.route("/available_cameras")
def available_cameras():
    """Return list of all available cameras"""
    cams = [
        {"id": 0, "label": "RealSense RGB"},
        {"id": 1, "label": "RealSense Depth"}
    ]

    for cid, dev in sorted(camera_id_map.items()):
        # Create friendly name from device path
        if "by-id" in dev:
            name = dev.split("/")[-1]
            name = name.replace("usb-", "").replace("_", " ")
            name = name.split("-video")[0]
        else:
            name = f"Webcam {dev}"

        cams.append({"id": cid, "label": f"Camera {cid}: {name}"})

    return jsonify({"cameras": cams})

@app.route("/capture/<int:camera_id>")
def capture(camera_id):
    """Capture a single frame from specified camera"""
    frame = None

    if camera_id == 0:
        with rs_lock:
            if rs_frames["rgb"] is not None:
                frame = rs_frames["rgb"].copy()

    elif camera_id == 1:
        with rs_lock:
            if rs_frames["depth"] is not None:
                frame = rs_frames["depth"].copy()

    elif camera_id >= 10:
        dev = camera_id_map.get(camera_id)
        if dev:
            with opencv_lock:
                if dev in opencv_frames:
                    frame = opencv_frames[dev].copy()

    if frame is None:
        return jsonify({"error": "No frame available from this camera"}), 400

    # Add GPS overlay
    cv2.putText(
        frame,
        f"Lat:{latest_data['latitude']} Lon:{latest_data['longitude']}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    _, buf = cv2.imencode(".jpg", frame)
    return send_file(
        io.BytesIO(buf.tobytes()),
        mimetype="image/jpeg",
        as_attachment=True,
        download_name=f"capture_{camera_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
    )

# ============================================================
# Panorama APIs
# ============================================================
@app.route("/panorama/add/<int:camera_id>", methods=["POST"])
def panorama_add(camera_id):
    """Add a frame to panorama sequence"""
    frame = None

    if camera_id == 0:
        with rs_lock:
            if rs_frames["rgb"] is not None:
                frame = rs_frames["rgb"].copy()

    elif camera_id == 1:
        with rs_lock:
            if rs_frames["depth"] is not None:
                frame = rs_frames["depth"].copy()

    elif camera_id >= 10:
        dev = camera_id_map.get(camera_id)
        if dev:
            with opencv_lock:
                if dev in opencv_frames:
                    frame = opencv_frames[dev].copy()

    if frame is None:
        return jsonify({"error": "No frame available"}), 400

    with panorama_lock:
        panorama_frames.append(frame)

    return jsonify({"frames": len(panorama_frames)})

@app.route("/panorama/stitch")
def panorama_stitch():
    """Stitch panorama frames together"""
    with panorama_lock:
        if len(panorama_frames) < 2:
            return jsonify({"error": "Minimum 2 frames required"}), 400
        imgs = panorama_frames.copy()
        panorama_frames.clear()

    try:
        stitcher = cv2.Stitcher_create()
        status, pano = stitcher.stitch(imgs)

        if status != cv2.Stitcher_OK:
            return jsonify({"error": f"Stitching failed with status {status}"}), 500

        # Add GPS overlay
        cv2.putText(
            pano,
            f"Lat:{latest_data['latitude']} Lon:{latest_data['longitude']}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )

        _, buf = cv2.imencode(".jpg", pano)
        return send_file(
            io.BytesIO(buf.tobytes()),
            mimetype="image/jpeg",
            as_attachment=True,
            download_name=f"panorama_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        )
    except Exception as e:
        return jsonify({"error": f"Error during stitching: {str(e)}"}), 500

# ============================================================
# Data APIs
# ============================================================
@app.route("/data")
def data():
    return jsonify(latest_data)

@app.route("/sensors")
def sensors():
    return jsonify(astrobio_sensors)

@app.route("/store_coord", methods=["POST"])
def store_coord():
    d = request.json
    if not d or "latitude" not in d or "longitude" not in d:
        return jsonify({"error": "Missing latitude or longitude"}), 400
    
    saved_coords.append({
        "latitude": d["latitude"],
        "longitude": d["longitude"],
        "ts": datetime.now().strftime("%H:%M:%S")
    })
    return jsonify({"ok": True, "total": len(saved_coords)})

@app.route("/debug/cameras")
def debug_cameras():
    """Debug endpoint to see camera status"""
    info = {
        "total_mapped": len(camera_id_map),
        "realsense_rgb_active": rs_frames["rgb"] is not None,
        "realsense_depth_active": rs_frames["depth"] is not None,
        "cameras": []
    }

    for cid, dev in sorted(camera_id_map.items()):
        has_frame = dev in opencv_frames
        cap_open = opencv_caps.get(dev) and opencv_caps[dev].isOpened()
        info["cameras"].append({
            "id": cid,
            "device": dev,
            "has_frame": has_frame,
            "capture_open": cap_open
        })

    return jsonify(info)

# ============================================================
# Graceful Shutdown
# ============================================================
def cleanup(sig=None, frame=None):
    """Clean up all resources"""
    global stop_webcam_threads
    
    print("\n🧹 Cleaning up cameras...")
    
    # Stop webcam reader threads
    stop_webcam_threads = True
    time.sleep(0.5)  # Give threads time to exit
    
    # Release OpenCV cameras
    for dev, cap in opencv_caps.items():
        print(f"   Releasing {dev}")
        try:
            cap.release()
        except Exception as e:
            print(f"   Error releasing {dev}: {e}")
    
    # Stop RealSense
    if rs_pipeline:
        try:
            rs_pipeline.stop()
            print("   RealSense stopped")
        except Exception as e:
            print(f"   Error stopping RealSense: {e}")
    
    # Close GPS
    if arduino and arduino.is_open:
        try:
            arduino.close()
            print("   GPS serial closed")
        except Exception as e:
            print(f"   Error closing GPS: {e}")
    
    print("✅ Cleanup complete")
    sys.exit(0)

signal.signal(signal.SIGINT, cleanup)
signal.signal(signal.SIGTERM, cleanup)

# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("🚀 TEAM AUTOMATONS Base Station Starting...")
    print("=" * 60 + "\n")

    # Initialize GPS
    init_gps()

    # Start background threads
    threading.Thread(target=realsense_thread, daemon=True).start()
    threading.Thread(target=gps_thread, daemon=True).start()

    # Initialize webcams with improved detection
    init_webcams()

    print("\n🌐 Starting Flask server on http://0.0.0.0:5000")
    print("   Main view: http://localhost:5000")
    print("   All cameras: http://localhost:5000/all_cameras")
    print("   Available cameras API: http://localhost:5000/available_cameras")
    print("   Debug info: http://localhost:5000/debug/cameras")
    print("\n")

    try:
        app.run(host="0.0.0.0", port=5000, threaded=True)
    except KeyboardInterrupt:
        cleanup()