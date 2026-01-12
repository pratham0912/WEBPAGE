from flask import Flask, Response, render_template, jsonify, request, send_file
import cv2, threading, time, io, numpy as np, serial, platform
from datetime import datetime
from queue import Queue, Empty
from concurrent.futures import ThreadPoolExecutor

# ============================================================
# Flask setup
# ============================================================
app = Flask(__name__)
app.secret_key = "team_automatons_secret_key"

# ============================================================
# Global state
# ============================================================
latest_data = {
    "latitude": "N/A", 
    "longitude": "N/A",
    "elevation": "N/A",
    "direction": "N/A",
    "accuracy": "1.5m"
}
saved_coords = []

# Astrobio sensor data - will be updated from COM port
astrobio_sensors = {
    "NPK": "N/A",
    "AHT21": "N/A",
    "MQ2": "N/A",
    "MQ7": "N/A",
    "BMP180": "N/A"
}

# ============================================================
# Panorama state
# ============================================================
panorama_frames = []
panorama_lock = threading.Lock()

# ============================================================
# OpenCV Webcams - Improved Thread-Safe Design
# ============================================================
opencv_frames = {}          # camera_id -> latest frame (numpy array)
opencv_caps = {}            # camera_id -> VideoCapture object
opencv_status = {}          # camera_id -> status dict
frame_locks = {}            # camera_id -> individual lock (reduces contention)
camera_stop_events = {}     # camera_id -> threading.Event (for graceful shutdown)
opencv_global_lock = threading.Lock()  # Only for adding/removing cameras


def get_frame_lock(idx):
    """Get or create a per-camera lock to reduce contention"""
    with opencv_global_lock:
        if idx not in frame_locks:
            frame_locks[idx] = threading.Lock()
        return frame_locks[idx]


def is_black_frame(frame, threshold=5):
    """
    Check if a frame is essentially black (camera not producing real frames).
    Returns True if frame is black/nearly black.
    """
    if frame is None or frame.size == 0:
        return True
    # Convert to grayscale if color
    if len(frame.shape) == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame
    return np.mean(gray) < threshold


def reinit_camera(idx, configs=None):
    """
    Reinitialize a single camera with multiple configuration attempts.
    Returns (cap, config) tuple or (None, None) on failure.
    
    IMPROVED: Validates frames are not black and tries multiple backends.
    """
    if configs is None:
        configs = [
            (640, 480, 15),   # Higher resolution first
            (640, 480, 10),
            (320, 240, 15),
            (320, 240, 10),   # Lower settings as fallback
        ]
    
    # Try multiple backends on Windows (DSHOW can be problematic)
    if platform.system() == "Windows":
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF]
    else:
        backends = [cv2.CAP_V4L2, cv2.CAP_ANY]
    
    for backend in backends:
        try:
            cap = cv2.VideoCapture(idx, backend)
        except Exception as e:
            print(f"⚠️ Camera {idx} backend {backend} failed: {e}")
            continue
        
        if not cap.isOpened():
            try:
                cap.release()
            except:
                pass
            continue
        
        for width, height, fps in configs:
            try:
                # Set MJPG format (compressed, uses less USB bandwidth)
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                cap.set(cv2.CAP_PROP_FPS, fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                
                # Give camera time to apply settings
                time.sleep(0.5)
                
                # Flush buffer - read and discard a few frames
                for _ in range(3):
                    cap.read()
                    time.sleep(0.05)
                
                # Try to read valid frames (not black)
                valid_frames = 0
                for attempt in range(10):
                    ret, frame = cap.read()
                    if ret and frame is not None and frame.size > 0:
                        if not is_black_frame(frame):
                            valid_frames += 1
                            if valid_frames >= 2:  # Need 2 good frames to confirm
                                backend_name = "DSHOW" if backend == cv2.CAP_DSHOW else "MSMF" if backend == cv2.CAP_MSMF else "V4L2"
                                print(f"✅ Camera {idx} working with {backend_name} at {width}x{height}@{fps}")
                                return cap, (width, height, fps)
                    time.sleep(0.1)
                    
            except Exception as e:
                print(f"⚠️ Camera {idx} config {width}x{height}@{fps} failed: {e}")
                continue
        
        # This backend didn't work, release and try next
        try:
            cap.release()
        except:
            pass
    
    # All backends and configs failed
    print(f"❌ Camera {idx} could not be initialized with any backend/config")
    return None, None


def webcam_reader(idx, cap, stop_event):
    """
    Read frames from webcam with crash recovery and auto-reconnect.
    Uses per-camera lock for thread safety.
    
    FIXED: Proper loop structure with separate main loop and reconnect logic.
    """
    consecutive_failures = 0
    max_failures = 30
    reconnect_attempts = 0
    max_reconnects = 5
    current_cap = cap
    frame_lock = get_frame_lock(idx)
    
    # Update status
    with opencv_global_lock:
        opencv_status[idx] = {"state": "running", "reconnects": 0}
    
    while not stop_event.is_set():
        try:
            # Check if camera is valid
            if current_cap is None or not current_cap.isOpened():
                raise Exception("Camera not available")
            
            # Read frame with implicit timeout (DSHOW has internal timeout)
            ret, frame = current_cap.read()
            
            if ret and frame is not None and frame.size > 0:
                # Success - update frame and reset failure counters
                consecutive_failures = 0
                reconnect_attempts = 0
                
                with frame_lock:
                    opencv_frames[idx] = frame.copy()
                
                # Small throttle to reduce CPU usage
                time.sleep(0.01)
            else:
                consecutive_failures += 1
                if consecutive_failures >= max_failures:
                    raise Exception(f"Too many read failures ({consecutive_failures})")
                time.sleep(0.05)
                
        except Exception as e:
            if stop_event.is_set():
                break
                
            print(f"⚠️ Camera {idx} error: {e} - attempting reconnect...")
            consecutive_failures = 0
            reconnect_attempts += 1
            
            # Update status
            with opencv_global_lock:
                opencv_status[idx] = {"state": "reconnecting", "reconnects": reconnect_attempts}
            
            # Release old capture safely
            try:
                if current_cap is not None:
                    current_cap.release()
            except:
                pass
            current_cap = None
            
            # Check if we've exhausted reconnect attempts
            if reconnect_attempts >= max_reconnects:
                print(f"🛑 Camera {idx} permanently stopped after {max_reconnects} reconnect attempts")
                break
            
            # Exponential backoff before reconnecting
            wait_time = min(2 ** reconnect_attempts, 10)
            
            # Wait with periodic stop_event checks
            for _ in range(int(wait_time * 10)):
                if stop_event.is_set():
                    break
                time.sleep(0.1)
            
            if stop_event.is_set():
                break
            
            # Try to reinitialize
            current_cap, config = reinit_camera(idx)
            if current_cap is not None:
                print(f"✅ Camera {idx} reconnected successfully with config {config}")
                with opencv_global_lock:
                    opencv_caps[idx] = current_cap
                    opencv_status[idx] = {"state": "running", "reconnects": reconnect_attempts}
            else:
                print(f"❌ Camera {idx} reconnect failed (attempt {reconnect_attempts}/{max_reconnects})")
    
    # Cleanup on exit
    print(f"🔴 Camera {idx} reader thread stopping")
    with opencv_global_lock:
        if idx in opencv_caps:
            try:
                opencv_caps[idx].release()
            except:
                pass
            del opencv_caps[idx]
        opencv_status[idx] = {"state": "stopped", "reconnects": reconnect_attempts}


def init_single_camera(idx):
    """
    Initialize a single camera. Returns (idx, success, cap) tuple.
    Used for parallel initialization.
    """
    cap, config = reinit_camera(idx)
    if cap is not None:
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"✅ Webcam detected at index {idx} ({actual_w}x{actual_h})")
        return (idx, True, cap, config)
    return (idx, False, None, None)


def init_webcams(max_index=10):
    """
    Initialize webcams with proper USB hub support.
    
    IMPROVED: Better duplicate detection and validation that cameras produce real frames.
    Reduced max_index to 10 to speed up scanning.
    """
    print("🔍 Scanning for cameras...")
    
    # First, do a quick scan to find which indices have cameras
    potential_cameras = []
    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_V4L2
    
    for i in range(max_index):
        try:
            cap = cv2.VideoCapture(i, backend)
            if cap.isOpened():
                # Quick validation: try to read a frame
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    # Check it's not a black frame
                    if not is_black_frame(frame):
                        potential_cameras.append(i)
                        print(f"  📹 Index {i}: Camera responds with valid frames")
                    else:
                        print(f"  ⚫ Index {i}: Camera only produces black frames - SKIPPING")
                else:
                    print(f"  ⚠️ Index {i}: Camera opens but cannot read frames - SKIPPING")
            cap.release()
        except Exception as e:
            print(f"  ❌ Index {i}: Error - {e}")
        time.sleep(0.1)  # Small delay between scans
    
    print(f"\n📷 Found {len(potential_cameras)} working camera(s) at indices: {potential_cameras}")
    
    if not potential_cameras:
        print("⚠️ No cameras detected!")
        return
    
    # Initialize cameras one at a time with proper delays
    detected_cameras = 0
    
    # Store reference frames for duplicate detection (multiple samples per camera)
    reference_data = {}  # idx -> list of frame samples
    
    for idx in potential_cameras:
        print(f"\n🔄 Initializing camera {idx}...")
        
        cap, config = reinit_camera(idx)
        
        if cap is not None and config is not None:
            # Read multiple test frames for better duplicate detection
            test_frames = []
            for _ in range(5):
                ret, test_frame = cap.read()
                if ret and test_frame is not None and test_frame.size > 0:
                    if not is_black_frame(test_frame):
                        test_frames.append(test_frame.copy())
                time.sleep(0.1)
            
            if len(test_frames) < 2:
                print(f"  ⚫ Camera {idx} not producing enough valid frames - SKIPPING")
                cap.release()
                continue
            
            # Use the average of frames for comparison
            avg_frame = np.mean(test_frames, axis=0).astype(np.uint8)
            
            is_duplicate = False
            
            # Compare with existing cameras to detect duplicates
            for existing_idx, ref_data in reference_data.items():
                ref_avg = ref_data['avg_frame']
                
                if ref_avg is not None and avg_frame.shape == ref_avg.shape:
                    # Calculate mean absolute difference
                    diff = cv2.absdiff(avg_frame, ref_avg)
                    mean_diff = np.mean(diff)
                    
                    # If frames are very similar (<15 difference), it's likely a duplicate
                    # Using higher threshold (15) to catch more duplicates
                    if mean_diff < 15:
                        print(f"  ⚠️ Camera {idx} is DUPLICATE of camera {existing_idx} (diff={mean_diff:.1f}) - SKIPPING")
                        is_duplicate = True
                        cap.release()
                        break
                    else:
                        print(f"  ✓ Camera {idx} vs {existing_idx}: diff={mean_diff:.1f} (unique)")
            
            if is_duplicate:
                continue
            
            # Store reference data for future duplicate checks
            reference_data[idx] = {
                'avg_frame': avg_frame,
                'frames': test_frames
            }
            
            # Store camera
            with opencv_global_lock:
                opencv_caps[idx] = cap
                opencv_status[idx] = {"state": "initializing", "reconnects": 0}
            
            # Create stop event for this camera
            stop_event = threading.Event()
            camera_stop_events[idx] = stop_event
            
            # Start reader thread
            thread = threading.Thread(
                target=webcam_reader,
                args=(idx, cap, stop_event),
                daemon=True,
                name=f"CameraReader-{idx}"
            )
            thread.start()
            
            detected_cameras += 1
            print(f"  ✅ Camera {idx} initialized successfully at {config}")
            
            # CRITICAL: Longer delay between camera initializations 
            # to prevent USB bus saturation on USB hubs
            time.sleep(1.0)
        else:
            print(f"  ❌ Camera at index {idx} could not be initialized")
    
    print(f"\n✅ Successfully initialized {detected_cameras} UNIQUE webcam(s)")
    
    # Give all cameras time to produce their first frames
    time.sleep(0.5)


# ============================================================
# GPS Serial (COM7)
# ============================================================
try:
    arduino = serial.Serial("COM7", 9600, timeout=1)
    print(f"✅ GPS Serial established on COM7 (baud: 9600)")
except Exception as e:
    arduino = None
    print(f"❌ GPS Serial FAILED on COM7: {e}")


def gps_thread():
    while True:
        try:
            if arduino and arduino.in_waiting:
                line = arduino.readline().decode(errors="ignore")
                # Parse GPS data - format may include: Latitude, Longitude, Elevation, Direction
                if "Latitude" in line and "Longitude" in line:
                    p = line.split(",")
                    for part in p:
                        part = part.strip()
                        if "Latitude" in part:
                            latest_data["latitude"] = part.split(":")[-1].strip()
                        elif "Longitude" in part:
                            latest_data["longitude"] = part.split(":")[-1].strip()
                        elif "Elevation" in part or "Altitude" in part or "Alt" in part:
                            latest_data["elevation"] = part.split(":")[-1].strip()
                        elif "Direction" in part or "Heading" in part or "Dir" in part:
                            latest_data["direction"] = part.split(":")[-1].strip()
        except:
            pass
        time.sleep(0.5)


# ============================================================
# Astrobio Sensors Serial (COM8)
# ============================================================
try:
    sensor_arduino = serial.Serial("COM8", 9600, timeout=1)
    print(f"✅ Sensor Serial established on COM8 (baud: 9600)")
except Exception as e:
    sensor_arduino = None
    print(f"❌ Sensor Serial FAILED on COM8: {e}")


def sensor_thread():
    """
    Read astrobio sensor data from COM8.
    Expected format examples:
    - "NPK:80 mg/kg, AHT21:25°C/58%, MQ2:Clean, MQ7:Low, BMP180:1012hPa"
    - "NPK:80, AHT21:25/58, MQ2:100, MQ7:50, BMP180:1012"
    """
    while True:
        try:
            if sensor_arduino and sensor_arduino.in_waiting:
                line = sensor_arduino.readline().decode(errors="ignore").strip()
                
                # Parse sensor data - supports multiple formats
                if line:
                    parts = line.split(",")
                    for part in parts:
                        part = part.strip()
                        if ":" in part:
                            key, value = part.split(":", 1)
                            key = key.strip().upper()
                            value = value.strip()
                            
                            # Map to sensor keys
                            if "NPK" in key:
                                astrobio_sensors["NPK"] = value
                            elif "AHT" in key or "TEMP" in key or "HUM" in key:
                                astrobio_sensors["AHT21"] = value
                            elif "MQ2" in key or "GAS" in key:
                                astrobio_sensors["MQ2"] = value
                            elif "MQ7" in key or "CO" in key:
                                astrobio_sensors["MQ7"] = value
                            elif "BMP" in key or "PRES" in key or "ALT" in key:
                                astrobio_sensors["BMP180"] = value
        except:
            pass
        time.sleep(0.5)


# ============================================================
# MJPEG generator - Improved
# ============================================================
def generate_frames(camera_id):
    """
    Generate MJPEG frames with timeout handling.
    
    FIXED: Uses per-camera lock to reduce contention.
    """
    last_frame_time = time.time()
    no_frame_warned = False
    frame_lock = get_frame_lock(camera_id)
    last_frame = None  # Cache last good frame
    
    while True:
        frame = None

        # Use per-camera lock instead of global lock
        with frame_lock:
            frame = opencv_frames.get(camera_id)
            if frame is not None:
                frame = frame.copy()

        if frame is None:
            # Check if we've been waiting too long
            if time.time() - last_frame_time > 3.0:
                if not no_frame_warned:
                    print(f"⚠️ Camera {camera_id} feed timeout - no frames")
                    no_frame_warned = True
                
                # Create a black placeholder frame with text
                placeholder = np.zeros((240, 320, 3), dtype=np.uint8)
                cv2.putText(placeholder, f"Camera {camera_id}", (80, 100),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100), 2)
                cv2.putText(placeholder, "No Signal", (90, 140),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 100), 2)
                ok, buf = cv2.imencode(".jpg", placeholder)
                if ok:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" +
                        buf.tobytes() +
                        b"\r\n"
                    )
            time.sleep(0.1)
            continue
        
        # Reset tracking on successful frame
        last_frame_time = time.time()
        no_frame_warned = False
        last_frame = frame

        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" +
            buf.tobytes() +
            b"\r\n"
        )
        time.sleep(0.033)  # ~30 FPS limit

# ============================================================
# Routes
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
    cams = []
    with opencv_global_lock:
        for idx in sorted(opencv_caps.keys()):
            status = opencv_status.get(idx, {}).get("state", "unknown")
            cams.append({"id": idx, "label": f"Webcam {idx}", "status": status})
    return jsonify({"cameras": cams})

@app.route("/capture/<int:camera_id>")
def capture(camera_id):
    frame = None
    frame_lock = get_frame_lock(camera_id)

    with frame_lock:
        frame = opencv_frames.get(camera_id)

    if frame is None:
        return "No frame", 400

    frame = frame.copy()
    cv2.putText(
        frame,
        f"Lat:{latest_data['latitude']} Lon:{latest_data['longitude']}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        2
    )

    _, buf = cv2.imencode(".jpg", frame)
    return send_file(
        io.BytesIO(buf.tobytes()),
        mimetype="image/jpeg",
        as_attachment=True,
        download_name=f"capture_{camera_id}.jpg"
    )

# ============================================================
# Panorama APIs
# ============================================================
@app.route("/panorama/add/<int:camera_id>", methods=["POST"])
def panorama_add(camera_id):
    frame = None
    frame_lock = get_frame_lock(camera_id)

    with frame_lock:
        frame = opencv_frames.get(camera_id)

    if frame is None:
        return jsonify({"error": "No frame"}), 400

    with panorama_lock:
        panorama_frames.append(frame.copy())

    return jsonify({"frames": len(panorama_frames)})

@app.route("/panorama/stitch")
def panorama_stitch():
    with panorama_lock:
        if len(panorama_frames) < 3:
            return "Minimum 3 frames required", 400
        imgs = panorama_frames.copy()
        panorama_frames.clear()

    stitcher = cv2.Stitcher_create()
    status, pano = stitcher.stitch(imgs)

    if status != cv2.Stitcher_OK:
        return "Stitching failed", 500

    # Get image dimensions
    h, w = pano.shape[:2]
    
    # Ensure minimum 1:3 height-to-width ratio
    min_width = h * 3
    if w < min_width:
        # Pad with black to achieve 1:3 ratio
        pad_total = min_width - w
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        pano = cv2.copyMakeBorder(pano, 0, 0, pad_left, pad_right, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        w = pano.shape[1]
    
    # Get current data from GPS module
    lat = latest_data.get('latitude', 'N/A')
    lon = latest_data.get('longitude', 'N/A')
    elevation = latest_data.get('elevation', 'N/A')  # From GPS module
    direction = latest_data.get('direction', 'N/A')  # From GPS module
    accuracy = latest_data.get('accuracy', '1.5m')
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Create semi-transparent overlay bar at bottom
    overlay_height = 80
    overlay = pano.copy()
    cv2.rectangle(overlay, (0, h - overlay_height), (w, h), (0, 0, 0), -1)
    pano = cv2.addWeighted(overlay, 0.7, pano, 0.3, 0)
    
    # Font settings
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    font_color = (255, 255, 255)  # White
    thickness = 2
    
    # === GPS COORDINATES ===
    gps_text = f"GPS: Lat {lat}, Lon {lon}"
    cv2.putText(pano, gps_text, (20, h - 55), font, font_scale, font_color, thickness)
    
    # === ELEVATION (from GPS) ===
    elev_text = f"Elev: {elevation}"
    cv2.putText(pano, elev_text, (20, h - 30), font, font_scale, font_color, thickness)
    
    # === DIRECTION (from GPS) ===
    dir_text = f"Dir: {direction}"
    cv2.putText(pano, dir_text, (200, h - 30), font, font_scale, font_color, thickness)
    
    # === ACCURACY RANGE ===
    accuracy_text = f"Accuracy: +/- {accuracy}"
    cv2.putText(pano, accuracy_text, (380, h - 55), font, font_scale, font_color, thickness)
    
    # === TIMESTAMP ===
    cv2.putText(pano, f"Captured: {timestamp}", (380, h - 30), font, font_scale, font_color, thickness)
    
    # === SCALE INDICATOR (larger, center-right of bottom bar) ===
    scale_x = w - 200
    scale_y = h - 35
    scale_length = 150  # pixels - INCREASED
    cv2.line(pano, (scale_x, scale_y), (scale_x + scale_length, scale_y), (0, 255, 255), 4)
    cv2.line(pano, (scale_x, scale_y - 6), (scale_x, scale_y + 6), (0, 255, 255), 3)
    cv2.line(pano, (scale_x + scale_length, scale_y - 6), (scale_x + scale_length, scale_y + 6), (0, 255, 255), 3)
    cv2.putText(pano, "~1m", (scale_x + 55, scale_y - 10), font, 0.5, (0, 255, 255), 2)
    
    # === CARDINAL DIRECTIONS (compass at top-right) ===
    compass_x = w - 60
    compass_y = 60
    compass_r = 40
    
    # Compass circle
    cv2.circle(pano, (compass_x, compass_y), compass_r, (255, 255, 255), 2)
    cv2.circle(pano, (compass_x, compass_y), compass_r - 2, (0, 0, 0), 1)
    
    # Cardinal directions
    cv2.putText(pano, "N", (compass_x - 8, compass_y - compass_r - 5), font, 0.7, (0, 0, 255), 2)  # Red for North
    cv2.putText(pano, "S", (compass_x - 6, compass_y + compass_r + 20), font, 0.6, (255, 255, 255), 1)
    cv2.putText(pano, "E", (compass_x + compass_r + 8, compass_y + 5), font, 0.6, (255, 255, 255), 1)
    cv2.putText(pano, "W", (compass_x - compass_r - 25, compass_y + 5), font, 0.6, (255, 255, 255), 1)
    
    # Compass needle (pointing up = North)
    cv2.arrowedLine(pano, (compass_x, compass_y + 15), (compass_x, compass_y - 25), (0, 0, 255), 2, tipLength=0.4)
    
    # === ASPECT RATIO INDICATOR (far right bottom) ===
    ratio_text = f"Ratio 1:{round(w/h, 1)}"
    cv2.putText(pano, ratio_text, (w - 120, h - 55), font, 0.5, (0, 255, 255), 1)

    _, buf = cv2.imencode(".jpg", pano, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return send_file(
        io.BytesIO(buf.tobytes()),
        mimetype="image/jpeg",
        as_attachment=True,
        download_name="panorama.jpg"
    )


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
    if not d:
        return jsonify({"error": "No JSON data"}), 400
    saved_coords.append({
        "latitude": d.get("latitude", "N/A"),
        "longitude": d.get("longitude", "N/A"),
        "ts": datetime.now().strftime("%H:%M:%S")
    })
    return jsonify({"ok": True})

@app.route("/status")
def status():
    """Debug endpoint to check system status"""
    with opencv_global_lock:
        camera_status = {}
        for idx in list(opencv_caps.keys()) + list(opencv_status.keys()):
            if idx not in camera_status:
                has_frame = idx in opencv_frames
                cap_open = False
                if idx in opencv_caps:
                    try:
                        cap_open = opencv_caps[idx].isOpened()
                    except:
                        pass
                camera_status[idx] = {
                    "has_frame": has_frame,
                    "cap_open": cap_open,
                    "status": opencv_status.get(idx, {})
                }
    
    return jsonify({
        "cameras": camera_status,
        "gps": latest_data,
        "arduino_connected": arduino is not None
    })

@app.route("/reinit_camera/<int:camera_id>", methods=["POST"])
def reinit_camera_route(camera_id):
    """Force reinitialize a specific camera"""
    # Stop existing reader if any
    if camera_id in camera_stop_events:
        camera_stop_events[camera_id].set()
        time.sleep(1)  # Wait for thread to stop
    
    # Release existing capture
    with opencv_global_lock:
        if camera_id in opencv_caps:
            try:
                opencv_caps[camera_id].release()
            except:
                pass
            del opencv_caps[camera_id]
    
    # Reinitialize
    cap, config = reinit_camera(camera_id)
    if cap is not None:
        with opencv_global_lock:
            opencv_caps[camera_id] = cap
            opencv_status[camera_id] = {"state": "running", "reconnects": 0}
        
        stop_event = threading.Event()
        camera_stop_events[camera_id] = stop_event
        
        thread = threading.Thread(
            target=webcam_reader,
            args=(camera_id, cap, stop_event),
            daemon=True,
            name=f"CameraReader-{camera_id}"
        )
        thread.start()
        
        return jsonify({"success": True, "config": config})
    
    return jsonify({"success": False, "error": "Could not reinitialize camera"}), 500

# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    print("🚀 TEAM AUTOMATONS Base Station running")
    print(f"📟 Platform: {platform.system()}")
    print(f"🎥 OpenCV version: {cv2.__version__}")

    threading.Thread(target=gps_thread, daemon=True).start()
    threading.Thread(target=sensor_thread, daemon=True).start()

    init_webcams()  # Initialize all webcams

    app.run(host="0.0.0.0", port=5000, threaded=True)

    
# .\rs_env\Scripts\Activate.ps1    