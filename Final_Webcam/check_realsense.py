"""
RealSense D435i Diagnostic Script
Checks if the camera is properly connected and receiving frames
"""
import pyrealsense2 as rs
import time

print("=" * 60)
print("Intel RealSense D435i Diagnostic Tool")
print("=" * 60)

# Get context
ctx = rs.context()
devices = ctx.query_devices()

print(f"\n📷 Found {len(devices)} RealSense device(s):")

for i, dev in enumerate(devices):
    print(f"\nDevice {i}:")
    print(f"  Name: {dev.get_info(rs.camera_info.name)}")
    print(f"  Serial: {dev.get_info(rs.camera_info.serial_number)}")
    print(f"  Firmware: {dev.get_info(rs.camera_info.firmware_version)}")
    
    # Check USB type
    try:
        usb_type = dev.get_info(rs.camera_info.usb_type_descriptor)
        print(f"  USB Type: {usb_type}")
        if "2." in usb_type:
            print("  ⚠️ WARNING: Connected via USB 2.0! D435i requires USB 3.0!")
        elif "3." in usb_type:
            print("  ✅ Connected via USB 3.0 - Good!")
    except Exception as e:
        print(f"  USB Type: Unknown ({e})")

# Try to start pipeline
print("\n" + "=" * 60)
print("Testing frame capture...")
print("=" * 60)

try:
    pipeline = rs.pipeline()
    config = rs.config()
    
    # Try 640x480 first
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 15)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 15)
    
    print("\nStarting pipeline at 640x480 @ 15fps...")
    profile = pipeline.start(config)
    
    print("Pipeline started. Waiting for frames...")
    
    # Try to get frames
    success_count = 0
    fail_count = 0
    
    for i in range(10):
        try:
            frames = pipeline.wait_for_frames(timeout_ms=3000)
            if frames:
                color = frames.get_color_frame()
                depth = frames.get_depth_frame()
                if color and depth:
                    success_count += 1
                    print(f"  Frame {i+1}: ✅ Color: {color.get_width()}x{color.get_height()}, Depth: {depth.get_width()}x{depth.get_height()}")
                else:
                    fail_count += 1
                    print(f"  Frame {i+1}: ⚠️ Partial frame")
        except Exception as e:
            fail_count += 1
            print(f"  Frame {i+1}: ❌ Timeout - {e}")
        time.sleep(0.1)
    
    pipeline.stop()
    
    print(f"\n📊 Results: {success_count}/10 frames received successfully")
    
    if success_count == 0:
        print("\n❌ DIAGNOSIS: RealSense is NOT receiving frames!")
        print("   Possible causes:")
        print("   1. Camera connected to USB 2.0 port (needs USB 3.0 - blue ports)")
        print("   2. USB cable is USB 2.0 (needs USB 3.0 cable)")
        print("   3. Driver issue - try reinstalling Intel RealSense SDK")
        print("   4. Camera hardware issue")
    elif success_count < 5:
        print("\n⚠️ DIAGNOSIS: Intermittent frame capture")
        print("   Try using a different USB 3.0 port or cable")
    else:
        print("\n✅ DIAGNOSIS: RealSense is working correctly!")
        print("   The camera can capture frames when running standalone.")
        
except Exception as e:
    print(f"\n❌ Error: {e}")

print("\n" + "=" * 60)
print("Diagnostic complete")
print("=" * 60)
