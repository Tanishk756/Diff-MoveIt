import subprocess
import codecs
import re
import time
import numpy as np
from PIL import Image as PILImage

print("Capturing live video frames from wrist camera during motion...")
frames = []

for i in range(5):
    cmd = ["ign", "topic", "-e", "-t", "/wrist_camera/image", "-n", "1"]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=False)
    output = res.stdout
    
    text_header = output[:500].decode('latin1')
    width_match = re.search(r'width:\s*(\d+)', text_header)
    height_match = re.search(r'height:\s*(\d+)', text_header)
    width = int(width_match.group(1)) if width_match else 640
    height = int(height_match.group(1)) if height_match else 480
    
    idx = output.find(b'data: "')
    if idx != -1:
        start_data = idx + len(b'data: "')
        end_data = output.rfind(b'"')
        escaped_bytes = output[start_data:end_data]
        decoded_bytes = codecs.escape_decode(escaped_bytes)[0]
        expected_len = width * height * 3
        if len(decoded_bytes) >= expected_len:
            img_arr = np.frombuffer(decoded_bytes[:expected_len], dtype=np.uint8).reshape((height, width, 3))
            img = PILImage.fromarray(img_arr)
            frames.append(img)
            print(f"Captured frame {i+1}/5 ({width}x{height})")
    time.sleep(0.3)

if len(frames) > 1:
    gif_path = "/mnt/c/Users/droni/Desktop/robot/evidence/live_wrist_camera_stream.gif"
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=250,
        loop=0
    )
    print(f"SUCCESS! Saved animated stream to {gif_path}")
