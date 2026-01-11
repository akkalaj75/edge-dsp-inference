import time
import torch
import cv2
import psutil

# Load lightweight YOLOv5 Nano model
model = torch.hub.load('ultralytics/yolov5', 'yolov5n', pretrained=True)
model.eval()

# Reduce precision to simulate DSP-style optimization
model = model.half()

# Load image
img = cv2.imread('data/test.jpg')
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Process memory
process = psutil.Process()
mem_before = process.memory_info().rss / (1024 * 1024)

# Measure inference latency
start_time = time.time()
results = model(img_rgb)
end_time = time.time()

mem_after = process.memory_info().rss / (1024 * 1024)

print(f"Inference Latency: {(end_time - start_time)*1000:.2f} ms")
print(f"Memory Used: {mem_after - mem_before:.2f} MB")
