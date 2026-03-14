import cv2
import numpy as np
import requests
import tempfile

# Create a short random video (NUM_FRAMES=30) and POST to /predict
NUM_FRAMES = 30
H, W = 224, 224
fps = 10
fourcc = cv2.VideoWriter_fourcc(*'mp4v')

tmp = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
writer = cv2.VideoWriter(tmp.name, fourcc, fps, (W, H))
for i in range(NUM_FRAMES):
    frame = (np.random.rand(H, W, 3) * 255).astype(np.uint8)
    writer.write(frame)
writer.release()

url = 'http://127.0.0.1:5000/predict'
files = {'video': open(tmp.name, 'rb')}
print('Posting video to', url)
r = requests.post(url, files=files)
print('Status:', r.status_code)
print('Response:', r.text)
