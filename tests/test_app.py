import io
import tempfile
import os
import numpy as np
import cv2
import json
from app import app, load_model, MODEL_NUM_FRAMES, NUM_FRAMES


def make_dummy_video(path, num_frames, w=224, h=224, fps=10):
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
    for i in range(num_frames):
        frame = (np.random.rand(h, w, 3) * 255).astype(np.uint8)
        writer.write(frame)
    writer.release()


def test_predict_endpoint_client():
    # Ensure model is loaded so app knows expected frames
    load_model()
    expected = MODEL_NUM_FRAMES or NUM_FRAMES

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
    tmp.close()
    try:
        make_dummy_video(tmp.name, expected)
        client = app.test_client()
        with open(tmp.name, 'rb') as f:
            data = {'video': (f, 'test.mp4')}
            resp = client.post('/predict', content_type='multipart/form-data', data=data)
        assert resp.status_code == 200, f"Expected 200, got {resp.status_code} - {resp.data}"
        js = resp.get_json()
        assert 'fake_probability' in js
        assert isinstance(js['fake_probability'], float)
    finally:
        try:
            os.unlink(tmp.name)
        except Exception:
            pass
