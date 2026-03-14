import os
import tempfile
from flask import Flask, request, render_template, jsonify
import numpy as np
import cv2
from preprocessing import preprocess_frame
import tensorflow as tf
import traceback

MODEL_PATH = "deepfake_model.h5"
NUM_FRAMES = 30
IMG_SIZE = 224
MODEL_NUM_FRAMES = None

app = Flask(__name__)
model = None


def load_model():
    global model
    if model is None:
        if os.path.exists(MODEL_PATH):
            model = tf.keras.models.load_model(MODEL_PATH)
        else:
            # If no saved model exists, build a lightweight model for testing
            # (use weights=None to avoid downloading ImageNet weights)
            from tensorflow.keras.applications import Xception
            from tensorflow.keras.layers import Input, Dense, Dropout, LSTM, TimeDistributed, GlobalAveragePooling2D
            from tensorflow.keras.models import Model

            base_model = Xception(weights=None, include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
            base_model.trainable = False

            inp = Input(shape=(NUM_FRAMES, IMG_SIZE, IMG_SIZE, 3))
            x = TimeDistributed(base_model)(inp)
            x = TimeDistributed(GlobalAveragePooling2D())(x)
            x = LSTM(128)(x)
            x = Dense(256, activation="relu")(x)
            x = Dropout(0.5)(x)
            out = Dense(1, activation="sigmoid")(x)

            model = Model(inp, out)
            model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss="binary_crossentropy", metrics=["accuracy"])
        # set MODEL_NUM_FRAMES based on loaded/created model
        try:
            global MODEL_NUM_FRAMES
            MODEL_NUM_FRAMES = int(model.input_shape[1])
        except Exception:
            MODEL_NUM_FRAMES = NUM_FRAMES
    return model


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'video' not in request.files:
        return jsonify({'error': 'no file part'}), 400
    f = request.files['video']
    if f.filename == '':
        return jsonify({'error': 'no selected file'}), 400
    # ensure model is loaded so MODEL_NUM_FRAMES is set
    load_model()
    # preserve uploaded file extension if possible (helps cv2/ffmpeg detect format)
    ext = os.path.splitext(f.filename)[1] if f and hasattr(f, 'filename') else ''
    if not ext:
        ext = '.webm'
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
    try:
        f.save(tmp.name)
        cap = cv2.VideoCapture(tmp.name)
        converted_tmp = None
        # if VideoCapture can't open the uploaded container (e.g., webm not supported), try ffmpeg conversion
        if not cap.isOpened():
            try:
                converted_tmp = tmp.name + '.converted.mp4'
                import subprocess
                subprocess.run(['ffmpeg', '-y', '-i', tmp.name, converted_tmp], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                cap.release()
                cap = cv2.VideoCapture(converted_tmp)
            except Exception:
                # conversion failed or ffmpeg missing; keep original cap (may fail later)
                converted_tmp = None
        frames = []
        # use model's expected number of frames if available
        expected_frames = MODEL_NUM_FRAMES or NUM_FRAMES
        while len(frames) < expected_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = preprocess_frame(frame)
            frames.append(frame)
    cap.release()

        # If not enough frames, pad with zeros
        if len(frames) == 0:
            return jsonify({'error': 'no frames extracted from video'}), 400
        if len(frames) < expected_frames:
            pad = [np.zeros_like(frames[0]) for _ in range(expected_frames - len(frames))]
            frames.extend(pad)
        else:
            frames = frames[:expected_frames]

        X = np.stack(frames, axis=0)
        X = np.expand_dims(X, axis=0).astype(np.float32)

        m = load_model()
        pred = m.predict(X)
        score = float(pred[0][0])
        return jsonify({'fake_probability': score})
    except Exception as e:
        tb = traceback.format_exc()
        # write traceback to a file for debugging
        with open('predict_error.log', 'a', encoding='utf-8') as ef:
            ef.write(tb + '\n')
        return jsonify({'error': 'internal server error', 'detail': str(e)}), 500
    finally:
        try:
            tmp.close()
            os.unlink(tmp.name)
            # remove converted file if created
            if 'converted_tmp' in locals() and converted_tmp:
                try:
                    os.unlink(converted_tmp)
                except Exception:
                    pass
        except Exception:
            pass


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000)
