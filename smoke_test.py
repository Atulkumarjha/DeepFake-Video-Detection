import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import Xception
from tensorflow.keras.layers import Input, Dense, Dropout, LSTM, TimeDistributed, GlobalAveragePooling2D
from tensorflow.keras.models import Model


def build_model(num_frames=4):
    # Use weights=None for a fast smoke test (no ImageNet weight download)
    base_model = Xception(weights=None, include_top=False, input_shape=(224,224,3))
    base_model.trainable = False

    inp = Input(shape=(num_frames,224,224,3))
    x = TimeDistributed(base_model)(inp)
    x = TimeDistributed(GlobalAveragePooling2D())(x)
    x = LSTM(32)(x)
    x = Dense(16, activation='relu')(x)
    x = Dropout(0.5)(x)
    out = Dense(1, activation='sigmoid')(x)

    model = Model(inp, out)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model


if __name__ == '__main__':
    print('TensorFlow', tf.__version__)
    m = build_model(4)
    print('Model built OK')
    X = np.random.rand(4,4,224,224,3).astype(np.float32)
    y = np.random.randint(0,2,size=(4,))
    print('Starting tiny fit...')
    m.fit(X, y, epochs=1, batch_size=2)
    m.save('deepfake_model.h5')
    print('Saved deepfake_model.h5')
    loaded = tf.keras.models.load_model('deepfake_model.h5')
    pred = loaded.predict(np.random.rand(1,4,224,224,3).astype(np.float32))
    print('Prediction:', float(pred[0][0]))
