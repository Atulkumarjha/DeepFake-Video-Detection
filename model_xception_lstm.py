
import tensorflow as tf
from tensorflow.keras.applications import Xception
from tensorflow.keras.layers import Input, Dense, Dropout, LSTM, TimeDistributed, GlobalAveragePooling2D
from tensorflow.keras.models import Model

def build_model(num_frames=30):
    base_model = Xception(weights="imagenet", include_top=False, input_shape=(224,224,3))
    base_model.trainable = False

    inp = Input(shape=(num_frames,224,224,3))
    x = TimeDistributed(base_model)(inp)
    x = TimeDistributed(GlobalAveragePooling2D())(x)
    x = LSTM(128)(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.5)(x)
    out = Dense(1, activation="sigmoid")(x)

    model = Model(inp, out)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model
