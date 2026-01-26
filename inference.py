
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("deepfake_model.h5")

# Dummy video inference
dummy_video = np.random.rand(1,30,224,224,3)
pred = model.predict(dummy_video)
print("Fake Probability:", float(pred[0][0]))
