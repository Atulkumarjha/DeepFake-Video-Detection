
import numpy as np
from model_xception_lstm import build_model

NUM_FRAMES = 30

# Dummy data for demo
X = np.random.rand(10, NUM_FRAMES, 224, 224, 3)
y = np.random.randint(0,2,10)

model = build_model(NUM_FRAMES)
model.fit(X, y, epochs=2, batch_size=2)
model.save("deepfake_model.h5")
