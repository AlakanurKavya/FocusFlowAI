from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout

# Architecture matching the saved FocusFlow AI ANN
model = Sequential([
    Input(shape=(46,)),
    Dense(64, activation="relu"),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dropout(0.2),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()