
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

FEATURES = [
    "face_present", "no_of_face", "face_x", "face_y",
    "face_w", "face_h", "left_eye_x", "left_eye_y",
    "right_eye_x", "right_eye_y", "nose_tip_x", "nose_tip_y",
    "mouth_x", "mouth_y", "face_conf", "hand_count",
    "left_hand_x", "left_hand_y", "right_hand_x", "right_hand_y",
    "hand_obj_interaction", "head_pose", "head_pitch",
    "head_yaw", "head_roll", "phone_present", "phone_loc_x",
    "phone_loc_y", "phone_conf", "gaze_on_screen",
    "gaze_direction", "gazePoint_x", "gazePoint_y",
    "pupil_left_x", "pupil_left_y", "pupil_right_x",
    "pupil_right_y"
]

data = pd.read_csv("attention_detection_dataset_v3.csv")
model = tf.keras.models.load_model("focusflow_model.keras")
preprocessor = joblib.load("focusflow_preprocessor.joblib")

# Select one actual record and preserve its original feature values.
row = data.iloc[[0]]
X = row[FEATURES]

processed = preprocessor.transform(X)
score = float(np.asarray(
    model.predict(processed, verbose=0)
).reshape(-1)[0])

predicted_class = int(score >= 0.5)

print("Dataset row index:", row.index[0])
print("Actual label:", int(row["label"].iloc[0]))
print("Predicted class:", predicted_class)
print("Class-1 score:", round(score, 4))
print("Processed input shape:", processed.shape)
