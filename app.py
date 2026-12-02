import os
import base64
import atexit
import json
import logging
import math
import threading
import time
from datetime import datetime

import cv2
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
import mediapipe as mp
from flask import Flask, jsonify, render_template, request
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
TRACKING_DIAGNOSTICS_ENABLED = os.getenv(
    "FOCUS_TRACKING_DIAGNOSTICS", "1"
).strip().lower() not in {"0", "false", "no", "off"}
if TRACKING_DIAGNOSTICS_ENABLED:
    app.logger.setLevel(logging.INFO)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "focusflow_model.keras")
PREPROCESSOR_PATH = os.path.join(BASE_DIR, "focusflow_preprocessor.joblib")
CASCADE_PATH = os.path.join(BASE_DIR, "haarcascade_frontalface_default.xml")
LANDMARKER_PATH = os.path.join(BASE_DIR, "face_landmarker.task")

EXPECTED_FEATURES = 37
AWAY_YAW_DEGREES = float(os.getenv("FOCUS_AWAY_YAW_DEGREES", "25"))
AWAY_PITCH_DEGREES = float(os.getenv("FOCUS_AWAY_PITCH_DEGREES", "22"))
LOOK_AWAY_SECONDS = float(os.getenv("FOCUS_LOOK_AWAY_SECONDS", "1.2"))
MISSING_FACE_SECONDS = float(os.getenv("FOCUS_MISSING_FACE_SECONDS", "10"))
EYE_CLOSED_SECONDS = float(os.getenv("FOCUS_EYE_CLOSED_SECONDS", "1.2"))
EYE_ASPECT_RATIO_THRESHOLD = float(os.getenv("FOCUS_EAR_THRESHOLD", "0.20"))
MAX_CREDITED_FRAME_GAP_SECONDS = 2.5
STATE_KEYS = {
    "Active / At Screen": "active",
    "Looking Away": "looking_away",
    "Away from Desk": "away_from_desk",
    "Drowsy": "drowsy",
    "Possible Drowsiness": "drowsy",
}
DURATION_KEYS = ("active", "looking_away", "away_from_desk", "drowsy", "unknown")
DURATION_LABELS = {
    "active": "Active / At Screen",
    "looking_away": "Looking Away",
    "away_from_desk": "Away from Desk",
    "drowsy": "Possible Drowsiness",
    "unknown": "Unknown / Checking",
}
model = None
preprocessor = None
face_cascade = None
face_landmarker = None
load_errors = []
tracker_lock = threading.RLock()


def local_timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def new_session_state():
    return {
        "running": False,
        "has_started": False,
        "owner_token": None,
        "started_at": None,
        "started_at_wall": None,
        "stopped_at_wall": None,
        "stopped_duration": 0.0,
        "last_accounted_at": None,
        "current_state": "Not started",
        "raw_state": "Not started",
        "classification_reason": "Session has not started",
        "landmark_success": False,
        "head_pose_failure_reason": None,
        "head_pose_diagnostics": None,
        "face_status": "Not checked",
        "face_count": 0,
        "drowsiness_status": "Not started",
        "head_pose": None,
        "head_pose_history": [],
        "eye_aspect_ratio": None,
        "missing_since": None,
        "looking_away_since": None,
        "eyes_closed_since": None,
        "durations": {key: 0.0 for key in DURATION_KEYS},
        "timeline": [],
    }


session_state = new_session_state()

FEATURE_NAMES = [
    "face_present", "no_of_face", "face_x", "face_y", "face_w", "face_h",
    "left_eye_x", "left_eye_y", "right_eye_x", "right_eye_y", "nose_tip_x",
    "nose_tip_y", "mouth_x", "mouth_y", "face_conf", "hand_count",
    "left_hand_x", "left_hand_y", "right_hand_x", "right_hand_y",
    "hand_obj_interaction", "head_pose", "head_pitch", "head_yaw", "head_roll",
    "phone_present", "phone_loc_x", "phone_loc_y", "phone_conf",
    "gaze_on_screen", "gaze_direction", "gazePoint_x", "gazePoint_y",
    "pupil_left_x", "pupil_left_y", "pupil_right_x", "pupil_right_y"
]
CATEGORICAL_FEATURES = {"head_pose", "gaze_direction"}


def load_assets():
    global model, preprocessor, face_cascade, face_landmarker, load_errors
    load_errors = []

    try:
        if not os.path.isfile(MODEL_PATH):
            raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
        model = tf.keras.models.load_model(MODEL_PATH)
    except Exception as exc:
        model = None
        load_errors.append(f"Model: {exc}")

    try:
        if not os.path.isfile(PREPROCESSOR_PATH):
            raise FileNotFoundError(f"Preprocessor file not found: {PREPROCESSOR_PATH}")
        preprocessor = joblib.load(PREPROCESSOR_PATH)
        feature_count = getattr(preprocessor, "n_features_in_", EXPECTED_FEATURES)
        if int(feature_count) != EXPECTED_FEATURES:
            load_errors.append(
                f"Preprocessor expects {feature_count} features; this app expects {EXPECTED_FEATURES}."
            )
    except Exception as exc:
        preprocessor = None
        load_errors.append(f"Preprocessor: {exc}")

    try:
        if not os.path.isfile(CASCADE_PATH):
            raise FileNotFoundError(f"Haar cascade file not found: {CASCADE_PATH}")
        face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
        if face_cascade.empty():
            raise RuntimeError("OpenCV could not load the Haar cascade file.")
    except Exception as exc:
        face_cascade = None
        load_errors.append(f"Face detector: {exc}")

    try:
        if not os.path.isfile(LANDMARKER_PATH):
            raise FileNotFoundError(f"MediaPipe task file not found: {LANDMARKER_PATH}")
        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=LANDMARKER_PATH),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=2,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        face_landmarker = vision.FaceLandmarker.create_from_options(options)
    except Exception as exc:
        face_landmarker = None
        load_errors.append(f"Face landmarker: {exc}")


def close_landmarker():
    global face_landmarker
    try:
        if face_landmarker is not None:
            face_landmarker.close()
    except Exception:
        pass


atexit.register(close_landmarker)
load_assets()


def decode_webcam_image(data_url):
    """Decode a browser data URL into an OpenCV BGR image."""
    if not isinstance(data_url, str) or "," not in data_url:
        raise ValueError("A valid webcam image data URL is required.")
    header, encoded = data_url.split(",", 1)
    if "base64" not in header.lower():
        raise ValueError("The image must be base64 encoded.")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except Exception as exc:
        raise ValueError("The image data could not be decoded.") from exc
    array = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("The uploaded data is not a readable image.")
    if frame.shape[0] * frame.shape[1] > 12_000_000:
        raise ValueError("The uploaded image is too large to analyze.")
    return frame


def get_request_image():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object.")
    data_url = payload.get("image") or payload.get("frame")
    if not data_url:
        raise ValueError("Missing 'image' field in JSON request.")
    return decode_webcam_image(data_url)


def model_status():
    return {
        "model_loaded": model is not None,
        "preprocessor_loaded": preprocessor is not None,
        "face_detector_loaded": face_cascade is not None,
        "face_landmarker_loaded": face_landmarker is not None,
        "features_required": EXPECTED_FEATURES,
        "status": "ok" if not load_errors else "degraded",
        "errors": load_errors,
        "tracking_config": {
            "away_yaw_degrees": AWAY_YAW_DEGREES,
            "away_pitch_degrees": AWAY_PITCH_DEGREES,
            "looking_away_persistence_seconds": LOOK_AWAY_SECONDS,
            "missing_face_seconds": MISSING_FACE_SECONDS,
            "eye_closed_seconds": EYE_CLOSED_SECONDS,
            "eye_aspect_ratio_threshold": EYE_ASPECT_RATIO_THRESHOLD,
            "state_priority": ["Drowsy", "Away from Desk", "Looking Away", "Active / At Screen"],
            "tracking_diagnostics_enabled": TRACKING_DIAGNOSTICS_ENABLED,
        },
    }


def eye_aspect_ratio(landmarks, indices):
    points = np.asarray([[landmarks[index].x, landmarks[index].y] for index in indices], dtype=np.float64)
    horizontal = np.linalg.norm(points[0] - points[3])
    if horizontal <= 1e-6:
        return None
    ratio = (np.linalg.norm(points[1] - points[5]) + np.linalg.norm(points[2] - points[4])) / (2.0 * horizontal)
    return float(ratio) if math.isfinite(ratio) and 0.05 <= ratio <= 0.6 else None


def measure_eye_aspect_ratio(landmarks):
    if len(landmarks) < 264:
        return None
    left = eye_aspect_ratio(landmarks, (33, 160, 158, 133, 153, 144))
    right = eye_aspect_ratio(landmarks, (362, 385, 387, 263, 373, 380))
    if left is None or right is None:
        return None
    return (left + right) / 2.0


def estimate_head_pose(landmarks, width, height, diagnostics=None):
    def unavailable(reason):
        if diagnostics is not None:
            diagnostics["failure_reason"] = reason
        return None

    if len(landmarks) <= 291:
        return unavailable("insufficient face landmarks for head pose")
    if width <= 0 or height <= 0:
        return unavailable("invalid frame dimensions for head pose")
    try:
        image_points = np.asarray([
            (landmarks[index].x * width, landmarks[index].y * height)
            for index in (1, 152, 33, 263, 61, 291)
        ], dtype=np.float64)
    except (AttributeError, IndexError, TypeError, ValueError) as exc:
        return unavailable(f"invalid head-pose landmark coordinates: {exc}")
    if not np.isfinite(image_points).all():
        return unavailable("non-finite head-pose landmark coordinates")
    model_points = np.asarray([
        (0.0, 0.0, 0.0),
        (0.0, 63.6, -12.5),
        (-43.3, -32.7, -26.0),
        (43.3, -32.7, -26.0),
        (-28.9, 28.9, -24.1),
        (28.9, 28.9, -24.1),
    ], dtype=np.float64)
    focal_length = float(max(width, height))
    camera_matrix = np.asarray([
        [focal_length, 0.0, width / 2.0],
        [0.0, focal_length, height / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    distortion = np.zeros((4, 1), dtype=np.float64)
    seed_candidates = []
    try:
        generic_result = cv2.solvePnPGeneric(
            model_points, image_points, camera_matrix, distortion,
            flags=cv2.SOLVEPNP_SQPNP,
        )
        if generic_result[0]:
            seed_candidates.extend(
                ("SQPNP", rotation, translation)
                for rotation, translation in zip(
                    generic_result[1], generic_result[2]
                )
            )
    except (cv2.error, AttributeError) as exc:
        if diagnostics is not None:
            diagnostics["sqpnp_failure_reason"] = f"{type(exc).__name__}: {exc}"

    try:
        success, rotation, translation = cv2.solvePnP(
            model_points, image_points, camera_matrix, distortion,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if success:
            seed_candidates.append(("EPNP", rotation, translation))
    except cv2.error as exc:
        if diagnostics is not None:
            diagnostics["epnp_failure_reason"] = f"{type(exc).__name__}: {exc}"

    if not seed_candidates:
        return unavailable("SQPNP and EPNP did not produce a pose candidate")

    candidates = []
    refinement_failures = []
    for seed_name, rotation, translation in seed_candidates:
        rotation = np.ascontiguousarray(rotation, dtype=np.float64).reshape(3, 1)
        translation = np.ascontiguousarray(translation, dtype=np.float64).reshape(3, 1)
        candidates.append((seed_name, rotation, translation))
        try:
            success, refined_rotation, refined_translation = cv2.solvePnP(
                model_points, image_points, camera_matrix, distortion,
                rotation.copy(), translation.copy(), True,
                cv2.SOLVEPNP_ITERATIVE,
            )
            if success:
                candidates.append((
                    f"{seed_name}+ITERATIVE",
                    refined_rotation,
                    refined_translation,
                ))
        except cv2.error as exc:
            refinement_failures.append(f"{seed_name}: {exc}")

    face_extent = float(np.linalg.norm(np.ptp(image_points, axis=0)))
    reprojection_limit = max(8.0, 0.12 * face_extent)
    rejected = {"invalid": 0, "non_positive_depth": 0, "back_facing": 0,
                "reprojection": 0}
    valid_candidates = []
    best_reprojection_rms = None
    for solver_name, rotation, translation in candidates:
        try:
            rotation_matrix, _ = cv2.Rodrigues(rotation)
            translation_vector = np.asarray(
                translation, dtype=np.float64
            ).reshape(3)
            if (
                not np.isfinite(rotation_matrix).all()
                or not np.isfinite(translation_vector).all()
            ):
                rejected["invalid"] += 1
                continue
            camera_points = (
                rotation_matrix @ model_points.T + translation_vector.reshape(3, 1)
            ).T
            if not np.isfinite(camera_points).all():
                rejected["invalid"] += 1
                continue
            if np.any(camera_points[:, 2] <= 0.0):
                rejected["non_positive_depth"] += 1
                continue
            face_normal = rotation_matrix[:, 2]
            normal_length = float(np.linalg.norm(face_normal))
            if not math.isfinite(normal_length) or normal_length <= 1e-8:
                rejected["invalid"] += 1
                continue
            face_normal = face_normal / normal_length
            if face_normal[2] <= 0.0:
                rejected["back_facing"] += 1
                continue
            projected_points, _ = cv2.projectPoints(
                model_points, rotation, translation_vector, camera_matrix, distortion
            )
            residuals = projected_points.reshape(-1, 2) - image_points
            reprojection_rms = float(
                np.sqrt(np.mean(np.sum(residuals * residuals, axis=1)))
            )
            if not math.isfinite(reprojection_rms):
                rejected["invalid"] += 1
                continue
            best_reprojection_rms = (
                reprojection_rms
                if best_reprojection_rms is None
                else min(best_reprojection_rms, reprojection_rms)
            )
            if reprojection_rms > reprojection_limit:
                rejected["reprojection"] += 1
                continue
            valid_candidates.append({
                "solver": solver_name,
                "rotation_vector": rotation,
                "translation_vector": translation_vector,
                "rotation_matrix": rotation_matrix,
                "face_normal": face_normal,
                "minimum_camera_depth": float(np.min(camera_points[:, 2])),
                "reprojection_rms": reprojection_rms,
            })
        except cv2.error:
            rejected["invalid"] += 1

    if diagnostics is not None:
        diagnostics.update({
            "solver_candidates": len(candidates),
            "rejected_candidates": rejected,
            "reprojection_rms_limit_px": reprojection_limit,
            "best_candidate_reprojection_rms_px": best_reprojection_rms,
            "refinement_failure_reasons": refinement_failures,
        })
    if not valid_candidates:
        return unavailable(
            "no candidate passed positive-depth, forward-normal, and reprojection checks "
            f"(rejected={rejected})"
        )

    selected = min(valid_candidates, key=lambda candidate: candidate["reprojection_rms"])
    rotation_vector = selected["rotation_vector"]
    translation_vector = selected["translation_vector"]
    rotation_matrix = selected["rotation_matrix"]
    face_normal = selected["face_normal"]
    reprojection_rms = selected["reprojection_rms"]
    try:
        raw_euler = tuple(
            float(value) for value in cv2.RQDecomp3x3(rotation_matrix)[0]
        )
    except cv2.error as exc:
        raw_euler = ()
        if diagnostics is not None:
            diagnostics["euler_decomposition_failure_reason"] = (
                f"{type(exc).__name__}: {exc}"
            )
    raw_euler_values = [
        value if math.isfinite(value) else None for value in raw_euler
    ]

    if diagnostics is not None:
        diagnostics.update({
            "solver": selected["solver"],
            "image_size": [int(width), int(height)],
            "camera_focal_length_px": focal_length,
            "rotation_vector_radians": [
                float(value) for value in rotation_vector.reshape(-1)
            ],
            "translation_vector": [float(value) for value in translation_vector],
            "minimum_camera_depth": selected["minimum_camera_depth"],
            "face_normal_camera": [float(value) for value in face_normal],
            "raw_euler_degrees": raw_euler_values,
            "reprojection_rms_px": reprojection_rms,
        })

    # Euler decompositions can represent the same forward-facing pose with a
    # roll beyond 90 degrees. Use the face normal for attention yaw and pitch.
    yaw = math.degrees(math.atan2(face_normal[0], face_normal[2]))
    pitch = math.degrees(
        math.atan2(
            -face_normal[1],
            math.hypot(face_normal[0], face_normal[2]),
        )
    )
    roll = raw_euler[2] if len(raw_euler) == 3 and math.isfinite(raw_euler[2]) else None
    if not all(math.isfinite(value) for value in (pitch, yaw)):
        return unavailable("face-normal yaw or pitch was non-finite")
    return {"pitch": pitch, "yaw": yaw, "roll": roll}


def append_timeline_segment(activity_key, start_at, end_at):
    if end_at <= start_at or session_state["started_at"] is None:
        return
    start_seconds = max(0.0, start_at - session_state["started_at"])
    end_seconds = max(start_seconds, end_at - session_state["started_at"])
    timeline = session_state["timeline"]
    if (
        timeline
        and timeline[-1]["key"] == activity_key
        and abs(timeline[-1]["end_seconds"] - start_seconds) < 1e-6
    ):
        timeline[-1]["end_seconds"] = end_seconds
        return
    timeline.append({
        "key": activity_key,
        "start_seconds": start_seconds,
        "end_seconds": end_seconds,
    })


def account_session_until(now):
    if not session_state["running"] or session_state["started_at"] is None:
        return
    previous_at = session_state["last_accounted_at"]
    if previous_at is None:
        previous_at = session_state["started_at"]
    elapsed = max(0.0, now - previous_at)
    if elapsed <= 0.0:
        return

    activity_key = STATE_KEYS.get(session_state["current_state"])
    credited = min(elapsed, MAX_CREDITED_FRAME_GAP_SECONDS) if activity_key else 0.0
    if credited > 0.0:
        session_state["durations"][activity_key] += credited
        append_timeline_segment(activity_key, previous_at, previous_at + credited)

    unknown = elapsed - credited
    if unknown > 0.0:
        session_state["durations"]["unknown"] += unknown
        append_timeline_segment(
            "unknown", previous_at + credited, previous_at + elapsed
        )
    session_state["last_accounted_at"] = now


def log_tracking_sample():
    if not TRACKING_DIAGNOSTICS_ENABLED:
        return
    pose = session_state["head_pose"] or {}
    classified_seconds = sum(
        session_state["durations"][key] for key in DURATION_KEYS if key != "unknown"
    )
    diagnostic = {
        "face_detected": session_state["face_count"] > 0,
        "landmark_success": session_state["landmark_success"],
        "landmark_count": session_state["face_count"],
        "yaw": pose.get("yaw"),
        "pitch": pose.get("pitch"),
        "eye_aspect_ratio": session_state["eye_aspect_ratio"],
        "head_pose_diagnostics": session_state["head_pose_diagnostics"],
        "raw_state": session_state["raw_state"],
        "confirmed_state": session_state["current_state"],
        "classification_failure_reason": session_state["classification_reason"],
        "head_pose_failure_reason": session_state["head_pose_failure_reason"],
        "durations_seconds": {
            key: round(value, 3) for key, value in session_state["durations"].items()
        },
        "classified_seconds": round(classified_seconds, 3),
        "unknown_seconds": round(session_state["durations"]["unknown"], 3),
    }
    app.logger.info("tracking_sample %s", json.dumps(diagnostic, sort_keys=True))


def update_activity_classification(faces, width, height, now):
    session_state["face_count"] = len(faces)
    session_state["landmark_success"] = True
    session_state["head_pose_failure_reason"] = None
    if not faces:
        session_state["face_status"] = "No face detected"
        session_state["eye_aspect_ratio"] = None
        session_state["head_pose"] = None
        session_state["head_pose_history"] = []
        session_state["head_pose_diagnostics"] = None
        session_state["eyes_closed_since"] = None
        session_state["looking_away_since"] = None
        if session_state["missing_since"] is None:
            session_state["missing_since"] = now
        session_state["drowsiness_status"] = "Waiting for face"
        session_state["current_state"] = (
            "Away from Desk"
            if now - session_state["missing_since"] >= MISSING_FACE_SECONDS
            else "Checking face"
        )
        if session_state["current_state"] == "Away from Desk":
            session_state["raw_state"] = "Away from Desk"
            session_state["classification_reason"] = "face absence exceeded the configured grace period"
        else:
            session_state["raw_state"] = "Unknown / Checking"
            session_state["classification_reason"] = "waiting for sustained face absence confirmation"
        session_state["head_pose_failure_reason"] = "no face landmarks were returned"
        log_tracking_sample()
        return

    landmarks = faces[0]
    eye_failure_reason = None
    try:
        ear = measure_eye_aspect_ratio(landmarks)
    except Exception as exc:
        ear = None
        eye_failure_reason = f"{type(exc).__name__}: {exc}"
    pose_diagnostics = {}
    try:
        pose = estimate_head_pose(landmarks, width, height, pose_diagnostics)
    except Exception as exc:
        pose = None
        pose_diagnostics["failure_reason"] = f"{type(exc).__name__}: {exc}"
    classification_pose = pose
    if pose is None:
        session_state["head_pose_history"] = []
    else:
        history = session_state["head_pose_history"]
        history.append({"yaw": pose["yaw"], "pitch": pose["pitch"]})
        del history[:-5]
        pose = dict(pose)
        pose["yaw"] = float(np.median([sample["yaw"] for sample in history]))
        pose["pitch"] = float(np.median([sample["pitch"] for sample in history]))
    session_state["missing_since"] = None
    session_state["face_status"] = "Face detected"
    session_state["eye_aspect_ratio"] = ear
    session_state["head_pose_failure_reason"] = pose_diagnostics.get("failure_reason")
    session_state["head_pose_diagnostics"] = pose_diagnostics or None
    session_state["head_pose"] = (
        {
            key: round(value, 1) if value is not None else None
            for key, value in pose.items()
        }
        if pose else None
    )

    if ear is not None and ear < EYE_ASPECT_RATIO_THRESHOLD:
        session_state["raw_state"] = "Possible Drowsiness"
        if session_state["eyes_closed_since"] is None:
            session_state["eyes_closed_since"] = now
        session_state["looking_away_since"] = None
        if now - session_state["eyes_closed_since"] >= EYE_CLOSED_SECONDS:
            session_state["current_state"] = "Drowsy"
            session_state["drowsiness_status"] = "Possible drowsiness: prolonged eye closure"
            session_state["classification_reason"] = "eye aspect ratio stayed below threshold for the configured duration"
        else:
            session_state["current_state"] = "Checking eyes"
            session_state["drowsiness_status"] = "Monitoring eye closure; blink grace period"
            session_state["classification_reason"] = "eye closure detected; waiting to distinguish a blink from sustained closure"
        log_tracking_sample()
        return

    session_state["eyes_closed_since"] = None
    session_state["drowsiness_status"] = (
        "Available: eye closure monitored"
        if ear is not None
        else "Drowsiness unavailable: eye landmarks unreliable"
    )
    if pose is None:
        session_state["looking_away_since"] = None
        session_state["current_state"] = "Head pose unavailable"
        session_state["raw_state"] = "Unknown / Checking"
        session_state["classification_reason"] = (
            eye_failure_reason
            and f"eye measurement failed ({eye_failure_reason}); "
            or ""
        ) + (
            session_state["head_pose_failure_reason"]
            or "head-pose estimation returned no pose"
        )
        log_tracking_sample()
        return

    looks_away = (
        abs(classification_pose["yaw"]) >= AWAY_YAW_DEGREES
        or abs(classification_pose["pitch"]) >= AWAY_PITCH_DEGREES
    )
    if looks_away:
        session_state["raw_state"] = "Looking Away"
        if session_state["looking_away_since"] is None:
            session_state["looking_away_since"] = now
        if now - session_state["looking_away_since"] >= LOOK_AWAY_SECONDS:
            session_state["current_state"] = "Looking Away"
            session_state["classification_reason"] = "head pose exceeded an away threshold for the configured duration"
        else:
            session_state["current_state"] = "Checking head pose"
            session_state["classification_reason"] = "head pose exceeded an away threshold; waiting for persistence confirmation"
    else:
        session_state["looking_away_since"] = None
        session_state["current_state"] = "Active / At Screen"
        session_state["raw_state"] = "Active / At Screen"
        session_state["classification_reason"] = (
            "valid head pose is within screen-facing thresholds"
            if ear is not None
            else "valid head pose is within screen-facing thresholds; eye measurement unavailable"
        )
    log_tracking_sample()


def session_response(now=None):
    now = time.monotonic() if now is None else now
    running = session_state["running"]
    if running:
        account_session_until(now)
    duration = session_state["stopped_duration"]
    if running and session_state["started_at"] is not None:
        duration = now - session_state["started_at"]
    classified_seconds = sum(
        session_state["durations"][key] for key in DURATION_KEYS if key != "unknown"
    )
    has_started = session_state["has_started"] or classified_seconds > 0
    if duration > 0.0:
        percentages = {
            key: (
                round((session_state["durations"][key] / duration) * 100.0, 2)
                if classified_seconds > 0.0 else None
            )
            for key in DURATION_KEYS if key != "unknown"
        }
        tracking_coverage_percent = round(
            min(100.0, max(0.0, classified_seconds / duration * 100.0)), 2
        )
    else:
        percentages = {
            key: None for key in DURATION_KEYS if key != "unknown"
        }
        tracking_coverage_percent = None
    timeline = [
        {
            "key": segment["key"],
            "activity": DURATION_LABELS[segment["key"]],
            "start_seconds": round(segment["start_seconds"], 3),
            "end_seconds": round(segment["end_seconds"], 3),
            "duration_seconds": round(
                segment["end_seconds"] - segment["start_seconds"], 3
            ),
        }
        for segment in session_state["timeline"]
    ]
    return {
        "success": True,
        "running": running,
        "has_started": has_started,
        "session_duration_seconds": round(duration, 1),
        "classified_seconds": round(classified_seconds, 1),
        "unknown_seconds": round(session_state["durations"]["unknown"], 1),
        "tracking_coverage_percent": tracking_coverage_percent,
        "current_state": session_state["current_state"],
        "raw_state": session_state["raw_state"],
        "classification_reason": session_state["classification_reason"],
        "landmark_success": session_state["landmark_success"],
        "head_pose_failure_reason": session_state["head_pose_failure_reason"],
        "head_pose_diagnostics": session_state["head_pose_diagnostics"],
        "face_status": session_state["face_status"],
        "face_count": session_state["face_count"],
        "drowsiness_status": session_state["drowsiness_status"],
        "drowsiness_measurement_available": session_state["eye_aspect_ratio"] is not None,
        "eye_aspect_ratio": round(session_state["eye_aspect_ratio"], 3) if session_state["eye_aspect_ratio"] is not None else None,
        "head_pose": session_state["head_pose"],
        "durations_seconds": {key: round(value, 1) for key, value in session_state["durations"].items()},
        "percentages": percentages,
        "session_started_at": session_state["started_at_wall"],
        "session_ended_at": session_state["stopped_at_wall"],
        "timeline": timeline,
    }


@app.route("/session/start", methods=["POST"])
def start_session():
    now = time.monotonic()
    payload = request.get_json(silent=True)
    owner_token = payload.get("owner_token") if isinstance(payload, dict) else None
    if not isinstance(owner_token, str) or not owner_token.strip() or len(owner_token) > 128:
        return jsonify({"success": False, "error": "A valid session owner token is required."}), 400
    with tracker_lock:
        if session_state["running"] and session_state["owner_token"] != owner_token:
            return jsonify({"success": False, "error": "Another browser tab already owns the active session."}), 409
        if not session_state["running"]:
            session_state.clear()
            session_state.update(new_session_state())
            session_state.update({
                "running": True,
                "has_started": True,
                "owner_token": owner_token,
                "started_at": now,
                "started_at_wall": local_timestamp(),
                "last_accounted_at": now,
                "current_state": "Checking face",
                "raw_state": "Unknown / Checking",
                "classification_reason": "waiting for the first camera frame",
                "face_status": "Waiting for frame",
                "drowsiness_status": "Waiting for face",
            })
        return jsonify(session_response(now))


@app.route("/session/stop", methods=["POST"])
def stop_session():
    now = time.monotonic()
    payload = request.get_json(silent=True)
    owner_token = payload.get("owner_token") if isinstance(payload, dict) else None
    with tracker_lock:
        current_owner = session_state["owner_token"]
        if current_owner is not None and owner_token != current_owner:
            return jsonify({"success": False, "error": "This browser tab does not own the current session."}), 409
        if session_state["running"]:
            account_session_until(now)
            session_state["stopped_duration"] = max(
                0.0, now - session_state["started_at"]
            )
            session_state["stopped_at_wall"] = local_timestamp()
            session_state["running"] = False
            session_state["started_at"] = None
            session_state["last_accounted_at"] = None
            session_state["current_state"] = "Session stopped"
        return jsonify(session_response(now))


@app.route("/session/reset", methods=["POST"])
def reset_session():
    now = time.monotonic()
    payload = request.get_json(silent=True)
    owner_token = payload.get("owner_token") if isinstance(payload, dict) else None
    with tracker_lock:
        current_owner = session_state["owner_token"]
        if current_owner is not None and owner_token != current_owner:
            return jsonify({"success": False, "error": "This browser tab does not own the current session."}), 409
        was_running = session_state["running"]
        session_owner = current_owner if was_running else None
        session_state.clear()
        session_state.update(new_session_state())
        if was_running:
            session_state.update({
                "running": True,
                "has_started": True,
                "owner_token": session_owner,
                "started_at": now,
                "started_at_wall": local_timestamp(),
                "last_accounted_at": now,
                "current_state": "Checking face",
                "raw_state": "Unknown / Checking",
                "classification_reason": "waiting for the first camera frame",
                "face_status": "Waiting for frame",
                "drowsiness_status": "Waiting for face",
            })
        return jsonify(session_response(now))


@app.route("/track-frame", methods=["POST"])
def track_frame():
    def unavailable_response(now, face_status, reason, landmark_success=False):
        account_session_until(now)
        session_state["current_state"] = "Tracking unavailable"
        session_state["raw_state"] = "Unknown / Checking"
        session_state["classification_reason"] = reason
        session_state["landmark_success"] = landmark_success
        session_state["face_status"] = face_status
        session_state["face_count"] = 0
        session_state["drowsiness_status"] = "Drowsiness unavailable"
        session_state["eye_aspect_ratio"] = None
        session_state["head_pose"] = None
        session_state["head_pose_history"] = []
        session_state["head_pose_diagnostics"] = None
        session_state["missing_since"] = None
        session_state["looking_away_since"] = None
        session_state["eyes_closed_since"] = None
        log_tracking_sample()
        return session_response(now)

    payload = request.get_json(silent=True)
    owner_token = payload.get("owner_token") if isinstance(payload, dict) else None
    with tracker_lock:
        if not session_state["running"]:
            return jsonify({"success": False, "error": "Start a session before sending frames."}), 409
        if owner_token != session_state["owner_token"]:
            return jsonify({"success": False, "error": "This browser tab does not own the current session."}), 409
        now = time.monotonic()
        if face_landmarker is None:
            tracking = unavailable_response(
                now, "Landmarker unavailable", "MediaPipe face landmarker is unavailable"
            )
            return jsonify({
                "success": False,
                "error": "MediaPipe face landmarker is not available.",
                "tracking": tracking,
            }), 503
        try:
            frame = get_request_image()
        except ValueError as exc:
            tracking = unavailable_response(now, "Invalid frame", str(exc))
            return jsonify({"success": False, "error": str(exc), "tracking": tracking}), 400

        landmark_success = False
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = face_landmarker.detect(mp_image)
            faces = result.face_landmarks or []
            landmark_success = True
            account_session_until(now)
            height, width = frame.shape[:2]
            update_activity_classification(faces, width, height, now)
            return jsonify(session_response(now))
        except Exception as exc:
            app.logger.exception("Live attention frame analysis failed")
            tracking = unavailable_response(
                now,
                "Analysis failed",
                f"frame analysis failed: {type(exc).__name__}: {exc}",
                landmark_success=landmark_success,
            )
            return jsonify({
                "success": False,
                "error": f"Live analysis failed: {exc}",
                "tracking": tracking,
            }), 500


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify(model_status())


@app.route("/detect-face", methods=["POST"])
def detect_face():
    if face_cascade is None:
        return jsonify({"success": False, "error": "OpenCV face detector is not available."}), 503
    try:
        frame = get_request_image()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(35, 35)
        )
        h, w = frame.shape[:2]
        results = [
            {"x": int(x), "y": int(y), "width": int(fw), "height": int(fh),
             "center_x": round(float((x + fw / 2) / w), 4),
             "center_y": round(float((y + fh / 2) / h), 4)}
            for x, y, fw, fh in faces
        ]
        return jsonify({"success": True, "face_detected": len(results) > 0,
                        "face_count": len(results), "faces": results})
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception as exc:
        app.logger.exception("Face detection failed")
        return jsonify({"success": False, "error": f"Face detection failed: {exc}"}), 500


@app.route("/face-landmarks", methods=["POST"])
def face_landmarks():
    if face_landmarker is None:
        return jsonify({"success": False, "error": "MediaPipe face landmarker is not available."}), 503
    try:
        frame = get_request_image()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = face_landmarker.detect(mp_image)
        faces = []
        for landmarks in (result.face_landmarks or []):
            points = [{"x": round(float(p.x), 5), "y": round(float(p.y), 5),
                       "z": round(float(p.z), 5)} for p in landmarks]
            faces.append({"landmark_count": len(points), "landmarks": points})
        return jsonify({"success": True, "face_detected": len(faces) > 0,
                        "face_count": len(faces), "faces": faces})
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception as exc:
        app.logger.exception("Face landmark detection failed")
        return jsonify({"success": False, "error": f"Landmark detection failed: {exc}"}), 500


def extract_features(payload):
    """Preserve real categorical values and reject missing or invalid source features."""
    features = payload.get("features")
    if isinstance(features, dict):
        missing = [name for name in FEATURE_NAMES if name not in features]
        if missing:
            raise ValueError(
                f"Missing {len(missing)} required features: {', '.join(missing)}"
            )
        values = [features[name] for name in FEATURE_NAMES]
    elif isinstance(features, list):
        if len(features) != EXPECTED_FEATURES:
            raise ValueError(f"Exactly {EXPECTED_FEATURES} features are required; received {len(features)}.")
        values = features
    else:
        raise ValueError("Provide 'features' as a list of 37 values or a dictionary containing all 37 named features.")
    normalized = {}
    for name, value in zip(FEATURE_NAMES, values):
        if name in CATEGORICAL_FEATURES:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Feature '{name}' must be a non-empty category string.")
            normalized[name] = value
            continue
        try:
            numeric_value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Feature '{name}' must be numeric.") from exc
        if not math.isfinite(numeric_value):
            raise ValueError(f"Feature '{name}' must be finite.")
        normalized[name] = numeric_value
    return pd.DataFrame([[normalized[name] for name in FEATURE_NAMES]], columns=FEATURE_NAMES)


def run_model_prediction(payload):
    if model is None or preprocessor is None:
        raise RuntimeError("The trained model or preprocessor is not loaded. Check /health for details.")
    raw_features = extract_features(payload)
    processed = preprocessor.transform(raw_features)
    prediction = model.predict(processed, verbose=0)
    array = np.asarray(prediction)
    response = {"success": True, "prediction_shape": list(array.shape)}
    if array.ndim == 2 and array.shape[1] == 1:
        score = float(array[0][0])
        response["score"] = score
        response["predicted_class"] = int(score >= 0.5)
    elif array.ndim == 2 and array.shape[1] > 1:
        scores = [float(v) for v in array[0]]
        response["class_scores"] = scores
        response["predicted_class"] = int(np.argmax(array[0]))
    else:
        response["raw_prediction"] = array.tolist()
    response["interpretation"] = (
        "Model output is returned without assigning attention labels. Confirm the dataset's class-label meaning before interpreting it."
    )
    return response


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return jsonify({"success": False, "error": "Request body must be a JSON object."}), 400
    try:
        return jsonify(run_model_prediction(payload))
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except RuntimeError as exc:
        return jsonify({"success": False, "error": str(exc)}), 503
    except Exception as exc:
        app.logger.exception("Model prediction failed")
        return jsonify({"success": False, "error": f"Prediction failed: {exc}"}), 500


@app.route("/attention", methods=["POST"])
def attention():
    """Compatibility endpoint. It deliberately does not invent attention percentages."""
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return jsonify({"success": False, "error": "Request body must be a JSON object."}), 400
    try:
        result = run_model_prediction(payload)
        result["attention_percentages"] = None
        result["attention_status"] = (
            "Unavailable until all 37 real features are extracted from the live camera and class labels are verified."
        )
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except RuntimeError as exc:
        return jsonify({"success": False, "error": str(exc)}), 503
    except Exception as exc:
        app.logger.exception("Attention endpoint failed")
        return jsonify({"success": False, "error": f"Attention request failed: {exc}"}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True, use_reloader=False)
