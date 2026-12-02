import base64
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import app as focusflow
import cv2
import numpy as np


class FakeClock:
    def __init__(self, value=100.0):
        self.value = value

    def monotonic(self):
        return self.value


def synthetic_face_landmarks(
    width=640, height=480, pitch=0.0, yaw=0.0, roll=0.0,
    camera_focal_length=None,
):
    model_points = np.asarray([
        (0.0, 0.0, 0.0),
        (0.0, 63.6, -12.5),
        (-43.3, -32.7, -26.0),
        (43.3, -32.7, -26.0),
        (-28.9, 28.9, -24.1),
        (28.9, 28.9, -24.1),
    ], dtype=np.float64)
    focal_length = float(camera_focal_length or width)
    camera_matrix = np.asarray([
        [focal_length, 0.0, width / 2.0],
        [0.0, focal_length, height / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    rotation_vector = np.radians([pitch, yaw, roll]).reshape(3, 1)
    projected, _ = cv2.projectPoints(
        model_points,
        rotation_vector,
        np.asarray([[0.0], [0.0], [600.0]], dtype=np.float64),
        camera_matrix,
        np.zeros((4, 1)),
    )
    landmarks = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(478)]
    for index, point in zip((1, 152, 33, 263, 61, 291), projected.reshape(-1, 2)):
        landmarks[index].x = float(point[0] / width)
        landmarks[index].y = float(point[1] / height)
    return landmarks


def noisy_face_landmarks(
    seed, noise_px=2.5, width=640, height=480, pitch=0.0, yaw=0.0,
    roll=0.0, camera_focal_length=580.0,
):
    landmarks = synthetic_face_landmarks(
        width, height, pitch, yaw, roll, camera_focal_length
    )
    rng = np.random.default_rng(seed)
    for index in (1, 152, 33, 263, 61, 291):
        x_noise, y_noise = rng.normal(0.0, noise_px, 2)
        landmarks[index].x += float(x_noise / width)
        landmarks[index].y += float(y_noise / height)
    return landmarks


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.original_state = focusflow.session_state
        self.original_landmarker = focusflow.face_landmarker
        focusflow.session_state = focusflow.new_session_state()
        self.clock = FakeClock()
        self.time_patch = patch.object(
            focusflow, "time", SimpleNamespace(monotonic=self.clock.monotonic)
        )
        self.time_patch.start()
        self.diagnostics_patch = patch.object(
            focusflow, "TRACKING_DIAGNOSTICS_ENABLED", False
        )
        self.diagnostics_patch.start()
        self.client = focusflow.app.test_client()
        self.owner_token = "test-client"

    def tearDown(self):
        self.diagnostics_patch.stop()
        self.time_patch.stop()
        focusflow.session_state = self.original_state
        focusflow.face_landmarker = self.original_landmarker

    def start_session(self):
        response = self.client.post(
            "/session/start", json={"owner_token": self.owner_token}
        )
        self.assertEqual(response.status_code, 200)
        return response.get_json()

    def observe(self, at, ear=0.3, pose=None, has_face=True):
        self.clock.value = at
        focusflow.account_session_until(at)
        faces = [object()] if has_face else []
        with patch.object(focusflow, "measure_eye_aspect_ratio", return_value=ear), \
                patch.object(focusflow, "estimate_head_pose", return_value=pose):
            focusflow.update_activity_classification(faces, 640, 480, at)

    def test_continuous_active_duration_and_session_reconciliation(self):
        self.start_session()
        front_pose = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}
        self.observe(100.0, pose=front_pose)
        self.observe(101.5, pose=front_pose)
        self.observe(103.0, pose=front_pose)

        result = focusflow.session_response(103.0)
        self.assertEqual(result["current_state"], "Active / At Screen")
        self.assertAlmostEqual(result["durations_seconds"]["active"], 3.0)
        self.assertAlmostEqual(
            sum(result["durations_seconds"].values()),
            result["session_duration_seconds"],
        )

    def test_synthetic_pose_geometry_recovers_front_yaw_and_pitch(self):
        front = focusflow.estimate_head_pose(synthetic_face_landmarks(), 640, 480)
        yawed = focusflow.estimate_head_pose(
            synthetic_face_landmarks(yaw=30.0), 640, 480
        )
        yawed_left = focusflow.estimate_head_pose(
            synthetic_face_landmarks(yaw=-30.0), 640, 480
        )
        pitched = focusflow.estimate_head_pose(
            synthetic_face_landmarks(pitch=20.0), 640, 480
        )
        pitched_up = focusflow.estimate_head_pose(
            synthetic_face_landmarks(pitch=-20.0), 640, 480
        )

        self.assertIsNotNone(front)
        self.assertAlmostEqual(front["yaw"], 0.0, places=1)
        self.assertAlmostEqual(front["pitch"], 0.0, places=1)
        self.assertAlmostEqual(yawed["yaw"], 30.0, places=1)
        self.assertAlmostEqual(yawed_left["yaw"], -30.0, places=1)
        self.assertAlmostEqual(pitched["pitch"], 20.0, places=1)
        self.assertAlmostEqual(pitched_up["pitch"], -20.0, places=1)

    def test_noisy_realistic_landmarks_select_positive_depth_pose(self):
        yaw_errors = []
        pitch_errors = []
        for seed in range(32):
            diagnostics = {}
            landmarks = noisy_face_landmarks(
                seed, pitch=-10.0, yaw=18.0, roll=4.0
            )
            pose = focusflow.estimate_head_pose(landmarks, 640, 480, diagnostics)

            with self.subTest(seed=seed):
                self.assertIsNotNone(pose, diagnostics)
                self.assertGreater(diagnostics["minimum_camera_depth"], 0.0)
                self.assertGreater(diagnostics["face_normal_camera"][2], 0.0)
                self.assertLessEqual(
                    diagnostics["reprojection_rms_px"],
                    diagnostics["reprojection_rms_limit_px"],
                )
                yaw_errors.append(abs(pose["yaw"] - 18.0))
                pitch_errors.append(abs(pose["pitch"] + 10.0))

        self.assertLess(float(np.median(yaw_errors)), 5.0)
        self.assertLess(float(np.percentile(yaw_errors, 90)), 10.0)
        self.assertLess(float(np.median(pitch_errors)), 5.0)
        self.assertLess(float(np.percentile(pitch_errors, 90)), 10.0)

    def test_negative_depth_solver_candidate_is_rejected(self):
        landmarks = synthetic_face_landmarks()
        solve_pnp = cv2.solvePnP

        def candidate_solver(*args, **kwargs):
            if kwargs.get("flags") == cv2.SOLVEPNP_EPNP:
                return (
                    True,
                    np.zeros((3, 1), dtype=np.float64),
                    np.asarray([[0.0], [0.0], [-600.0]], dtype=np.float64),
                )
            return solve_pnp(*args, **kwargs)

        diagnostics = {}
        with patch.object(focusflow.cv2, "solvePnP", side_effect=candidate_solver):
            pose = focusflow.estimate_head_pose(
                landmarks, 640, 480, diagnostics
            )

        self.assertIsNotNone(pose)
        self.assertGreater(diagnostics["minimum_camera_depth"], 0.0)
        self.assertGreater(
            diagnostics["rejected_candidates"]["non_positive_depth"], 0
        )

    def test_noisy_front_and_turns_confirm_expected_activity_states(self):
        self.start_session()
        observations = [
            (100.0, 0.0, "Active / At Screen"),
            (100.6, 0.0, "Active / At Screen"),
            (101.2, 0.0, "Active / At Screen"),
            (102.0, 34.0, "Checking head pose"),
            (103.3, 34.0, "Looking Away"),
            (104.0, 34.0, "Looking Away"),
            (105.3, 34.0, "Looking Away"),
            (106.0, 34.0, "Looking Away"),
        ]
        with patch.object(focusflow, "measure_eye_aspect_ratio", return_value=0.3):
            for index, (at, yaw, expected_state) in enumerate(observations):
                self.clock.value = at
                focusflow.account_session_until(at)
                landmarks = noisy_face_landmarks(
                    index + 100, pitch=0.0, yaw=yaw
                )
                focusflow.update_activity_classification(
                    [landmarks], 640, 480, at
                )
                self.assertEqual(
                    focusflow.session_state["current_state"], expected_state
                )

        result = focusflow.session_response(106.0)
        self.assertGreater(result["durations_seconds"]["active"], 0.0)
        self.assertGreater(result["durations_seconds"]["looking_away"], 0.0)

    def test_forward_facing_pose_is_not_rejected_for_euler_roll_over_90(self):
        diagnostics = {}
        landmarks = synthetic_face_landmarks(roll=120.0)

        pose = focusflow.estimate_head_pose(landmarks, 640, 480, diagnostics)

        self.assertIsNotNone(pose)
        self.assertAlmostEqual(pose["yaw"], 0.0, places=1)
        self.assertAlmostEqual(pose["pitch"], 0.0, places=1)
        self.assertAlmostEqual(pose["roll"], 120.0, places=1)
        self.assertIn("+ITERATIVE", diagnostics["solver"])
        self.assertAlmostEqual(diagnostics["face_normal_camera"][2], 1.0, places=3)
        self.assertGreater(diagnostics["minimum_camera_depth"], 0.0)
        self.assertLess(diagnostics["reprojection_rms_px"], 1e-3)
        focusflow.update_activity_classification([landmarks], 640, 480, 100.0)
        self.assertEqual(
            focusflow.session_state["current_state"], "Active / At Screen"
        )

    def test_unmirrored_landmarks_reach_active_and_looking_away_states(self):
        self.start_session()
        with patch.object(focusflow, "measure_eye_aspect_ratio", return_value=0.3):
            focusflow.update_activity_classification(
                [synthetic_face_landmarks()], 640, 480, 100.0
            )
            self.assertEqual(
                focusflow.session_state["current_state"], "Active / At Screen"
            )
            self.assertEqual(focusflow.session_state["raw_state"], "Active / At Screen")
            focusflow.update_activity_classification(
                [synthetic_face_landmarks(yaw=30.0)], 640, 480, 101.0
            )
            focusflow.update_activity_classification(
                [synthetic_face_landmarks(yaw=30.0)], 640, 480, 102.3
            )

        self.assertEqual(focusflow.session_state["current_state"], "Looking Away")
        self.assertEqual(focusflow.session_state["raw_state"], "Looking Away")

    def test_dashboard_sends_native_orientation_frames(self):
        html = (Path(focusflow.BASE_DIR) / "templates" / "index.html").read_text(
            encoding="utf-8"
        )
        self.assertIn("transform:scaleX(-1)", html)
        self.assertIn("ctx.drawImage(video, 0, 0, canvas.width, canvas.height)", html)
        self.assertNotIn("ctx.scale(-1, 1)", html)

    def test_tracking_diagnostic_logs_measurements_states_and_reason(self):
        self.start_session()
        landmarks = synthetic_face_landmarks()
        with patch.object(focusflow, "measure_eye_aspect_ratio", return_value=0.3), \
                patch.object(focusflow, "TRACKING_DIAGNOSTICS_ENABLED", True), \
                self.assertLogs(focusflow.app.logger, level="INFO") as captured:
            focusflow.update_activity_classification([landmarks], 640, 480, 100.0)

        log_entry = next(
            line for line in captured.output if "tracking_sample " in line
        )
        diagnostic = json.loads(log_entry.split("tracking_sample ", 1)[1])
        self.assertTrue(diagnostic["landmark_success"])
        self.assertTrue(diagnostic["face_detected"])
        self.assertAlmostEqual(diagnostic["yaw"], 0.0, places=1)
        self.assertAlmostEqual(diagnostic["pitch"], 0.0, places=1)
        self.assertEqual(diagnostic["eye_aspect_ratio"], 0.3)
        self.assertEqual(diagnostic["raw_state"], "Active / At Screen")
        self.assertEqual(diagnostic["confirmed_state"], "Active / At Screen")
        self.assertIn("face_normal_camera", diagnostic["head_pose_diagnostics"])
        self.assertIn("classification_failure_reason", diagnostic)
        self.assertIn("durations_seconds", diagnostic)

    def test_eye_aspect_ratio_uses_landmark_geometry(self):
        landmarks = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(478)]
        eye_points = {
            33: (0.0, 0.5), 160: (0.3, 0.4), 158: (0.7, 0.4),
            133: (1.0, 0.5), 153: (0.7, 0.6), 144: (0.3, 0.6),
            362: (0.0, 0.5), 385: (0.3, 0.4), 387: (0.7, 0.4),
            263: (1.0, 0.5), 373: (0.7, 0.6), 380: (0.3, 0.6),
        }
        for index, (x, y) in eye_points.items():
            landmarks[index].x = x
            landmarks[index].y = y

        self.assertAlmostEqual(focusflow.measure_eye_aspect_ratio(landmarks), 0.2)

    def test_active_looking_away_and_back_preserves_each_duration(self):
        self.start_session()
        front_pose = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}
        away_pose = {"yaw": 35.0, "pitch": 0.0, "roll": 0.0}

        self.observe(100.0, pose=front_pose)
        self.observe(101.0, pose=front_pose)
        self.observe(102.0, pose=away_pose)
        self.observe(103.3, pose=away_pose)
        self.observe(105.0, pose=away_pose)
        self.assertEqual(focusflow.session_state["current_state"], "Looking Away")

        self.observe(106.0, pose=front_pose)
        self.observe(108.0, pose=front_pose)
        self.assertEqual(focusflow.session_state["current_state"], "Active / At Screen")
        result = focusflow.session_response(108.0)
        self.assertGreater(result["durations_seconds"]["active"], 0.0)
        self.assertGreater(result["durations_seconds"]["looking_away"], 0.0)

    def test_active_away_and_return_preserves_durations(self):
        self.start_session()
        front_pose = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}

        self.observe(100.0, pose=front_pose)
        self.observe(101.0, pose=front_pose)
        self.observe(102.0, has_face=False)
        self.observe(112.1, has_face=False)
        self.assertEqual(focusflow.session_state["current_state"], "Away from Desk")
        self.observe(114.0, has_face=False)
        self.observe(115.0, pose=front_pose)
        self.observe(117.0, pose=front_pose)

        result = focusflow.session_response(117.0)
        self.assertEqual(result["current_state"], "Active / At Screen")
        self.assertGreater(result["durations_seconds"]["active"], 0.0)
        self.assertGreater(result["durations_seconds"]["away_from_desk"], 0.0)
        self.assertAlmostEqual(
            sum(result["durations_seconds"].values()),
            result["session_duration_seconds"],
        )

    def test_sustained_eye_closure_then_open_eyes_preserves_drowsy_time(self):
        self.start_session()
        front_pose = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}

        self.observe(100.0, ear=0.3, pose=front_pose)
        self.observe(101.0, ear=0.3, pose=front_pose)
        self.observe(102.3, ear=0.15, pose=front_pose)
        self.observe(104.0, ear=0.15, pose=front_pose)
        self.assertEqual(focusflow.session_state["current_state"], "Drowsy")
        self.observe(105.0, ear=0.3, pose=front_pose)
        self.observe(106.0, ear=0.3, pose=front_pose)

        result = focusflow.session_response(106.0)
        self.assertEqual(result["current_state"], "Active / At Screen")
        self.assertGreater(result["durations_seconds"]["drowsy"], 0.0)
        self.assertGreater(result["durations_seconds"]["active"], 0.0)

    def test_missing_head_pose_or_eye_measurement_is_unknown_not_away(self):
        self.start_session()
        self.observe(101.0, ear=0.3, pose=None)
        self.assertEqual(focusflow.session_state["face_status"], "Face detected")
        self.assertEqual(focusflow.session_state["current_state"], "Head pose unavailable")
        self.observe(102.0, ear=None, pose=None)
        result = focusflow.session_response(102.0)
        self.assertNotEqual(result["current_state"], "Away from Desk")
        self.assertGreater(result["durations_seconds"]["unknown"], 0.0)

    def test_temporary_face_absence_stays_unknown_and_resets_on_return(self):
        self.start_session()
        self.observe(101.0, has_face=False)
        self.observe(108.0, has_face=False)
        self.assertEqual(focusflow.session_state["current_state"], "Checking face")
        self.observe(109.0, pose={"yaw": 0.0, "pitch": 0.0, "roll": 0.0})

        result = focusflow.session_response(109.0)
        self.assertEqual(result["current_state"], "Active / At Screen")
        self.assertEqual(result["durations_seconds"]["away_from_desk"], 0.0)
        self.assertGreater(result["durations_seconds"]["unknown"], 0.0)

    def test_long_sampling_gap_is_split_into_activity_and_unknown(self):
        self.start_session()
        self.observe(100.0, pose={"yaw": 0.0, "pitch": 0.0, "roll": 0.0})
        self.observe(108.0, pose={"yaw": 0.0, "pitch": 0.0, "roll": 0.0})
        result = focusflow.session_response(108.0)

        self.assertAlmostEqual(result["durations_seconds"]["active"], 2.5)
        self.assertAlmostEqual(result["durations_seconds"]["unknown"], 5.5)
        self.assertAlmostEqual(sum(result["durations_seconds"].values()), 8.0)

    def test_percentages_use_total_session_duration_and_include_unknown(self):
        focusflow.session_state.update({
            "has_started": True,
            "running": False,
            "stopped_duration": 45.0,
            "durations": {
                "active": 20.0,
                "looking_away": 10.0,
                "away_from_desk": 10.0,
                "drowsy": 5.0,
                "unknown": 0.0,
            },
        })
        result = focusflow.session_response(145.0)

        self.assertAlmostEqual(result["percentages"]["active"], 44.44, places=2)
        self.assertAlmostEqual(result["percentages"]["looking_away"], 22.22, places=2)
        self.assertAlmostEqual(result["percentages"]["away_from_desk"], 22.22, places=2)
        self.assertAlmostEqual(result["percentages"]["drowsy"], 11.11, places=2)
        self.assertNotIn("unknown", result["percentages"])
        self.assertEqual(result["tracking_coverage_percent"], 100.0)
        self.assertAlmostEqual(sum(result["percentages"].values()), 100.0, places=1)

    def test_unknown_time_is_excluded_from_activity_shares_and_coverage(self):
        focusflow.session_state.update({
            "has_started": True,
            "running": False,
            "stopped_duration": 40.0,
            "durations": {
                "active": 20.0,
                "looking_away": 0.0,
                "away_from_desk": 0.0,
                "drowsy": 0.0,
                "unknown": 20.0,
            },
        })

        result = focusflow.session_response(140.0)

        self.assertEqual(result["percentages"]["active"], 50.0)
        self.assertNotIn("unknown", result["percentages"])
        self.assertEqual(result["unknown_seconds"], 20.0)
        self.assertEqual(result["tracking_coverage_percent"], 50.0)

    def test_zero_classified_time_has_no_activity_percentages(self):
        focusflow.session_state.update({
            "has_started": True,
            "running": False,
            "stopped_duration": 10.0,
            "durations": {
                "active": 0.0,
                "looking_away": 0.0,
                "away_from_desk": 0.0,
                "drowsy": 0.0,
                "unknown": 10.0,
            },
        })

        result = focusflow.session_response(110.0)

        self.assertTrue(all(value is None for value in result["percentages"].values()))
        self.assertEqual(result["tracking_coverage_percent"], 0.0)

    def test_detector_failure_adds_unknown_and_never_away(self):
        self.start_session()
        self.clock.value = 102.0
        focusflow.face_landmarker = None
        response = self.client.post(
            "/track-frame", json={"owner_token": self.owner_token}
        )

        self.assertEqual(response.status_code, 503)
        result = response.get_json()["tracking"]
        self.assertEqual(result["current_state"], "Tracking unavailable")
        self.assertEqual(result["durations_seconds"]["unknown"], 2.0)
        self.assertEqual(result["durations_seconds"]["away_from_desk"], 0.0)

    def test_invalid_frame_is_unknown_not_face_absence(self):
        self.start_session()
        self.clock.value = 102.0
        response = self.client.post(
            "/track-frame",
            json={"image": "not-an-image", "owner_token": self.owner_token},
        )

        self.assertEqual(response.status_code, 400)
        result = response.get_json()["tracking"]
        self.assertEqual(result["current_state"], "Tracking unavailable")
        self.assertEqual(result["face_status"], "Invalid frame")
        self.assertEqual(result["durations_seconds"]["unknown"], 2.0)
        self.assertEqual(result["durations_seconds"]["away_from_desk"], 0.0)

    def test_head_pose_exception_is_unknown_not_face_absence(self):
        self.start_session()
        frame = np.zeros((24, 32, 3), dtype=np.uint8)
        encoded_ok, encoded = cv2.imencode(".jpg", frame)
        self.assertTrue(encoded_ok)
        data_url = "data:image/jpeg;base64," + base64.b64encode(
            encoded.tobytes()
        ).decode("ascii")
        focusflow.face_landmarker = SimpleNamespace(
            detect=lambda image: SimpleNamespace(face_landmarks=[object()])
        )
        self.clock.value = 101.0

        with patch.object(focusflow, "measure_eye_aspect_ratio", return_value=0.3), \
                patch.object(focusflow, "estimate_head_pose", side_effect=RuntimeError("pose test failure")):
            response = self.client.post(
                "/track-frame",
                json={"image": data_url, "owner_token": self.owner_token},
            )

        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertEqual(result["face_status"], "Face detected")
        self.assertTrue(result["landmark_success"])
        self.assertEqual(result["current_state"], "Head pose unavailable")
        self.assertIn("pose test failure", result["classification_reason"])
        self.assertEqual(result["durations_seconds"]["away_from_desk"], 0.0)

    def test_track_frame_response_contains_live_activity_and_accounting(self):
        self.start_session()
        frame = np.zeros((24, 32, 3), dtype=np.uint8)
        encoded_ok, encoded = cv2.imencode(".jpg", frame)
        self.assertTrue(encoded_ok)
        data_url = "data:image/jpeg;base64," + base64.b64encode(
            encoded.tobytes()
        ).decode("ascii")
        focusflow.face_landmarker = SimpleNamespace(
            detect=lambda image: SimpleNamespace(face_landmarks=[object()])
        )
        front_pose = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}

        with patch.object(focusflow, "measure_eye_aspect_ratio", return_value=0.3), \
                patch.object(focusflow, "estimate_head_pose", return_value=front_pose):
            self.clock.value = 101.0
            first = self.client.post(
                "/track-frame",
                json={"image": data_url, "owner_token": self.owner_token},
            ).get_json()
            self.clock.value = 102.0
            second = self.client.post(
                "/track-frame",
                json={"image": data_url, "owner_token": self.owner_token},
            ).get_json()

        self.assertEqual(first["current_state"], "Active / At Screen")
        self.assertEqual(first["raw_state"], "Active / At Screen")
        self.assertEqual(first["face_count"], 1)
        self.assertTrue(first["landmark_success"])
        self.assertIn("yaw", first["head_pose"])
        self.assertEqual(second["durations_seconds"]["active"], 1.0)
        self.assertEqual(second["durations_seconds"]["unknown"], 1.0)
        self.assertEqual(second["percentages"]["active"], 50.0)
        self.assertNotIn("unknown", second["percentages"])
        self.assertEqual(second["tracking_coverage_percent"], 50.0)

    def test_stop_freezes_totals_and_reset_clears_report_data(self):
        self.start_session()
        self.observe(100.0, pose={"yaw": 0.0, "pitch": 0.0, "roll": 0.0})
        self.clock.value = 102.0
        stopped = self.client.post(
            "/session/stop", json={"owner_token": self.owner_token}
        ).get_json()

        self.assertFalse(stopped["running"])
        self.assertAlmostEqual(stopped["durations_seconds"]["active"], 2.0)
        self.assertAlmostEqual(sum(stopped["durations_seconds"].values()), 2.0)
        self.assertTrue(stopped["timeline"])
        self.assertTrue(stopped["session_started_at"])
        self.assertTrue(stopped["session_ended_at"])
        frozen = dict(stopped["durations_seconds"])

        self.clock.value = 107.0
        again = self.client.post(
            "/session/stop", json={"owner_token": self.owner_token}
        ).get_json()
        self.assertEqual(again["durations_seconds"], frozen)

        reset = self.client.post(
            "/session/reset", json={"owner_token": self.owner_token}
        ).get_json()
        self.assertFalse(reset["has_started"])
        self.assertTrue(all(value == 0.0 for value in reset["durations_seconds"].values()))
        self.assertEqual(reset["timeline"], [])

    def test_other_tab_cannot_start_stop_or_reset_active_session(self):
        self.start_session()
        other = {"owner_token": "another-tab"}
        start = self.client.post("/session/start", json=other)
        stop = self.client.post("/session/stop", json=other)
        reset = self.client.post("/session/reset", json=other)

        self.assertEqual(start.status_code, 409)
        self.assertEqual(stop.status_code, 409)
        self.assertEqual(reset.status_code, 409)
        self.assertTrue(focusflow.session_state["running"])
        self.assertEqual(focusflow.session_state["owner_token"], self.owner_token)

    def test_flask_dashboard_health_and_report_contract(self):
        root = self.client.get("/")
        health = self.client.get("/health")
        self.assertEqual(root.status_code, 200)
        self.assertEqual(health.status_code, 200)
        html = root.get_data(as_text=True)
        for field in (
            "unknownDuration",
            "trackingCoverage",
            "activeDuration",
            "lookingAwayDuration",
            "awayDuration",
            "drowsyDuration",
            "liveDistributionChart",
            "liveTimelineChart",
            "finalReport",
            "sessionDistribution",
            "sessionTimeline",
            "reportSummary",
            "downloadReportBtn",
            "rawState",
            "measurementDetails",
            "classificationReason",
            "activityDataStatus",
            "No reliable activity data",
            "Unclassified / Unknown time",
            "Share of total session time",
            "Each confirmed activity percentage below is a share of total session time.",
            "tracking_coverage_percent",
            "data.unknown_seconds",
            "window.print()",
        ):
            self.assertIn(field, html)
        self.assertNotIn("unknownPercent", html)
        self.assertNotIn("reportUnknownPercent", html)

    def test_prediction_rejects_missing_features(self):
        response = self.client.post("/predict", json={"features": {}})
        self.assertEqual(response.status_code, 400)
        self.assertIn("Missing", response.get_json()["error"])


if __name__ == "__main__":
    unittest.main()
