"""
Real-time webcam test for the drowsiness model trained in drowsiness_detection_system.ipynb

Works with the NEWEST mediapipe (which removed the legacy `mp.solutions` API).
It uses the MediaPipe Tasks `FaceLandmarker` and draws the face tessellation
manually, so the live input still looks like the training data:

  Haar cascade face crop -> face landmarks -> tessellation (white) drawn ON the crop
  -> resize 145x145 -> /255 -> model.predict

Label mapping from the notebook:
  categories = ["Fatigue Subjects", "Active Subjects"]  ->  Fatigue = 0, Active = 1
  sigmoid output ~ 1.0  => ACTIVE
  sigmoid output ~ 0.0  => FATIGUE / DROWSY
So: drowsiness score = 1 - model output

Install:  pip install mediapipe opencv-python tensorflow numpy
Run:      python webcam_drowsiness_test.py
Quit:     press q

The first run downloads `face_landmarker.task` (~4 MB) next to this script.
"""

import os

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")   # silence oneDNN notice
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")    # silence TF info/warnings

import math
import time
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
import tensorflow as tf

# ---------------- CONFIG ----------------
HERE = Path(__file__).resolve().parent
MODEL_PATH = "my_model.keras"          # file saved by model.save(...)
LANDMARKER_PATH = HERE / "face_landmarker.task"
LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
CAMERA_INDEX = 0             # try 1 if you have an external webcam
IMG_SIZE = 145               # same as training
SMOOTH_FRAMES = 10           # rolling average to avoid flickering
ALERT_SECONDS = 2.0          # drowsy continuously this long -> ALERT
# drowsiness score thresholds (0.0 = fully awake, 1.0 = fully drowsy)
LOW_T, HIGH_T = 0.35, 0.65
MESH_COLOR = (255, 255, 255)  # white, same as training
# ----------------------------------------


def ensure_landmarker_file():
    if LANDMARKER_PATH.exists():
        return
    print(f"Downloading {LANDMARKER_PATH.name} ...")
    urllib.request.urlretrieve(LANDMARKER_URL, LANDMARKER_PATH)
    print("Done.")


def load_tessellation():
    """Tessellation edges as an (N, 2) int array of landmark index pairs.

    The Tasks API spells the attribute 'TESSELATION' (one L) in some releases,
    so both spellings are tried.
    """
    conns = vision.FaceLandmarksConnections
    edges = getattr(conns, "FACE_LANDMARKS_TESSELATION", None)
    if edges is None:
        edges = getattr(conns, "FACE_LANDMARKS_TESSELLATION")
    return np.array([(c.start, c.end) for c in edges], dtype=np.int32)


ensure_landmarker_file()
TESSELLATION = load_tessellation()

model = tf.keras.models.load_model(MODEL_PATH)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

landmarker = vision.FaceLandmarker.create_from_options(
    vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(LANDMARKER_PATH)),
        running_mode=vision.RunningMode.IMAGE,   # same idea as static_image_mode=True
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
)


def draw_tessellation(img, landmarks):
    """Draw the white face mesh on img (in place), like the old mp_drawing did."""
    h, w = img.shape[:2]
    pts = np.array([(lm.x, lm.y) for lm in landmarks], dtype=np.float64)
    px = np.empty((len(pts), 2), dtype=np.int32)
    px[:, 0] = np.clip(np.floor(pts[:, 0] * w), 0, w - 1)
    px[:, 1] = np.clip(np.floor(pts[:, 1] * h), 0, h - 1)
    for s, e in TESSELLATION:
        cv2.line(img, tuple(px[s]), tuple(px[e]), MESH_COLOR, 1)


def preprocess_face(face_bgr):
    """Replicates the notebook: draw tessellation on the face crop, resize, scale."""
    crop = np.ascontiguousarray(face_bgr.copy())
    # The notebook fed BGR straight into FaceMesh, so we do too (no color conversion).
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop)
    result = landmarker.detect(mp_image)
    if not result.face_landmarks:
        return None
    draw_tessellation(crop, result.face_landmarks[0])
    resized = cv2.resize(crop, (IMG_SIZE, IMG_SIZE))
    return resized.astype("float32") / 255.0, resized


def level_info(score):
    if score < LOW_T:
        return "AWAKE", (0, 200, 0)
    if score < HIGH_T:
        return "TIRED", (0, 200, 255)
    return "DROWSY", (0, 0, 255)


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam. Try CAMERA_INDEX = 1.")

    history = deque(maxlen=SMOOTH_FRAMES)
    drowsy_since = None
    prev_t = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # mirror view
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        status_text, color, score_smooth = "NO FACE", (150, 150, 150), None

        if len(faces) > 0:
            # use the biggest face only
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            out = preprocess_face(frame[y:y + h, x:x + w])

            if out is not None:
                inp, preview = out
                p_active = float(model.predict(inp[None, ...], verbose=0)[0][0])
                drowsiness = 1.0 - p_active          # Fatigue = 0, Active = 1
                history.append(drowsiness)
                score_smooth = float(np.mean(history))
                status_text, color = level_info(score_smooth)

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                # small preview of what the model actually sees (top-right)
                pv = cv2.resize(preview, (120, 120))
                frame[10:130, frame.shape[1] - 130:frame.shape[1] - 10] = pv

                # sustained drowsiness timer
                if score_smooth >= HIGH_T:
                    drowsy_since = drowsy_since or time.time()
                else:
                    drowsy_since = None
            else:
                status_text = "LANDMARKS FAIL"
        else:
            history.clear()
            drowsy_since = None

        # ---------- HUD ----------
        cv2.putText(frame, f"Status: {status_text}", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        if score_smooth is not None:
            pct = int(score_smooth * 100)
            cv2.putText(frame, f"Drowsiness: {pct}%", (15, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            # bar
            cv2.rectangle(frame, (15, 85), (265, 105), (60, 60, 60), -1)
            cv2.rectangle(frame, (15, 85), (15 + int(250 * score_smooth), 105), color, -1)
            cv2.rectangle(frame, (15, 85), (265, 105), (255, 255, 255), 1)

        if drowsy_since and time.time() - drowsy_since >= ALERT_SECONDS:
            cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), (0, 0, 255), 8)
            cv2.putText(frame, "WAKE UP!", (frame.shape[1] // 2 - 110, frame.shape[0] // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 4)

        now = time.time()
        fps = 1.0 / max(now - prev_t, 1e-6)
        prev_t = now
        cv2.putText(frame, f"FPS: {fps:.1f}", (15, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow("Drowsiness Detection - press q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()


if __name__ == "__main__":
    main()
