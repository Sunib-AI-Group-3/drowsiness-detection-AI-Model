import os

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import threading
import time
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

# =========================================================
# 1. PATHS & MODEL ASSETS (linked directly to based_model/)
# =========================================================

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.environ.get("VIGILAI_MODEL_DIR", str(ROOT_DIR / "based_model"))).resolve()

FACE_MODEL_PATH = MODEL_DIR / "dav_my_model.keras"
EYE_MODEL_PATH = MODEL_DIR / "fif_model_eyes.keras"
CACHE_DIR = MODEL_DIR / "converted_models"

YUNET_MODEL_PATH = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)

LANDMARKER_PATH = MODEL_DIR / "face_landmarker.task"
LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)

FACE_IMG_SIZE = 145
EYE_IMG_SIZE = 224
MESH_COLOR = (255, 255, 255)

# =========================================================
# 2. DROWSINESS & OCCLUSION PARAMETERS (from base model)
# =========================================================

BILATERAL_WARNING = 0.5
BILATERAL_HIGH = 1.0
MICROSLEEP_TIME = 2.5

UNILATERAL_WARNING = 0.6
UNILATERAL_HIGH = 1.5

DROOPY_WARNING = 0.5
DROOPY_HIGH = 1.2

EVENT_WINDOW = 30.0
ABNORMAL_LIMIT = 3

RECOVERY_TIME = 0.3
FACE_LOST_RESET_TIME = 3.0

LOW_DROWSY_T = 0.35
HIGH_DROWSY_T = 0.65

MODEL_TAKEOVER_T = 0.50
MODEL_GAP_T = 0.25

SCORE_WARNING_TIME = 0.5
SCORE_HIGH_TIME = 0.9
MIN_EYE_FACE_RATIO = 0.22
MAX_HEAD_TILT_DEG = 35.0

EYE_MIN_STD_NORMAL = 6.0
EYE_MIN_STD_DARK = 4.5
EYE_MIN_EDGE_NORMAL = 5.0
EYE_MIN_EDGE_DARK = 3.8

STATUS_MAP: Dict[int, Tuple[str, Tuple[int, int, int]]] = {
    0: ("AWAKE", (0, 255, 0)),
    1: ("LOW DROWSINESS", (0, 200, 255)),
    2: ("HIGH DROWSINESS", (0, 100, 255)),
    3: ("SUSPECTED MICROSLEEP", (0, 0, 255)),
}

GAMMA_LUT_1_6 = np.array(
    [((i / 255.0) ** (1.0 / 1.6)) * 255 for i in range(256)], dtype="uint8"
)


def ensure_file(path: Path, url: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print(f"[VigilAI] Downloading {path.name} ...")
        urllib.request.urlretrieve(url, str(path))
        print(f"[VigilAI] Downloaded {path.name}.")


# =========================================================
# 3. UNIVERSAL GPU / CPU BACKEND AUTO-SELECTOR
# =========================================================


def _build_inference_keras_model(
    keras_path: Path, input_shape: Tuple[int, int, int], unwrap_aug_layer: Optional[str] = None
):
    import tensorflow as tf

    with tf.device("/CPU:0"):
        model = tf.keras.models.load_model(str(keras_path), compile=False)
        target_model = model

        if unwrap_aug_layer:
            layer_names = [layer.name for layer in model.layers]
            if unwrap_aug_layer in layer_names:
                aug = model.get_layer(unwrap_aug_layer)
                target_model = tf.keras.Model(
                    inputs=aug.output,
                    outputs=model.output,
                    name=f"{keras_path.stem}_backbone",
                )

        inp = tf.keras.Input(shape=input_shape, dtype=tf.float32)
        out = target_model(inp, training=False)
        return tf.keras.Model(inputs=inp, outputs=out, name=f"{keras_path.stem}_infer")


def _ensure_onnx_models() -> Tuple[Path, Path]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    face_onnx = CACHE_DIR / f"{FACE_MODEL_PATH.stem}.onnx"
    eye_onnx = CACHE_DIR / f"{EYE_MODEL_PATH.stem}.onnx"

    if face_onnx.exists() and eye_onnx.exists():
        return face_onnx, eye_onnx

    import tensorflow as tf

    def export_one(keras_path: Path, out_path: Path, shape, unwrap_layer=None):
        if out_path.exists():
            return
        print(f"[VigilAI] Converting {keras_path.name} -> {out_path.name} for ONNX runtime...")
        inf_model = _build_inference_keras_model(keras_path, shape, unwrap_layer)
        try:
            import tf2onnx

            spec = (tf.TensorSpec((None, *shape), tf.float32, name="input"),)
            tf2onnx.convert.from_keras(
                inf_model, input_signature=spec, opset=13, output_path=str(out_path)
            )
        except ImportError:
            inf_model.export(str(out_path), format="onnx")

    export_one(FACE_MODEL_PATH, face_onnx, (FACE_IMG_SIZE, FACE_IMG_SIZE, 3))
    export_one(
        EYE_MODEL_PATH,
        eye_onnx,
        (EYE_IMG_SIZE, EYE_IMG_SIZE, 3),
        unwrap_aug_layer="sequential_4",
    )
    return face_onnx, eye_onnx


def _ensure_openvino_models() -> Tuple[Path, Path]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    face_xml = CACHE_DIR / f"{FACE_MODEL_PATH.stem}.xml"
    eye_xml = CACHE_DIR / f"{EYE_MODEL_PATH.stem}.xml"

    if face_xml.exists() and eye_xml.exists():
        return face_xml, eye_xml

    import openvino as ov

    def export_one(keras_path: Path, out_xml: Path, shape, unwrap_layer=None):
        if out_xml.exists():
            return
        print(f"[VigilAI] Converting {keras_path.name} -> {out_xml.name} for OpenVINO GPU...")
        inf_model = _build_inference_keras_model(keras_path, shape, unwrap_layer)
        dummy = np.zeros((1, *shape), dtype=np.float32)
        ov_model = ov.convert_model(inf_model, example_input=dummy)
        ov.save_model(ov_model, str(out_xml))

    export_one(FACE_MODEL_PATH, face_xml, (FACE_IMG_SIZE, FACE_IMG_SIZE, 3))
    export_one(
        EYE_MODEL_PATH,
        eye_xml,
        (EYE_IMG_SIZE, EYE_IMG_SIZE, 3),
        unwrap_aug_layer="sequential_4",
    )
    return face_xml, eye_xml


def _try_tf_cuda():
    try:
        import tensorflow as tf
    except ImportError:
        return None

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        return None

    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass

    try:
        face_model = tf.keras.models.load_model(str(FACE_MODEL_PATH), compile=False)
        eye_model = tf.keras.models.load_model(str(EYE_MODEL_PATH), compile=False)

        @tf.function(reduce_retracing=True)
        def tf_face(x):
            return face_model(x, training=False)

        @tf.function(reduce_retracing=True)
        def tf_eyes(x):
            return eye_model(x, training=False)

        _ = tf_face(tf.zeros((1, FACE_IMG_SIZE, FACE_IMG_SIZE, 3), dtype=tf.float32))
        _ = tf_eyes(tf.zeros((2, EYE_IMG_SIZE, EYE_IMG_SIZE, 3), dtype=tf.float32))
    except Exception as e:
        print(f"[WARN] TensorFlow CUDA warm-up failed ({type(e).__name__}: {e}); trying next backend.")
        return None

    def infer_face(batch_np):
        t = tf.convert_to_tensor(batch_np, dtype=tf.float32)
        return tf_face(t).numpy().ravel()

    def infer_eyes(batch_np):
        t = tf.convert_to_tensor(batch_np, dtype=tf.float32)
        return tf_eyes(t).numpy().ravel()

    print(f"[GPU] Using TensorFlow CUDA: {[g.name for g in gpus]}")
    return infer_face, infer_eyes, "GPU: TF-CUDA"


def _try_onnxruntime_gpu():
    try:
        import onnxruntime as ort
    except ImportError:
        return None

    available = ort.get_available_providers()
    gpu_priority = [
        ("CUDAExecutionProvider", "ORT-CUDA"),
        ("DmlExecutionProvider", "ORT-DirectML"),
        ("OpenVINOExecutionProvider", "ORT-OpenVINO"),
        ("ROCMExecutionProvider", "ORT-ROCm"),
        ("CoreMLExecutionProvider", "ORT-CoreML"),
    ]
    chosen = next(((ep, tag) for ep, tag in gpu_priority if ep in available), None)
    if chosen is None:
        return None

    ep_name, tag = chosen
    try:
        face_onnx, eye_onnx = _ensure_onnx_models()
    except Exception as e:
        print(f"[INFO] ONNX export skipped ({e}); trying next backend.")
        return None

    providers = [ep_name, "CPUExecutionProvider"]
    face_sess = ort.InferenceSession(str(face_onnx), providers=providers)
    active_ep = face_sess.get_providers()[0]
    if active_ep == "CPUExecutionProvider":
        return None

    eye_sess = ort.InferenceSession(str(eye_onnx), providers=providers)
    face_in = face_sess.get_inputs()[0].name
    eye_in = eye_sess.get_inputs()[0].name

    _ = face_sess.run(None, {face_in: np.zeros((1, FACE_IMG_SIZE, FACE_IMG_SIZE, 3), dtype=np.float32)})
    _ = eye_sess.run(None, {eye_in: np.zeros((2, EYE_IMG_SIZE, EYE_IMG_SIZE, 3), dtype=np.float32)})

    def infer_face(batch_np):
        return np.asarray(face_sess.run(None, {face_in: batch_np})[0]).ravel()

    def infer_eyes(batch_np):
        return np.asarray(eye_sess.run(None, {eye_in: batch_np})[0]).ravel()

    print(f"[GPU] Using ONNX Runtime provider: {active_ep}")
    return infer_face, infer_eyes, f"GPU: {tag}"


def _try_openvino_gpu():
    try:
        import openvino as ov
    except ImportError:
        return None

    core = ov.Core()
    devices = core.available_devices
    if not any(d.startswith("GPU") for d in devices):
        return None

    try:
        face_xml, eye_xml = _ensure_openvino_models()
    except Exception as e:
        print(f"[INFO] OpenVINO export skipped ({e}); trying next backend.")
        return None

    FACE_BATCH = 1
    EYE_BATCH = 2

    ov_face = core.read_model(str(face_xml))
    ov_face.reshape([FACE_BATCH, FACE_IMG_SIZE, FACE_IMG_SIZE, 3])
    compiled_face = core.compile_model(ov_face, "GPU")
    face_out = compiled_face.output(0)

    ov_eye = core.read_model(str(eye_xml))
    ov_eye.reshape([EYE_BATCH, EYE_IMG_SIZE, EYE_IMG_SIZE, 3])
    compiled_eye = core.compile_model(ov_eye, "GPU")
    eye_out = compiled_eye.output(0)

    _ = compiled_face([np.zeros((FACE_BATCH, FACE_IMG_SIZE, FACE_IMG_SIZE, 3), dtype=np.float32)])
    _ = compiled_eye([np.zeros((EYE_BATCH, EYE_IMG_SIZE, EYE_IMG_SIZE, 3), dtype=np.float32)])

    def infer_face(batch_np):
        preds = []
        for i in range(len(batch_np)):
            res = compiled_face([batch_np[i : i + 1]])
            preds.extend(np.asarray(res[face_out]).ravel().tolist())
        return np.asarray(preds, dtype=np.float32)

    def infer_eyes(batch_np):
        preds = []
        n = len(batch_np)
        for start in range(0, n, EYE_BATCH):
            chunk = batch_np[start : start + EYE_BATCH]
            actual = len(chunk)
            if actual < EYE_BATCH:
                pad = np.zeros((EYE_BATCH - actual, EYE_IMG_SIZE, EYE_IMG_SIZE, 3), dtype=np.float32)
                chunk = np.concatenate([chunk, pad], axis=0)
            res = compiled_eye([chunk])
            preds.extend(np.asarray(res[eye_out]).ravel()[:actual].tolist())
        return np.asarray(preds, dtype=np.float32)

    print("[GPU] Using OpenVINO GPU:", compiled_eye.get_property("EXECUTION_DEVICES"))
    return infer_face, infer_eyes, "GPU: OV-GPU"


def _load_cpu_fallback():
    import tensorflow as tf

    with tf.device("/CPU:0"):
        face_model = tf.keras.models.load_model(str(FACE_MODEL_PATH), compile=False)
        eye_model = tf.keras.models.load_model(str(EYE_MODEL_PATH), compile=False)

        @tf.function(reduce_retracing=True)
        def tf_face(x):
            with tf.device("/CPU:0"):
                return face_model(x, training=False)

        @tf.function(reduce_retracing=True)
        def tf_eyes(x):
            with tf.device("/CPU:0"):
                return eye_model(x, training=False)

        _ = tf_face(tf.zeros((1, FACE_IMG_SIZE, FACE_IMG_SIZE, 3), dtype=tf.float32))
        _ = tf_eyes(tf.zeros((2, EYE_IMG_SIZE, EYE_IMG_SIZE, 3), dtype=tf.float32))

    def infer_face(batch_np):
        with tf.device("/CPU:0"):
            return tf_face(tf.convert_to_tensor(batch_np, dtype=tf.float32)).numpy().ravel()

    def infer_eyes(batch_np):
        with tf.device("/CPU:0"):
            return tf_eyes(tf.convert_to_tensor(batch_np, dtype=tf.float32)).numpy().ravel()

    print("[CPU] Running inference on TensorFlow CPU.")
    return infer_face, infer_eyes, "CPU: TF"


def load_inference_backends():
    if not FACE_MODEL_PATH.exists():
        raise FileNotFoundError(f"Face model not found at {FACE_MODEL_PATH}")
    if not EYE_MODEL_PATH.exists():
        raise FileNotFoundError(f"Eye model not found at {EYE_MODEL_PATH}")

    for loader in (_try_tf_cuda, _try_onnxruntime_gpu, _try_openvino_gpu):
        backend = loader()
        if backend is not None:
            return backend
    return _load_cpu_fallback()


def load_tessellation() -> np.ndarray:
    conns = vision.FaceLandmarksConnections
    edges = getattr(conns, "FACE_LANDMARKS_TESSELATION", None)
    if edges is None:
        edges = getattr(conns, "FACE_LANDMARKS_TESSELLATION")
    return np.array([(c.start, c.end) for c in edges], dtype=np.int32)


# =========================================================
# 4. PER-PERSON DROWSINESS STATE & SESSION TRACKER
# =========================================================


def get_eye_pattern(left_state: str, right_state: str) -> str:
    code_map = {
        "OPEN": "O",
        "DROOPY": "D",
        "CLOSED": "C",
        "NOT_FOUND": "?",
    }
    return f"{code_map.get(left_state, '?')}{code_map.get(right_state, '?')}"


class PersonMonitor:
    def __init__(self, person_id: int, bbox: Tuple[float, float, float, float]):
        self.id = person_id
        self.bbox = bbox
        self.last_seen = time.monotonic()

        self.smooth_preds = [0.5, 0.5]
        self.left_state = "NOT_FOUND"
        self.right_state = "NOT_FOUND"
        self.face_drowsiness: Optional[float] = None
        self.eye_drowsiness: Optional[float] = None
        self.combined_drowsiness = 0.0
        self.has_mesh = False

        self.abnormal_events: deque = deque()
        self.unilateral_start: Optional[float] = None
        self.bilateral_start: Optional[float] = None
        self.droopy_start: Optional[float] = None
        self.score_low_start: Optional[float] = None
        self.score_high_start: Optional[float] = None
        self.recovery_start: Optional[float] = None

        self.unilateral_duration = 0.0
        self.bilateral_duration = 0.0
        self.droopy_duration = 0.0
        self.score_low_duration = 0.0
        self.score_high_duration = 0.0
        self.recovery_duration = 0.0

        self.looking_away = False
        self.eyes_lost = False
        self.active_model = "BOTH"
        self.eye_pattern = "??"
        self.drowsiness_level = 0
        self.drowsiness_status, self.status_color = STATUS_MAP[0]

    def center(self) -> Tuple[float, float]:
        bx, by, bw, bh = self.bbox
        return (bx + bw / 2.0, by + bh / 2.0)

    def area(self) -> float:
        return float(self.bbox[2] * self.bbox[3])

    def update_face_score(self, raw_face_drowsiness: Optional[float]) -> None:
        if raw_face_drowsiness is None:
            self.has_mesh = False
            return
        self.has_mesh = True
        if self.face_drowsiness is None:
            self.face_drowsiness = raw_face_drowsiness
        else:
            self.face_drowsiness = (
                0.30 * raw_face_drowsiness + 0.70 * self.face_drowsiness
            )

    def _update_combined_score(self) -> None:
        eye = self.eye_drowsiness
        face = self.face_drowsiness

        if eye is not None and face is not None:
            if eye >= MODEL_TAKEOVER_T and face < LOW_DROWSY_T:
                self.active_model = "EYE"
                self.combined_drowsiness = eye
            elif face >= MODEL_TAKEOVER_T and eye < LOW_DROWSY_T:
                self.active_model = "FACE"
                self.combined_drowsiness = face
            elif abs(eye - face) >= MODEL_GAP_T and max(eye, face) >= LOW_DROWSY_T:
                if eye > face:
                    self.active_model = "EYE"
                    self.combined_drowsiness = eye
                else:
                    self.active_model = "FACE"
                    self.combined_drowsiness = face
            else:
                self.active_model = "BOTH"
                self.combined_drowsiness = 0.55 * eye + 0.45 * face
        elif eye is not None:
            self.active_model = "EYE"
            self.combined_drowsiness = eye
        elif face is not None:
            self.active_model = "FACE"
            self.combined_drowsiness = face
        else:
            self.active_model = "NONE"
            self.combined_drowsiness = 0.0

    def _reset_score_timers(self) -> None:
        self.score_low_start = None
        self.score_high_start = None
        self.score_low_duration = 0.0
        self.score_high_duration = 0.0

    def _pause_for_looking_away(self) -> None:
        self.looking_away = True
        self.unilateral_start = None
        self.bilateral_start = None
        self.droopy_start = None
        self.recovery_start = None
        self._reset_score_timers()
        self.unilateral_duration = 0.0
        self.bilateral_duration = 0.0
        self.droopy_duration = 0.0
        self.recovery_duration = 0.0
        self.drowsiness_status, self.status_color = STATUS_MAP[self.drowsiness_level]

    def update(
        self,
        left_state: str,
        right_state: str,
        eye_valid: List[bool],
        looking_away: bool = False,
    ) -> None:
        now = time.monotonic()
        self.last_seen = now
        self.eyes_lost = False
        self.left_state = left_state
        self.right_state = right_state
        self.eye_pattern = get_eye_pattern(left_state, right_state)

        if looking_away:
            self._pause_for_looking_away()
            return

        self.looking_away = False

        valid_eye_drowsy = [
            1.0 - self.smooth_preds[i] for i in range(2) if eye_valid[i]
        ]
        if valid_eye_drowsy:
            self.eye_drowsiness = float(np.mean(valid_eye_drowsy))
        else:
            self.eye_drowsiness = None

        self._update_combined_score()

        if left_state == "NOT_FOUND" or right_state == "NOT_FOUND":
            self.recovery_start = None
            self.recovery_duration = 0.0
            self._reset_score_timers()
            self.drowsiness_status, self.status_color = STATUS_MAP[
                self.drowsiness_level
            ]
            return

        left_closed = left_state == "CLOSED"
        right_closed = right_state == "CLOSED"
        left_droopy = left_state == "DROOPY"
        right_droopy = right_state == "DROOPY"

        is_bilateral = left_closed and right_closed
        is_unilateral = left_closed != right_closed
        is_droopy = (
            (left_droopy or right_droopy) and not left_closed and not right_closed
        )
        both_fully_open = (left_state == "OPEN") and (right_state == "OPEN")

        if is_bilateral:
            if self.bilateral_start is None:
                self.bilateral_start = now
            self.bilateral_duration = now - self.bilateral_start
        else:
            self.bilateral_start = None
            self.bilateral_duration = 0.0

        if is_unilateral:
            if self.unilateral_start is None:
                self.unilateral_start = now
            self.unilateral_duration = now - self.unilateral_start
        else:
            if self.unilateral_start is not None:
                if (now - self.unilateral_start) >= UNILATERAL_WARNING:
                    self.abnormal_events.append(now)
            self.unilateral_start = None
            self.unilateral_duration = 0.0

        if is_droopy:
            if self.droopy_start is None:
                self.droopy_start = now
            self.droopy_duration = now - self.droopy_start
        else:
            if self.droopy_start is not None:
                if (now - self.droopy_start) >= DROOPY_WARNING:
                    self.abnormal_events.append(now)
            self.droopy_start = None
            self.droopy_duration = 0.0

        while self.abnormal_events and now - self.abnormal_events[0] > EVENT_WINDOW:
            self.abnormal_events.popleft()

        event_count = len(self.abnormal_events)

        if self.combined_drowsiness >= HIGH_DROWSY_T:
            if self.score_high_start is None:
                self.score_high_start = now
            self.score_high_duration = now - self.score_high_start
        else:
            self.score_high_start = None
            self.score_high_duration = 0.0

        if self.combined_drowsiness >= LOW_DROWSY_T:
            if self.score_low_start is None:
                self.score_low_start = now
            self.score_low_duration = now - self.score_low_start
        else:
            self.score_low_start = None
            self.score_low_duration = 0.0

        new_level = 0
        if self.bilateral_duration >= MICROSLEEP_TIME:
            new_level = 3
        elif (
            self.bilateral_duration >= BILATERAL_HIGH
            or self.unilateral_duration >= UNILATERAL_HIGH
            or self.droopy_duration >= DROOPY_HIGH
            or self.score_high_duration >= SCORE_HIGH_TIME
        ):
            new_level = 2
        elif (
            self.bilateral_duration >= BILATERAL_WARNING
            or self.unilateral_duration >= UNILATERAL_WARNING
            or self.droopy_duration >= DROOPY_WARNING
            or event_count >= ABNORMAL_LIMIT
            or self.score_low_duration >= SCORE_WARNING_TIME
        ):
            new_level = 1

        if both_fully_open and self.combined_drowsiness < LOW_DROWSY_T:
            if self.recovery_start is None:
                self.recovery_start = now
            self.recovery_duration = now - self.recovery_start

            if self.recovery_duration >= RECOVERY_TIME:
                self.drowsiness_level = 0
                self.abnormal_events.clear()
                self.unilateral_start = None
                self.bilateral_start = None
                self.droopy_start = None
                self._reset_score_timers()
                self.unilateral_duration = 0.0
                self.bilateral_duration = 0.0
                self.droopy_duration = 0.0
        else:
            self.recovery_start = None
            self.recovery_duration = 0.0
            if new_level > self.drowsiness_level:
                self.drowsiness_level = new_level

        self.drowsiness_status, self.status_color = STATUS_MAP[self.drowsiness_level]

    def mark_eyes_lost(self, looking_away: bool = False) -> None:
        now = time.monotonic()
        self.last_seen = now
        self.eyes_lost = True
        self.left_state = "NOT_FOUND"
        self.right_state = "NOT_FOUND"
        if looking_away:
            self.eye_pattern = "??"
            self._pause_for_looking_away()
            return

        self.looking_away = False
        self.unilateral_start = None
        self.bilateral_start = None
        self.droopy_start = None
        self.recovery_start = None
        self._reset_score_timers()
        self.unilateral_duration = 0.0
        self.bilateral_duration = 0.0
        self.droopy_duration = 0.0
        self.recovery_duration = 0.0
        self.eye_pattern = "??"
        self.eye_drowsiness = None
        self._update_combined_score()

        self.drowsiness_status = "EYES NOT DETECTED"
        self.status_color = (180, 180, 180)

    def ui_status(self) -> str:
        if self.looking_away:
            return "LOOKING AWAY"
        return STATUS_MAP.get(self.drowsiness_level, STATUS_MAP[0])[0]

    def ui_failsafe(self) -> Tuple[str, float]:
        if self.looking_away:
            return "PAUSED (LOOKING AWAY)", 0.0
        if self.recovery_start is not None and self.drowsiness_level > 0:
            prog = min(100.0, (self.recovery_duration / RECOVERY_TIME) * 100.0)
            return "FILTERING (TIMER)", prog
        if 0.0 < self.score_high_duration < SCORE_HIGH_TIME:
            prog = min(100.0, (self.score_high_duration / SCORE_HIGH_TIME) * 100.0)
            return "FILTERING (TIMER)", prog
        if 0.0 < self.score_low_duration < SCORE_WARNING_TIME:
            prog = min(100.0, (self.score_low_duration / SCORE_WARNING_TIME) * 100.0)
            return "FILTERING (TIMER)", prog
        if self.eye_drowsiness is None or self.face_drowsiness is None:
            return "BLOCKED (1-MODEL)", 0.0
        return "ACTIVE (NORMAL)", 0.0


class TrackerSession:
    """Isolated per-client state machine for multi-person drowsiness tracking."""

    def __init__(self) -> None:
        self.tracked_persons: Dict[int, PersonMonitor] = {}
        self.next_person_id = 1
        self.last_orient = 0
        self.frame_counter = 0
        self.prev_time = time.monotonic()
        self.fps_ema = 16.0

    def reset(self) -> None:
        self.tracked_persons.clear()
        self.next_person_id = 1
        self.last_orient = 0
        self.frame_counter = 0
        self.prev_time = time.monotonic()

    def match_detections(
        self, detections: List[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float, float, float]]]
    ) -> List[Tuple[PersonMonitor, Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float, float, float]]]]:
        now = time.monotonic()

        expired_ids = [
            pid
            for pid, p in self.tracked_persons.items()
            if (now - p.last_seen) >= FACE_LOST_RESET_TIME
        ]
        for pid in expired_ids:
            del self.tracked_persons[pid]

        matched_pairs = []
        unmatched_dets = list(range(len(detections)))
        available_tracks = set(self.tracked_persons.keys())

        candidates = []
        for det_idx, (p1, p2, bbox) in enumerate(detections):
            bx, by, bw, bh = bbox
            dcx, dcy = bx + bw / 2.0, by + bh / 2.0
            max_dist = max(bw, bh) * 0.9

            for pid in available_tracks:
                tcx, tcy = self.tracked_persons[pid].center()
                dist = float(np.hypot(dcx - tcx, dcy - tcy))
                if dist <= max_dist:
                    candidates.append((dist, det_idx, pid))

        candidates.sort(key=lambda x: x[0])

        used_dets = set()
        used_tracks = set()
        for _, det_idx, pid in candidates:
            if det_idx not in used_dets and pid not in used_tracks:
                used_dets.add(det_idx)
                used_tracks.add(pid)
                person = self.tracked_persons[pid]
                person.bbox = detections[det_idx][2]
                matched_pairs.append((person, detections[det_idx]))

        for det_idx in unmatched_dets:
            if det_idx not in used_dets:
                bbox = detections[det_idx][2]
                person = PersonMonitor(self.next_person_id, bbox)
                self.tracked_persons[self.next_person_id] = person
                self.next_person_id += 1
                matched_pairs.append((person, detections[det_idx]))

        return matched_pairs


# =========================================================
# 5. UNIFIED ENGINE SINGLETON
# =========================================================


class DrowsinessInferenceEngine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.ready = False
        self.backend_label = "LOADING"
        self.infer_face = None
        self.infer_eyes = None
        self.detector = None
        self.landmarker = None
        self.tessellation = None

    def initialize(self) -> None:
        with self._lock:
            if self.ready:
                return
            ensure_file(YUNET_MODEL_PATH, YUNET_URL)
            ensure_file(LANDMARKER_PATH, LANDMARKER_URL)

            self.infer_face, self.infer_eyes, self.backend_label = load_inference_backends()

            self.detector = cv2.FaceDetectorYN.create(
                model=str(YUNET_MODEL_PATH),
                config="",
                input_size=(640, 480),
                score_threshold=0.75,
                nms_threshold=0.3,
                top_k=10,
            )

            self.tessellation = load_tessellation()
            self.landmarker = vision.FaceLandmarker.create_from_options(
                vision.FaceLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(LANDMARKER_PATH)),
                    running_mode=vision.RunningMode.IMAGE,
                    num_faces=1,
                    min_face_detection_confidence=0.3,
                    min_face_presence_confidence=0.3,
                    min_tracking_confidence=0.3,
                    output_face_blendshapes=False,
                    output_facial_transformation_matrixes=False,
                )
            )
            self.ready = True
            print(f"[VigilAI] Engine initialized successfully ({self.backend_label}).")

    def close(self) -> None:
        with self._lock:
            if self.landmarker is not None:
                try:
                    self.landmarker.close()
                except Exception:
                    pass
                self.landmarker = None
            self.ready = False

    def _detect_faces_fast(
        self, frame: np.ndarray, preferred_orient: int, check_all_orients: bool = False
    ):
        h, w, _ = frame.shape
        if check_all_orients:
            order = [preferred_orient] + [o for o in [0, 1, 2] if o != preferred_orient]
        else:
            order = [preferred_orient] if preferred_orient == 0 else [preferred_orient, 0]

        for orient in order:
            results = []
            if orient == 0:
                self.detector.setInputSize((w, h))
                _, faces = self.detector.detect(frame)
                if faces is not None and len(faces) > 0:
                    for f in faces:
                        bbox = (float(f[0]), float(f[1]), float(f[2]), float(f[3]))
                        p1 = (float(f[4]), float(f[5]))
                        p2 = (float(f[6]), float(f[7]))
                        results.append((p1, p2, bbox))
                    return orient, results

            elif orient == 1:
                img_test = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
                self.detector.setInputSize((h, w))
                _, faces = self.detector.detect(img_test)
                if faces is not None and len(faces) > 0:
                    for f in faces:
                        rx, ry, rw, rh = f[0], f[1], f[2], f[3]
                        bbox = (float(ry), float(h - 1 - (rx + rw)), float(rh), float(rw))
                        p1 = (float(f[5]), float(h - 1 - f[4]))
                        p2 = (float(f[7]), float(h - 1 - f[6]))
                        results.append((p1, p2, bbox))
                    return orient, results

            elif orient == 2:
                img_test = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
                self.detector.setInputSize((h, w))
                _, faces = self.detector.detect(img_test)
                if faces is not None and len(faces) > 0:
                    for f in faces:
                        rx, ry, rw, rh = f[0], f[1], f[2], f[3]
                        bbox = (float(w - 1 - (ry + rh)), float(rx), float(rh), float(rw))
                        p1 = (float(w - 1 - f[5]), float(f[4]))
                        p2 = (float(w - 1 - f[7]), float(f[6]))
                        results.append((p1, p2, bbox))
                    return orient, results

        return 0, []

    def _draw_tessellation(self, img: np.ndarray, landmarks) -> None:
        h, w = img.shape[:2]
        pts = np.array([(lm.x, lm.y) for lm in landmarks], dtype=np.float64)
        px = np.empty((len(pts), 2), dtype=np.int32)
        px[:, 0] = np.clip(np.floor(pts[:, 0] * w), 0, w - 1)
        px[:, 1] = np.clip(np.floor(pts[:, 1] * h), 0, h - 1)
        for s, e in self.tessellation:
            cv2.line(img, tuple(px[s]), tuple(px[e]), MESH_COLOR, 1)

    def _preprocess_face(self, frame: np.ndarray, bbox: Tuple[float, float, float, float]):
        fh, fw = frame.shape[:2]
        bx, by, bw, bh = bbox
        x1, y1 = max(int(bx), 0), max(int(by), 0)
        x2, y2 = min(int(bx + bw), fw), min(int(by + bh), fh)
        if x2 - x1 <= 10 or y2 - y1 <= 10:
            return None

        crop = np.ascontiguousarray(frame[y1:y2, x1:x2].copy())
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop)
        result = self.landmarker.detect(mp_image)
        if not result.face_landmarks:
            return None

        self._draw_tessellation(crop, result.face_landmarks[0])
        resized = cv2.resize(crop, (FACE_IMG_SIZE, FACE_IMG_SIZE))
        return resized.astype(np.float32) / 255.0

    @staticmethod
    def _validate_and_extract_eye(
        frame: np.ndarray,
        center: Tuple[float, float],
        angle: float,
        crop_size: int,
        bbox: Tuple[float, float, float, float],
        eye_dist: float,
        is_dark: bool,
    ) -> Tuple[bool, Optional[np.ndarray]]:
        h, w = frame.shape[:2]
        ex, ey = center
        bx, by, bw, bh = bbox
        half = crop_size / 2.0

        if ex - half * 0.5 < 0 or ex + half * 0.5 >= w:
            return False, None
        if ey - half * 0.5 < 0 or ey + half * 0.5 >= h:
            return False, None

        margin_x = bw * 0.1
        margin_y = bh * 0.1
        if not (bx - margin_x <= ex <= bx + bw + margin_x):
            return False, None
        if not (by - margin_y <= ey <= by + bh + margin_y):
            return False, None

        face_ref = max(bw, bh)
        if face_ref > 0 and not (0.22 <= (eye_dist / face_ref) <= 0.75):
            return False, None

        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        M[0, 2] += (crop_size / 2.0) - center[0]
        M[1, 2] += (crop_size / 2.0) - center[1]

        aligned = cv2.warpAffine(
            frame,
            M,
            (crop_size, crop_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

        gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        pad = int(crop_size * 0.2)
        roi = gray[pad : crop_size - pad, pad : crop_size - pad] if crop_size > 10 else gray

        std_val = float(np.std(roi))
        sobel_y = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
        edge_y = float(np.mean(np.abs(sobel_y)))

        min_std = EYE_MIN_STD_DARK if is_dark else EYE_MIN_STD_NORMAL
        min_edge = EYE_MIN_EDGE_DARK if is_dark else EYE_MIN_EDGE_NORMAL

        if std_val < min_std or edge_y < min_edge:
            return False, None

        if is_dark:
            aligned = cv2.GaussianBlur(aligned, (3, 3), 0)

        rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB)
        crop_224 = cv2.resize(rgb, (EYE_IMG_SIZE, EYE_IMG_SIZE)).astype(np.float32)
        return True, crop_224

    @staticmethod
    def _draw_head_popup(frame: np.ndarray, person: PersonMonitor) -> np.ndarray:
        fh, fw = frame.shape[:2]
        bx, by, bw, bh = [int(v) for v in person.bbox]

        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), person.status_color, 2)

        pop_w = 265
        pop_h = 110
        margin = 10

        pop_x = int(bx + (bw - pop_w) / 2)
        pop_y = by - pop_h - margin

        pop_x = max(8, min(fw - pop_w - 8, pop_x))
        if pop_y < 8:
            pop_y = max(8, by + 6)

        if pop_y + pop_h <= fh and pop_x + pop_w <= fw:
            roi = frame[pop_y : pop_y + pop_h, pop_x : pop_x + pop_w]
            bg = np.full_like(roi, (20, 20, 20), dtype=np.uint8)
            frame[pop_y : pop_y + pop_h, pop_x : pop_x + pop_w] = cv2.addWeighted(
                bg, 0.82, roi, 0.18, 0
            )

        cv2.rectangle(
            frame,
            (pop_x, pop_y),
            (pop_x + pop_w, pop_y + pop_h),
            person.status_color,
            2,
        )

        drowsy_pct = int(round(person.combined_drowsiness * 100))
        cv2.putText(
            frame,
            f"P{person.id}: {person.drowsiness_status} ({drowsy_pct}%)",
            (pop_x + 8, pop_y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            person.status_color,
            2,
        )

        ep_count = len(person.abnormal_events)
        cv2.putText(
            frame,
            f"Eye: {person.eye_pattern} | Ep:{ep_count} | Use:{person.active_model}",
            (pop_x + 8, pop_y + 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (235, 235, 235),
            1,
        )

        cv2.putText(
            frame,
            f"Bi:{person.bilateral_duration:.1f}s Uni:{person.unilateral_duration:.1f}s Drp:{person.droopy_duration:.1f}s",
            (pop_x + 8, pop_y + 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (200, 200, 200),
            1,
        )

        face_str = (
            f"{int(round(person.face_drowsiness * 100))}%"
            if person.face_drowsiness is not None
            else "--"
        )
        eye_str = (
            f"{int(round(person.eye_drowsiness * 100))}%"
            if person.eye_drowsiness is not None
            else "--"
        )
        if person.recovery_start is not None and person.drowsiness_level > 0:
            bottom_text = f"Recovery: {person.recovery_duration:.2f}/{RECOVERY_TIME:.1f}s | F:{face_str} E:{eye_str}"
            bottom_color = (150, 255, 150)
        else:
            bottom_text = f"Lvl:{person.drowsiness_level}/3 | Face:{face_str} Eye:{eye_str}"
            bottom_color = (170, 170, 170)

        cv2.putText(
            frame,
            bottom_text,
            (pop_x + 8, pop_y + 82),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.37,
            bottom_color,
            1,
        )

        if person.looking_away:
            fs_text = "PAUSED (MISALIGNED)"
            fs_color = (200, 200, 0)
        elif (
            0.0 < person.score_low_duration < SCORE_WARNING_TIME
            or 0.0 < person.score_high_duration < SCORE_HIGH_TIME
        ):
            fs_text = "FILTERING (BLINK)"
            fs_color = (0, 200, 255)
        else:
            fs_text = "ACTIVE (NORMAL)"
            fs_color = (0, 220, 0)

        cv2.putText(
            frame,
            fs_text,
            (pop_x + 8, pop_y + 101),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.37,
            fs_color,
            1,
        )

        return frame

    def process_frame(
        self,
        raw_frame: np.ndarray,
        session: TrackerSession,
        mirror: bool = True,
        annotate: bool = False,
    ) -> Tuple[Dict[str, Any], Optional[np.ndarray]]:
        if not self.ready:
            self.initialize()

        t_start = time.monotonic()
        session.frame_counter += 1

        frame = cv2.flip(raw_frame, 1) if mirror else raw_frame
        fh, fw = frame.shape[:2]

        # A. Brightness check & gamma boost
        gray_small = cv2.cvtColor(frame[::4, ::4], cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray_small))
        is_dark = brightness < 85.0

        if is_dark:
            proc_frame = cv2.LUT(frame, GAMMA_LUT_1_6)
            open_threshold = 0.60
            closed_threshold = 0.25
        else:
            proc_frame = frame.copy() if annotate else frame
            open_threshold = 0.80
            closed_threshold = 0.40

        check_all = session.frame_counter % 8 == 0

        with self._lock:
            session.last_orient, detections = self._detect_faces_fast(
                proc_frame, session.last_orient, check_all_orients=check_all
            )
            matched_pairs = session.match_detections(detections)

            all_eye_crops = []
            eye_meta = []
            all_face_crops = []
            face_meta = []
            person_info = []

            for p_idx, (person, (p1, p2, bbox)) in enumerate(matched_pairs):
                dy = p2[1] - p1[1]
                dx = p2[0] - p1[0]
                angle = float(np.degrees(np.arctan2(dy, dx)))
                eye_dist = float(np.linalg.norm(np.array(p2) - np.array(p1)))
                crop_size = max(32, int(eye_dist * 0.65))
                bw = bbox[2]
                eye_face_ratio = (eye_dist / bw) if bw > 0 else 0.0
                looking_away = (abs(angle) > MAX_HEAD_TILT_DEG) or (
                    eye_face_ratio < MIN_EYE_FACE_RATIO
                )

                centers = [p1, p2]
                eye_valid = [False, False]
                preds: List[Optional[float]] = [None, None]

                for e_idx, center in enumerate(centers):
                    valid, crop_224 = self._validate_and_extract_eye(
                        proc_frame, center, angle, crop_size, bbox, eye_dist, is_dark
                    )
                    eye_valid[e_idx] = valid
                    if valid and crop_224 is not None:
                        all_eye_crops.append(crop_224)
                        eye_meta.append((p_idx, e_idx))

                face_crop = self._preprocess_face(proc_frame, bbox)
                if face_crop is not None:
                    all_face_crops.append(face_crop)
                    face_meta.append(p_idx)

                person_info.append(
                    {
                        "person": person,
                        "centers": centers,
                        "eye_valid": eye_valid,
                        "crop_size": crop_size,
                        "angle": angle,
                        "looking_away": looking_away,
                        "preds": preds,
                        "face_drowsiness": None,
                    }
                )

            if all_eye_crops:
                eye_batch = np.stack(all_eye_crops, axis=0).astype(np.float32)
                raw_eye_preds = self.infer_eyes(eye_batch)
                for (p_idx, e_idx), raw_pred in zip(eye_meta, raw_eye_preds):
                    person_info[p_idx]["preds"][e_idx] = float(raw_pred)

            if all_face_crops:
                face_batch = np.stack(all_face_crops, axis=0).astype(np.float32)
                raw_face_preds = self.infer_face(face_batch)
                for p_idx, p_active in zip(face_meta, raw_face_preds):
                    person_info[p_idx]["face_drowsiness"] = 1.0 - float(p_active)

        # E. Update person state & optional OpenCV HUD annotation
        faces_payload = []
        primary_info = None
        primary_area = -1.0

        for info in person_info:
            person: PersonMonitor = info["person"]
            centers = info["centers"]
            eye_valid = info["eye_valid"]
            crop_size = info["crop_size"]
            angle = info["angle"]
            preds = info["preds"]
            half = crop_size // 2

            person.update_face_score(info["face_drowsiness"])

            eye_pcts = [50, 50]
            if not eye_valid[0] and not eye_valid[1]:
                person.mark_eyes_lost(looking_away=info["looking_away"])
                if annotate:
                    for ex, ey in centers:
                        box_pts = cv2.boxPoints(
                            ((ex, ey), (crop_size, crop_size), angle)
                        ).astype(int)
                        cv2.drawContours(proc_frame, [box_pts], 0, (0, 215, 255), 2)
                        cv2.putText(
                            proc_frame,
                            "NOT FOUND",
                            (int(ex - half), int(ey - half - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.40,
                            (0, 215, 255),
                            1,
                        )
            else:
                eye_states = []
                for i, ((ex, ey), valid, raw_pred) in enumerate(
                    zip(centers, eye_valid, preds)
                ):
                    if not valid or raw_pred is None:
                        person.smooth_preds[i] = 0.5
                        state = "NOT_FOUND"
                        label = "NOT FOUND"
                        color = (0, 215, 255)
                        eye_pcts[i] = 0
                    else:
                        person.smooth_preds[i] = (
                            0.80 * raw_pred + 0.20 * person.smooth_preds[i]
                        )
                        pred = person.smooth_preds[i]

                        if pred >= open_threshold:
                            state = "OPEN"
                            pct_val = int(round(pred * 100))
                            label = f"OPEN {pct_val}%"
                            color = (0, 255, 0)
                        elif pred <= closed_threshold:
                            state = "CLOSED"
                            pct_val = int(round((1.0 - pred) * 100))
                            label = f"CLOSED {pct_val}%"
                            color = (0, 0, 255)
                        else:
                            state = "DROOPY"
                            pct_val = int(round(pred * 100))
                            label = f"DROOPY {pct_val}%"
                            color = (0, 165, 255)
                        eye_pcts[i] = pct_val

                    eye_states.append(state)

                    if annotate:
                        box_pts = cv2.boxPoints(
                            ((ex, ey), (crop_size, crop_size), angle)
                        ).astype(int)
                        cv2.drawContours(proc_frame, [box_pts], 0, color, 2)
                        cv2.putText(
                            proc_frame,
                            label,
                            (int(ex - half), int(ey - half - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.40,
                            color,
                            1,
                        )

                person.update(
                    eye_states[0],
                    eye_states[1],
                    eye_valid,
                    looking_away=info["looking_away"],
                )

            if annotate:
                proc_frame = self._draw_head_popup(proc_frame, person)

            bx, by, bw, bh = person.bbox
            failsafe_label, rec_prog = person.ui_failsafe()
            p_area = person.area()
            person_dict = {
                "id": person.id,
                "status": person.ui_status(),
                "rawStatus": person.drowsiness_status,
                "combinedScore": round(person.combined_drowsiness * 100.0, 1),
                "eyeScore": round((person.eye_drowsiness or 0.0) * 100.0, 1),
                "faceScore": round((person.face_drowsiness or 0.0) * 100.0, 1),
                "eyeAvailable": person.eye_drowsiness is not None,
                "faceAvailable": person.face_drowsiness is not None,
                "activeModel": person.active_model,
                "eyePattern": person.eye_pattern,
                "leftEye": person.left_state,
                "leftEyePct": eye_pcts[0],
                "rightEye": person.right_state,
                "rightEyePct": eye_pcts[1],
                "bilateralTimer": round(person.bilateral_duration, 2),
                "unilateralTimer": round(person.unilateral_duration, 2),
                "droopyTimer": round(person.droopy_duration, 2),
                "episodes": len(person.abnormal_events),
                "failsafe": failsafe_label,
                "recoveryProgress": round(rec_prog, 1),
                "hasMesh": person.has_mesh,
                "bbox": {
                    "x": round(max(0.0, min(1.0, bx / fw)), 4),
                    "y": round(max(0.0, min(1.0, by / fh)), 4),
                    "w": round(max(0.0, min(1.0, bw / fw)), 4),
                    "h": round(max(0.0, min(1.0, bh / fh)), 4),
                },
                "leftEyePos": {
                    "x": round(max(0.0, min(1.0, centers[0][0] / fw)), 4),
                    "y": round(max(0.0, min(1.0, centers[0][1] / fh)), 4),
                },
                "rightEyePos": {
                    "x": round(max(0.0, min(1.0, centers[1][0] / fw)), 4),
                    "y": round(max(0.0, min(1.0, centers[1][1] / fh)), 4),
                },
                "eyeBox": {
                    "w": round(crop_size / fw, 4),
                    "h": round(crop_size / fh, 4),
                    "angle": round(angle, 2),
                },
            }
            faces_payload.append(person_dict)
            if p_area > primary_area:
                primary_area = p_area
                primary_info = person_dict

        # F. FPS computation
        now = time.monotonic()
        dt = max(now - session.prev_time, 1e-4)
        session.prev_time = now
        inst_fps = min(60.0, 1.0 / dt)
        session.fps_ema = 0.25 * inst_fps + 0.75 * session.fps_ema
        latency_ms = round((now - t_start) * 1000.0, 1)

        if annotate:
            mode_text = "DARK" if is_dark else "NORMAL"
            cv2.putText(
                proc_frame,
                f"FPS: {session.fps_ema:.1f} | {mode_text} | Faces: {len(faces_payload)} | {self.backend_label}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 0),
                2,
            )

        if primary_info is not None:
            telemetry = {
                **primary_info,
                "fps": round(session.fps_ema, 1),
                "latencyMs": latency_ms,
                "faces": len(faces_payload),
                "darkMode": is_dark,
                "brightness": round(brightness, 1),
                "backend": self.backend_label,
                "allFaces": faces_payload,
            }
        else:
            telemetry = {
                "id": 0,
                "status": "AWAKE",
                "rawStatus": "NO FACE DETECTED",
                "combinedScore": 0.0,
                "eyeScore": 0.0,
                "faceScore": 0.0,
                "eyeAvailable": False,
                "faceAvailable": False,
                "activeModel": "NONE",
                "eyePattern": "--",
                "leftEye": "NOT_FOUND",
                "leftEyePct": 0,
                "rightEye": "NOT_FOUND",
                "rightEyePct": 0,
                "bilateralTimer": 0.0,
                "unilateralTimer": 0.0,
                "droopyTimer": 0.0,
                "episodes": 0,
                "failsafe": "ACTIVE (NORMAL)",
                "recoveryProgress": 0.0,
                "hasMesh": False,
                "bbox": None,
                "leftEyePos": None,
                "rightEyePos": None,
                "eyeBox": None,
                "fps": round(session.fps_ema, 1),
                "latencyMs": latency_ms,
                "faces": 0,
                "darkMode": is_dark,
                "brightness": round(brightness, 1),
                "backend": self.backend_label,
                "allFaces": [],
            }

        return telemetry, (proc_frame if annotate else None)


engine = DrowsinessInferenceEngine()
