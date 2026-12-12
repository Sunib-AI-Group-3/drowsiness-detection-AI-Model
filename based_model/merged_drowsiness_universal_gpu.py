import os

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import time
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision


# =========================================================
# 1. PATHS & MODEL ASSETS
# =========================================================

HERE = Path(__file__).resolve().parent
FACE_MODEL_PATH = HERE / "dav_my_model.keras"
EYE_MODEL_PATH = HERE / "fif_model_eyes.keras"
CACHE_DIR = HERE / "converted_models"

YUNET_MODEL_PATH = HERE / "face_detection_yunet_2023mar.onnx"
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)

LANDMARKER_PATH = HERE / "face_landmarker.task"
LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)

FACE_IMG_SIZE = 145
EYE_IMG_SIZE = 224
MESH_COLOR = (255, 255, 255)


def ensure_file(path: Path, url: str):
    if not path.exists():
        print(f"Downloading {path.name} ...")
        urllib.request.urlretrieve(url, str(path))
        print(f"Downloaded {path.name}.")


ensure_file(YUNET_MODEL_PATH, YUNET_URL)
ensure_file(LANDMARKER_PATH, LANDMARKER_URL)


# =========================================================
# 2. UNIVERSAL GPU BACKEND AUTO-SELECTOR
# =========================================================
# Priority order:
#   1. TensorFlow CUDA GPU   (NVIDIA on Linux with CUDA/cuDNN or tensorflow[and-cuda])
#   2. ONNX Runtime GPU      (CUDA / DirectML for Windows ANY GPU / OpenVINO / ROCm / CoreML)
#   3. Native OpenVINO GPU   (Intel integrated UHD/Iris/Arc on Linux & Windows)
#   4. CPU fallback          (ONNX Runtime / OpenVINO / TensorFlow CPU)


def _build_inference_keras_model(keras_path: Path, input_shape, unwrap_aug_layer=None):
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


def _ensure_onnx_models():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    face_onnx = CACHE_DIR / f"{FACE_MODEL_PATH.stem}.onnx"
    eye_onnx = CACHE_DIR / f"{EYE_MODEL_PATH.stem}.onnx"

    if face_onnx.exists() and eye_onnx.exists():
        return face_onnx, eye_onnx

    import tensorflow as tf

    def export_one(keras_path: Path, out_path: Path, shape, unwrap_layer=None):
        if out_path.exists():
            return
        print(f"Converting {keras_path.name} -> {out_path.name} for GPU runtime...")
        inf_model = _build_inference_keras_model(keras_path, shape, unwrap_layer)
        try:
            import tf2onnx

            spec = (tf.TensorSpec((None, *shape), tf.float32, name="input"),)
            tf2onnx.convert.from_keras(
                inf_model, input_signature=spec, opset=13, output_path=str(out_path)
            )
        except ImportError:
            # Keras 3 built-in ONNX export fallback
            inf_model.export(str(out_path), format="onnx")

    export_one(FACE_MODEL_PATH, face_onnx, (FACE_IMG_SIZE, FACE_IMG_SIZE, 3))
    export_one(
        EYE_MODEL_PATH,
        eye_onnx,
        (EYE_IMG_SIZE, EYE_IMG_SIZE, 3),
        unwrap_aug_layer="sequential_4",
    )
    return face_onnx, eye_onnx


def _ensure_openvino_models():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    face_xml = CACHE_DIR / f"{FACE_MODEL_PATH.stem}.xml"
    eye_xml = CACHE_DIR / f"{EYE_MODEL_PATH.stem}.xml"

    if face_xml.exists() and eye_xml.exists():
        return face_xml, eye_xml

    import openvino as ov

    def export_one(keras_path: Path, out_xml: Path, shape, unwrap_layer=None):
        if out_xml.exists():
            return
        print(f"Converting {keras_path.name} -> {out_xml.name} for OpenVINO GPU...")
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

    # Warm-up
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

    # Fixed batch shapes prevent Intel iGPU/Arc kernel recompilation stalls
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

    # Warm-up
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

    print(
        "[CPU] No GPU backend active; running on CPU.\n"
        "      - NVIDIA on Linux: pip install \"tensorflow[and-cuda]\" (or onnxruntime-gpu + tf2onnx)\n"
        "      - Windows (NVIDIA/Intel/AMD/Integrated): pip install onnxruntime-directml tf2onnx\n"
        "      - Intel GPU (Linux/Windows): pip install openvino"
    )
    return infer_face, infer_eyes, "CPU"


def load_inference_backends():
    for loader in (_try_tf_cuda, _try_onnxruntime_gpu, _try_openvino_gpu):
        backend = loader()
        if backend is not None:
            return backend
    return _load_cpu_fallback()


infer_face, infer_eyes, BACKEND_LABEL = load_inference_backends()

detector = cv2.FaceDetectorYN.create(
    model=str(YUNET_MODEL_PATH),
    config="",
    input_size=(640, 480),
    score_threshold=0.75,
    nms_threshold=0.3,
    top_k=10,
)


def load_tessellation():
    conns = vision.FaceLandmarksConnections
    edges = getattr(conns, "FACE_LANDMARKS_TESSELATION", None)
    if edges is None:
        edges = getattr(conns, "FACE_LANDMARKS_TESSELLATION")
    return np.array([(c.start, c.end) for c in edges], dtype=np.int32)


TESSELLATION = load_tessellation()
landmarker = vision.FaceLandmarker.create_from_options(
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


# =========================================================
# 3. DROWSINESS & OCCLUSION PARAMETERS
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

# Combined drowsiness score thresholds (0.0 = awake, 1.0 = drowsy)
LOW_DROWSY_T = 0.35
HIGH_DROWSY_T = 0.65

# Adaptive model selector thresholds (choose EYE, FACE, or BOTH)
MODEL_TAKEOVER_T = 0.50  # one model >= 0.50 while the other < 0.35 -> trust the active one
MODEL_GAP_T = 0.25       # gap >= 0.25 with max >= 0.35 -> follow the stronger signal

# Light anti-false-alarm parameters (blinks & face misalignment only)
SCORE_WARNING_TIME = 0.5  # ignore brief blinks (< 0.5s) before LOW DROWSINESS
SCORE_HIGH_TIME = 0.9  # ignore brief spikes (< 0.9s) before HIGH DROWSINESS
MIN_EYE_FACE_RATIO = 0.22  # below this -> face turned/misaligned
MAX_HEAD_TILT_DEG = 35.0  # above this -> face tilted/misaligned

EYE_MIN_STD_NORMAL = 6.0
EYE_MIN_STD_DARK = 4.5
EYE_MIN_EDGE_NORMAL = 5.0
EYE_MIN_EDGE_DARK = 3.8

STATUS_MAP = {
    0: ("AWAKE", (0, 255, 0)),
    1: ("LOW DROWSINESS", (0, 200, 255)),
    2: ("HIGH DROWSINESS", (0, 100, 255)),
    3: ("SUSPECTED MICROSLEEP", (0, 0, 255)),
}


# =========================================================
# 4. PER-PERSON DROWSINESS STATE & TRACKER
# =========================================================


def get_eye_pattern(left_state, right_state):
    code_map = {
        "OPEN": "O",
        "DROOPY": "D",
        "CLOSED": "C",
        "NOT_FOUND": "?",
    }
    return f"{code_map[left_state]}{code_map[right_state]}"


class PersonMonitor:
    def __init__(self, person_id, bbox):
        self.id = person_id
        self.bbox = bbox
        self.last_seen = time.monotonic()

        self.smooth_preds = [0.5, 0.5]
        self.face_drowsiness = None
        self.eye_drowsiness = None
        self.combined_drowsiness = 0.0

        self.abnormal_events = deque()
        self.unilateral_start = None
        self.bilateral_start = None
        self.droopy_start = None
        self.score_low_start = None
        self.score_high_start = None
        self.recovery_start = None

        self.unilateral_duration = 0.0
        self.bilateral_duration = 0.0
        self.droopy_duration = 0.0
        self.score_low_duration = 0.0
        self.score_high_duration = 0.0
        self.recovery_duration = 0.0

        self.looking_away = False
        self.active_model = "BOTH"
        self.eye_pattern = "UNKNOWN"
        self.drowsiness_level = 0
        self.drowsiness_status, self.status_color = STATUS_MAP[0]

    def center(self):
        bx, by, bw, bh = self.bbox
        return (bx + bw / 2.0, by + bh / 2.0)

    def update_face_score(self, raw_face_drowsiness):
        if raw_face_drowsiness is None:
            return
        if self.face_drowsiness is None:
            self.face_drowsiness = raw_face_drowsiness
        else:
            self.face_drowsiness = (
                0.30 * raw_face_drowsiness + 0.70 * self.face_drowsiness
            )

    def _update_combined_score(self):
        eye = self.eye_drowsiness
        face = self.face_drowsiness

        if eye is not None and face is not None:
            if eye >= MODEL_TAKEOVER_T and face < LOW_DROWSY_T:
                # Tired/closed eyes with neutral face -> rely on eye model
                self.active_model = "EYE"
                self.combined_drowsiness = eye
            elif face >= MODEL_TAKEOVER_T and eye < LOW_DROWSY_T:
                # Yawning / facial fatigue with open eyes -> rely on face model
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

    def _reset_score_timers(self):
        self.score_low_start = None
        self.score_high_start = None
        self.score_low_duration = 0.0
        self.score_high_duration = 0.0

    def _pause_for_looking_away(self, now):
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

    def update(self, left_state, right_state, eye_valid, looking_away=False):
        now = time.monotonic()
        self.last_seen = now
        self.eye_pattern = get_eye_pattern(left_state, right_state)

        if looking_away:
            self._pause_for_looking_away(now)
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

    def mark_eyes_lost(self, looking_away=False):
        now = time.monotonic()
        self.last_seen = now
        if looking_away:
            self._pause_for_looking_away(now)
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
        self.eye_pattern = "UNKNOWN"
        self.eye_drowsiness = None
        self._update_combined_score()

        self.drowsiness_status = "EYES NOT DETECTED"
        self.status_color = (180, 180, 180)


tracked_persons = {}
next_person_id = 1


def match_detections_to_tracks(detections):
    global next_person_id
    now = time.monotonic()

    expired_ids = [
        pid
        for pid, p in tracked_persons.items()
        if (now - p.last_seen) >= FACE_LOST_RESET_TIME
    ]
    for pid in expired_ids:
        del tracked_persons[pid]

    matched_pairs = []
    unmatched_dets = list(range(len(detections)))
    available_tracks = set(tracked_persons.keys())

    candidates = []
    for det_idx, (p1, p2, bbox) in enumerate(detections):
        bx, by, bw, bh = bbox
        dcx, dcy = bx + bw / 2.0, by + bh / 2.0
        max_dist = max(bw, bh) * 0.9

        for pid in available_tracks:
            tcx, tcy = tracked_persons[pid].center()
            dist = np.hypot(dcx - tcx, dcy - tcy)
            if dist <= max_dist:
                candidates.append((dist, det_idx, pid))

    candidates.sort(key=lambda x: x[0])

    used_dets = set()
    used_tracks = set()
    for _, det_idx, pid in candidates:
        if det_idx not in used_dets and pid not in used_tracks:
            used_dets.add(det_idx)
            used_tracks.add(pid)
            person = tracked_persons[pid]
            person.bbox = detections[det_idx][2]
            matched_pairs.append((person, detections[det_idx]))

    for det_idx in unmatched_dets:
        if det_idx not in used_dets:
            bbox = detections[det_idx][2]
            person = PersonMonitor(next_person_id, bbox)
            tracked_persons[next_person_id] = person
            next_person_id += 1
            matched_pairs.append((person, detections[det_idx]))

    return matched_pairs


# =========================================================
# 5. IMAGE PROCESSING & FEATURE EXTRACTION
# =========================================================


def adjust_gamma(image, gamma=1.0):
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype(
        "uint8"
    )
    return cv2.LUT(image, table)


def detect_faces_fast(frame, preferred_orient, check_all_orients=False):
    h, w, _ = frame.shape
    if check_all_orients:
        order = [preferred_orient] + [o for o in [0, 1, 2] if o != preferred_orient]
    else:
        order = [preferred_orient] if preferred_orient == 0 else [preferred_orient, 0]

    for orient in order:
        results = []
        if orient == 0:
            detector.setInputSize((w, h))
            _, faces = detector.detect(frame)
            if faces is not None and len(faces) > 0:
                for f in faces:
                    bbox = (float(f[0]), float(f[1]), float(f[2]), float(f[3]))
                    p1 = (float(f[4]), float(f[5]))
                    p2 = (float(f[6]), float(f[7]))
                    results.append((p1, p2, bbox))
                return orient, results

        elif orient == 1:
            img_test = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            detector.setInputSize((h, w))
            _, faces = detector.detect(img_test)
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
            detector.setInputSize((h, w))
            _, faces = detector.detect(img_test)
            if faces is not None and len(faces) > 0:
                for f in faces:
                    rx, ry, rw, rh = f[0], f[1], f[2], f[3]
                    bbox = (float(w - 1 - (ry + rh)), float(rx), float(rh), float(rw))
                    p1 = (float(w - 1 - f[5]), float(f[4]))
                    p2 = (float(w - 1 - f[7]), float(f[6]))
                    results.append((p1, p2, bbox))
                return orient, results

    return 0, []


def draw_tessellation(img, landmarks):
    h, w = img.shape[:2]
    pts = np.array([(lm.x, lm.y) for lm in landmarks], dtype=np.float64)
    px = np.empty((len(pts), 2), dtype=np.int32)
    px[:, 0] = np.clip(np.floor(pts[:, 0] * w), 0, w - 1)
    px[:, 1] = np.clip(np.floor(pts[:, 1] * h), 0, h - 1)
    for s, e in TESSELLATION:
        cv2.line(img, tuple(px[s]), tuple(px[e]), MESH_COLOR, 1)


def preprocess_face(frame, bbox):
    fh, fw = frame.shape[:2]
    bx, by, bw, bh = bbox
    x1, y1 = max(int(bx), 0), max(int(by), 0)
    x2, y2 = min(int(bx + bw), fw), min(int(by + bh), fh)
    if x2 - x1 <= 10 or y2 - y1 <= 10:
        return None

    crop = np.ascontiguousarray(frame[y1:y2, x1:x2].copy())
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop)
    result = landmarker.detect(mp_image)
    if not result.face_landmarks:
        return None

    draw_tessellation(crop, result.face_landmarks[0])
    resized = cv2.resize(crop, (FACE_IMG_SIZE, FACE_IMG_SIZE))
    return resized.astype(np.float32) / 255.0


def validate_and_extract_eye(frame, center, angle, crop_size, bbox, eye_dist, is_dark):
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


# =========================================================
# 6. HEAD POPUP RENDERER
# =========================================================


def draw_head_popup(frame, person):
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


# =========================================================
# 7. MAIN LOOP
# =========================================================


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam (index 0).")

    TARGET_FPS = 16
    FRAME_TIME = 1.0 / TARGET_FPS
    prev_time = time.monotonic()
    last_orient = 0
    frame_counter = 0

    try:
        while True:
            loop_start = time.monotonic()
            ret, frame = cap.read()
            if not ret:
                break

            frame_counter += 1
            frame = cv2.flip(frame, 1)

            # A. Brightness check
            gray_small = cv2.cvtColor(frame[::4, ::4], cv2.COLOR_BGR2GRAY)
            brightness = float(np.mean(gray_small))
            is_dark = brightness < 85

            if is_dark:
                proc_frame = adjust_gamma(frame, gamma=1.6)
                open_threshold = 0.60
                closed_threshold = 0.25
            else:
                proc_frame = frame
                open_threshold = 0.80
                closed_threshold = 0.40

            # B. Multi-face detection
            check_all = frame_counter % 8 == 0
            last_orient, detections = detect_faces_fast(
                proc_frame, last_orient, check_all_orients=check_all
            )
            matched_pairs = match_detections_to_tracks(detections)

            # C. Extract eye crops and tessellated face crops
            all_eye_crops = []
            eye_meta = []
            all_face_crops = []
            face_meta = []
            person_info = []

            for p_idx, (person, (p1, p2, bbox)) in enumerate(matched_pairs):
                dy = p2[1] - p1[1]
                dx = p2[0] - p1[0]
                angle = np.degrees(np.arctan2(dy, dx))
                eye_dist = np.linalg.norm(np.array(p2) - np.array(p1))
                crop_size = max(32, int(eye_dist * 0.65))
                bw = bbox[2]
                eye_face_ratio = (eye_dist / bw) if bw > 0 else 0.0
                looking_away = (abs(angle) > MAX_HEAD_TILT_DEG) or (
                    eye_face_ratio < MIN_EYE_FACE_RATIO
                )

                centers = [p1, p2]
                eye_valid = [False, False]
                preds = [None, None]

                for e_idx, center in enumerate(centers):
                    valid, crop_224 = validate_and_extract_eye(
                        proc_frame, center, angle, crop_size, bbox, eye_dist, is_dark
                    )
                    eye_valid[e_idx] = valid
                    if valid:
                        all_eye_crops.append(crop_224)
                        eye_meta.append((p_idx, e_idx))

                face_crop = preprocess_face(proc_frame, bbox)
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

            # D. Batch inference on active GPU/CPU backend
            if all_eye_crops:
                eye_batch = np.stack(all_eye_crops, axis=0).astype(np.float32)
                raw_eye_preds = infer_eyes(eye_batch)
                for (p_idx, e_idx), raw_pred in zip(eye_meta, raw_eye_preds):
                    person_info[p_idx]["preds"][e_idx] = float(raw_pred)

            if all_face_crops:
                face_batch = np.stack(all_face_crops, axis=0).astype(np.float32)
                raw_face_preds = infer_face(face_batch)
                for p_idx, p_active in zip(face_meta, raw_face_preds):
                    person_info[p_idx]["face_drowsiness"] = 1.0 - float(p_active)

            # E. Update state & draw eye boxes + head popup
            for info in person_info:
                person = info["person"]
                centers = info["centers"]
                eye_valid = info["eye_valid"]
                crop_size = info["crop_size"]
                angle = info["angle"]
                preds = info["preds"]
                half = crop_size // 2

                person.update_face_score(info["face_drowsiness"])

                if not eye_valid[0] and not eye_valid[1]:
                    person.mark_eyes_lost(looking_away=info["looking_away"])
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
                        else:
                            person.smooth_preds[i] = (
                                0.80 * raw_pred + 0.20 * person.smooth_preds[i]
                            )
                            pred = person.smooth_preds[i]

                            if pred >= open_threshold:
                                state = "OPEN"
                                label = f"OPEN {pred * 100:.0f}%"
                                color = (0, 255, 0)
                            elif pred <= closed_threshold:
                                state = "CLOSED"
                                label = f"CLOSED {(1 - pred) * 100:.0f}%"
                                color = (0, 0, 255)
                            else:
                                state = "DROOPY"
                                label = f"DROOPY {pred * 100:.0f}%"
                                color = (0, 165, 255)

                        eye_states.append(state)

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

                proc_frame = draw_head_popup(proc_frame, person)

            # F. FPS & HUD
            elapsed = time.monotonic() - loop_start
            if elapsed < FRAME_TIME:
                time.sleep(FRAME_TIME - elapsed)

            curr_time = time.monotonic()
            fps = 1.0 / max(curr_time - prev_time, 1e-6)
            prev_time = curr_time

            mode_text = "DARK" if is_dark else "NORMAL"
            cv2.putText(
                proc_frame,
                f"FPS: {fps:.1f} | {mode_text} | Faces: {len(person_info)} | {BACKEND_LABEL}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 0),
                2,
            )

            # G. Display
            cv2.imshow("Drowsiness Detection System (Universal GPU)", proc_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()


if __name__ == "__main__":
    main()
