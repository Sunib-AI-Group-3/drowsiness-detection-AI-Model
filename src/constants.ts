/**
 * DrowsyGuard - tunable constants.
 *
 * Ported from the group's desktop script `merged_drowsiness_universal_gpu.py`
 * (eye-model path), with the alarm trigger set to 5 s as requested.
 */

/** App version (+0.01 for minor/patch updates, +1.0 for major updates). */
export const APP_VERSION = '1.09';

/** Model input is 224x224 RGB with 0..255 values (normalization is inside the model). */
export const EYE_INPUT_SIZE = 224;

/**
 * Size of the RGB frame buffer the camera frames are converted to (9:16 portrait,
 * matching HD_16_9 upright 720x1280 with scaleMode='contain' for exact 1:1 square pixels).
 */
export const RESIZER_WIDTH = 540;
export const RESIZER_HEIGHT = 960;

/** Camera stream settings. */
export const TARGET_FPS = 15;
/** Minimum spacing between two processed frames (ms). Keeps CPU load bounded. */
export const MIN_FRAME_INTERVAL_MS = 150;
/** UI update throttle (ms). */
export const UI_THROTTLE_MS = 250;

/** Volume of `pre_detect.wav` warning relative to main siren (`1.0`). */
export const WARNING_VOLUME = 0.4;

/** Face-ROI brightness below which "dark mode" preprocessing kicks in (0..255 luma). */
export const BRIGHTNESS_DARK_T = 60;
/** Gamma boost applied to crops in dark mode. */
export const DARK_GAMMA = 1.5;

/** Eye-state classification thresholds (smoothed model output, P(eye open)). */
export const OPEN_THRESHOLD_NORMAL = 0.8;
export const CLOSED_THRESHOLD_NORMAL = 0.4;
export const OPEN_THRESHOLD_DARK = 0.7;
export const CLOSED_THRESHOLD_DARK = 0.35;

/** Temporal smoothing: 0.80 * raw + 0.20 * previous (same as desktop). */
export const SMOOTHING_ALPHA = 0.8;

/** Eye crop validity gates (reject blank/occluded crops; edge is normalized to native crop pixels). */
export const EYE_MIN_STD_NORMAL = 2.0;
export const EYE_MIN_STD_DARK = 1.5;
export const EYE_MIN_EDGE_NORMAL = 1.5;
export const EYE_MIN_EDGE_DARK = 1.0;

/** Eye crop size relative to the eye-to-eye distance (same as desktop). */
export const EYE_CROP_RATIO = 0.65;
export const MIN_EYE_CROP_PX = 32;

/** Head-pose gating: pause scoring when the face is turned/tilted. */
export const MIN_EYE_FACE_RATIO = 0.22;
export const MAX_HEAD_TILT_DEG = 35.0;

/** Drowsiness state machine (instant alarm by default; configurable in UI to 1s or 5s). */
export const BILATERAL_WARNING = 0.5;
export const BILATERAL_HIGH = 1.0;
/** Alarm triggers immediately when both eyes are detected CLOSED (0 = instant). */
export const ALARM_TRIGGER_TIME = 0;
export const UNILATERAL_WARNING = 0.6;
export const UNILATERAL_HIGH = 1.5;
export const DROOPY_WARNING = 0.5;
export const DROOPY_HIGH = 1.2;
export const LOW_DROWSY_T = 0.35;
export const HIGH_DROWSY_T = 0.65;
export const SCORE_WARNING_TIME = 0.5;
export const SCORE_HIGH_TIME = 0.9;
export const EVENT_WINDOW = 30.0;
export const ABNORMAL_LIMIT = 3;
/** Level-0 recovery: both eyes open + low score for this long (desktop value). */
export const RECOVERY_TIME = 0.3;
/** Stop sound and vibration immediately once both eyes are detected OPEN again (0 = instant). */
export const ALARM_STOP_RECOVERY = 0;
/** A person gone from the frame for this long is fully reset (desktop value). */
export const FACE_LOST_RESET_TIME = 3.0;
