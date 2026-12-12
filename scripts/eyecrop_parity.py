"""
Parity fixture generator: replicates the desktop eye-crop preprocessing
(validate_and_extract_eye from merged_drowsiness_universal_gpu.py) with OpenCV
on a synthetic image, so the React Native port (src/vision/eyeCrop.ts) can be
verified pixel-for-pixel in Jest.

Outputs __tests__/fixtures/{source.rgb, expected_crop.f32, params.json}
"""
import json
from pathlib import Path

import cv2
import numpy as np

OUT = Path("/home/z/my-project/download/DrowsyGuard/__tests__/fixtures")
OUT.mkdir(parents=True, exist_ok=True)

W, H = 480, 640
rng = np.random.default_rng(7)

# Synthetic "face" with smooth gradients + two dark eye ellipses + texture.
yy, xx = np.mgrid[0:H, 0:W]
img = np.zeros((H, W, 3), np.uint8)
img[:, :, 0] = (xx * 200 // W + 30).astype(np.uint8)
img[:, :, 1] = (yy * 180 // H + 40).astype(np.uint8)
img[:, :, 2] = 150
img = img.astype(np.int16)
noise = rng.integers(-12, 12, (H, W, 3))
img = np.clip(img + noise, 0, 255).astype(np.uint8)
cv2.ellipse(img, (185, 300), (26, 13), 8, 0, 360, (35, 45, 55), -1)
cv2.ellipse(img, (300, 322), (26, 13), 8, 0, 360, (35, 45, 55), -1)
cv2.rectangle(img, (160, 270), (330, 360), (120, 120, 120), 2)

# Eye params: subject's right eye at (185, 300), left eye at (300, 322)
# (desktop: p1 = right eye, p2 = left eye -> angle = atan2(left - right))
p1 = (185.0, 300.0)
p2 = (300.0, 322.0)
eye_dist = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
angle = float(np.degrees(np.arctan2(p2[1] - p1[1], p2[0] - p1[0])))
crop_size = max(32, int(eye_dist * 0.65))
center = p1  # desktop crops around p1 (e_idx 0 = right eye)

# --- desktop pipeline: warpAffine -> RGB -> resize(224) --------------------
M = cv2.getRotationMatrix2D(center, angle, 1.0)
M[0, 2] += (crop_size / 2.0) - center[0]
M[1, 2] += (crop_size / 2.0) - center[1]
aligned = cv2.warpAffine(
    img, M, (crop_size, crop_size),
    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
)
rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB)
crop_224 = cv2.resize(rgb, (224, 224)).astype(np.float32)

# --- save fixtures ----------------------------------------------------------
(OUT / "source.rgb").write_bytes(img[:, :, ::-1].copy().tobytes())  # RGB for JS
(OUT / "expected_crop.f32").write_bytes(crop_224.tobytes())
params = {
    "bufW": W,
    "bufH": H,
    "cx": center[0],
    "cy": center[1],
    "angleDeg": angle,
    "cropSize": crop_size,
}
(OUT / "params.json").write_text(json.dumps(params, indent=2))
print("angle", angle, "crop_size", crop_size, "eye_dist", eye_dist)
print("fixtures written to", OUT)
