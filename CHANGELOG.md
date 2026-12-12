# Changelog

Versioning scheme:
- **+0.01** (`1.01`, `1.02`, ...) for bug fixes, tuning, and minor updates (increments Android `versionCode` by 1 each build).
- **+1.0** (`2.00`, `3.00`, ...) for major feature releases.

---

## v1.09 — 2026-12-11 (`versionCode: 10`)
### Changed
- **Lower `HIGH DROWSINESS` warning volume (`0.4`)**:
  - Added `WARNING_VOLUME = 0.4` in `src/constants.ts` and applied it to `pre_detect.wav` in `src/alarm/alarmManager.ts` so the pre-sleep warning plays at 40% volume while the main `alarm_siren.wav` remains at full (`1.0`) volume.

---

## v1.08 — 2026-12-11 (`versionCode: 9`)
### Added
- **`HIGH DROWSINESS` audio warning (`pre_detect.wav`)**:
  - Preloaded `android/app/src/main/res/raw/pre_detect.wav` in `AlarmManager` (`src/alarm/alarmManager.ts`).
  - When the monitor enters `HIGH DROWSINESS` (`level === 2`, before full sleep alarm), `pre_detect.wav` loops to warn the driver.
  - Automatically stops when the driver recovers to `AWAKE`, is suppressed during `KALIBRASI`, and is immediately replaced by `alarm_siren.wav` + vibration if escalated to full alarm (`alarmActive`).

---

## v1.07 — 2026-12-11 (`versionCode: 8`)
### Fixed (Per-Eye Calibration, Glasses Glare Exclusion, & Instant Worklet Sync)
- **Per-eye calibration (`Calib = { left, right }`)**:
  - Previously, `KALIBRASI` averaged `leftRaw` and `rightRaw` together into one scale. When one eye was blocked/glared by glasses (e.g. `R = 100%` open & closed while `L = 62%→3%`), the shared average collapsed to `62%→54%` and left the glared eye stuck at `100% OPEN`, blocking bilateral detection (`HIGH DROWSINESS` with no alarm).
  - `KALIBRASI` now fits `left` and `right` independently. Any eye with `< 8%` open/closed separation while the other eye calibrates cleanly is automatically excluded (`diabaikan`) so the working eye drives alarm start/stop cleanly.
- **Instant `Synchronizable` worklet state**:
  - Replaced closure-captured `calib`, `triggerDelaySec`, and `session` with `createSynchronizable(...)` from `react-native-worklets`, eliminating the race where the debug bar still showed `NOT calibrated` after `Kalibrasi OK`.
- **Higher FPS**: Cached `face.contours` once per frame in `pipeline.ts` instead of rebuilding all 15 ML Kit contour arrays 4× per frame in Kotlin.

---

## v1.06 — 2026-12-11 (`versionCode: 7`)
### Fixed (`NOT_FOUND` Eyes Behind Glasses / At Arm's Length)
- **Distance-invariant Sobel edge gate in `src/vision/eyeCrop.ts`**:
  - Previously, `buildEyeCrop` computed the Sobel edge gate on the upsampled `224×224` crop without compensating for the `cropSize → 224` zoom factor. At normal arm's length (`cropSize ≈ 32–50 px`), upscaling `5–7×` shrunk the Sobel gradient `5–7×` below `EYE_MIN_EDGE_NORMAL = 2.5`, causing valid closed eyes (especially behind glasses) to be rejected as `NOT_FOUND` (`RAW model L -- R --`) and breaking `KALIBRASI`.
  - Scaled `edge` by `EYE_INPUT_SIZE / CS` back to native crop-pixel scale, relaxed `EYE_MIN_STD_*` (`2.0` / `1.5`) and `EYE_MIN_EDGE_*` (`1.5` / `1.0`), and widened `eyePositionValid` margins (`0.15`, ratio `0.16..0.80`).
- **Single-eye `NOT_FOUND` handling in `src/logic/drowsiness.ts`**:
  - Previously, if even one eye became `NOT_FOUND` (e.g. lens glare on one glass while the other eye showed `CLOSED 94%`), `updateMonitor` returned early and blocked the alarm from triggering or clearing. Now, if one eye is `NOT_FOUND` and the visible eye is `CLOSED` (or `OPEN`), the alarm still triggers/clears cleanly.
- **Cleaner `NOT_FOUND` UI**: Eye cards show `--` instead of stale percentages when `state === 'NOT_FOUND'`.

---

## v1.05 — 2026-12-11 (`versionCode: 6`)
### Changed
- **Immediate alarm on closed eyes & immediate stop on open eyes**:
  - Updated `ALARM_TRIGGER_TIME = 0` and `ALARM_STOP_RECOVERY = 0` defaults in `src/constants.ts` and updated `updateMonitor` in `src/logic/drowsiness.ts` so sound + vibration trigger as soon as both eyes are detected `CLOSED`, and turn off immediately when both eyes are detected `OPEN` again.
  - Added an **Alarm trigger selector** on the start screen (`Instant (0s)` [default], `1s`, `5s`) so you can test instant detection immediately or pick `1s`/`5s` to filter normal blinks.
  - Reset `sessionRef` when calibration finishes so closing eyes during `KALIBRASI` doesn't carry over into the alarm timer.
- Cleaned up ESLint issues across `App.tsx`, `StatusOverlay.tsx`, `eyeCrop.ts`, and `drowsiness.test.ts` (added unit tests for instant `0s/0s` mode).

---

## v1.04 — 2026-12-11 (`versionCode: 5`)
### Fixed (Critical Android Frame Orientation Bug)
- **Fixed 180° upside-down camera frames in `react-native-vision-camera-resizer` (`Resizer.comp`)**:
  - `Resizer.comp` used `inverseRotation = 360 - normalizedRotation` with clockwise 2D UV formulas (`vec2(1-y, x)` / `vec2(y, 1-x)`), while Android `CameraOrientation.fromDegrees` had already inverted `ImageInfo.rotationDegrees` (`90° ↔ 270°`).
  - As a result, every portrait camera frame (`90°` or `270°`) from the GPU resizer was **rotated 180° upside down** relative to ML Kit's upright coordinates—causing `buildEyeCrop` to sample the user's chin/mouth/lower face instead of their eyes!
  - Patched `Resizer.comp` (persisted via `patches/react-native-vision-camera-resizer+5.2.5.patch`) to apply horizontal mirroring in upright coordinates *before* rotating and to switch directly on `normalizedRotation` so the resized RGB buffer matches ML Kit pixel-for-pixel.

---

## v1.03 — 2026-12-11 (`versionCode: 4`)
### Added
- **Per-user eye calibration (`KALIBRASI` button on the camera screen)**: 3 s eyes open → vibrate → 3 s eyes closed → vibrate. The medians of the raw TFLite output are used to rescale every future prediction to 0..1 for that user + phone camera + lighting, so closed eyes now reach `CLOSED` instead of stopping at `DROOPY`. Fails safely (with a message) if the face isn't detected or open/closed outputs differ by < 8%.
- **Raw model output in the debug bar** (`RAW model L xx% R xx%` + `CALIBRATED` / `NOT calibrated`) to diagnose the model directly on-device.
- Alarm is suppressed while calibration is running.

### Notes
- The TFLite conversion is **not** degraded (FP32, max diff 1.8e-07 vs the Keras model). The "max DROOPY" behavior comes from the domain gap between the training eye images and phone front-camera images (beauty filter/HDR/angle/distance), which calibration compensates for.
- Calibration is kept in memory; re-run it after restarting the app or when lighting changes a lot.

---

## v1.02 — 2026-12-11 (`versionCode: 3`)
### Fixed (Strict TFLite `fif_model_eyes` Parity & Closed-Eye Detection)
- **Eliminated 33% aspect-ratio distortion & vertical eyebrow bleed**: Changed GPU resizer from `480×640` (3:4) `stretch` to `540×960` (9:16) `contain` with letterbox-aware `computeEyeGeometry`, guaranteeing **1:1 square pixels** across all phone cameras. Previously, stretching a 9:16 camera into 3:4 inflated `cropSize` vertically to `87%` of inter-eye distance (pulling the dark eyebrow arch into the crop, which made closed eyes look open to MobileNetV2).
- **Switched TFLite backend to exact FP32 CPU (XNNPACK)**: Removed the Android OpenCL GPU delegate (`android-gpu`), which can saturate Keras 3 `truediv`/`Sub` + BatchNorm outputs near `1.0` ("OPEN") on mobile GPU drivers, matching the verified desktop FP32 TFLite execution (`max diff 1.8e-07` vs Keras).
- **Accurate 16-point eyelid contour centering**: Upgraded ML Kit face detector from `fast` to `accurate` with `runContours: true` and anchored each eye crop to the geometric midpoint of the 16-point eyelid contour so crops stay locked on the closed lash line instead of drifting upward toward the eyebrow.
- **Face-ROI brightness measurement**: Measured ambient luma inside the detected `faceBox` instead of the background walls/interior so dim backgrounds don't falsely trigger `DARK` mode gamma washout (`gamma = 1.6`) and lowered `OPEN` thresholds (`0.60`), which previously biased closed eyes toward `OPEN / AWAKE`.
- **Matched LEFT/RIGHT eye UI cards** to the mirrored front-camera selfie orientation.

---

## v1.01 — 2026-12-11 (`versionCode: 2`)
### Fixed
- **Android eye-landmark coordinate space**: Changed `useFaceDetector` to `autoMode: false` so ML Kit returns upright `frameWidth × frameHeight` pixel coordinates instead of raw camera-sensor coordinates (which previously caused `NOT_FOUND` / `paused (head turned)` and prevented the 5s sleep timer from running).
- **Front-camera mirroring & eye tilt angle**: Aligned ML Kit X coordinates with the GPU resizer's horizontal mirror (`frame.isMirrored`) and ordered eye centers left-to-right when computing `angleDeg` so crops are never flipped 180° upside down.
- **Closed-eyelid mobile ISP gates**: Relaxed `EYE_MIN_STD_*` and `EYE_MIN_EDGE_*` thresholds so smooth closed eyelids under mobile front-camera skin denoising aren't rejected.
- **Android Alarm audio stream**: Switched Android siren playback from `Playback` (Media stream) to `Alarm` (`STREAM_ALARM`) so the alarm sounds even if media volume is muted, and tracked active playback state reliably.
- **Frame callback performance**: Memoized `onFrame` in `App.tsx` so the worklet callback isn't re-bound 4×/sec on UI updates.

### Added
- **Test Alarm & Vibration button** on the start screen to verify audio and haptics immediately.
- **In-app version badge (`v1.01`)** on the start screen and versioned APK output.

---

## v1.00 — 2026-12-11 (`versionCode: 1`)
### Initial Release Build Fixes
- Migrated from `react-native-worklets-core` to `react-native-vision-camera-worklets@5.2.5` + `react-native-worklets` for VisionCamera v5 compatibility.
- Added `'worklet'` directives across all frame-pipeline helpers and fixed `GPUFrame` use-after-free disposal order.
- Raised Android `minSdkVersion` to `26`, added `noCompress += "tflite"`, and patched `react-native-fast-tflite` `HybridAssetLoader.kt` to load bundled `res/raw` `.tflite` models in Android release builds.
- Memoized `useFaceDetector` options and `<Camera>` props; surfaced `useResizer` errors in UI.
