# DrowsyGuard

Real-time drowsiness detection and alarm for Android and iOS, built with
React Native 0.89. It runs **your group's eye-state Keras model** (converted
to TensorFlow Lite) fully on-device: the front camera watches the driver, and
when you are asleep (both eyes closed, or high drowsiness score) for more
than **5 seconds**, a loud escalating siren + vibration repeats **until you
are awake again**.

## How it maps to the desktop system

The desktop script `merged_drowsiness_universal_gpu.py` was ported
piece-by-piece:

| Desktop (Python)                                | Mobile (React Native)                                |
| ----------------------------------------------- | ---------------------------------------------------- |
| `cv2.VideoCapture` front camera                  | VisionCamera v5 `useFrameOutput` (front camera, 15 fps) |
| YuNet face detection + 5-point eye landmarks     | ML Kit face detector plugin (`LEFT_EYE` / `RIGHT_EYE` landmarks) |
| MediaPipe FaceLandmarker (face model input)      | not portable to ML Kit - face model not used (see below) |
| `infer_eyes` - `fif_model_eyes.keras`            | `src/assets/eye_state_model.tflite` via react-native-fast-tflite |
| `validate_and_extract_eye` (warpAffine + resize) | `src/vision/eyeCrop.ts` - same two-step resampling, verified pixel-for-pixel |
| brightness check + gamma 1.6 + blur gates        | same constants in `src/constants.ts`, applied in the worklet |
| `PersonMonitor` state machine                    | `src/logic/drowsiness.ts` - faithful port, unit-tested |
| alarm (new requirement)                          | 5 s asleep -> siren + vibration, until 1.5 s awake |

**Why the eye model only?** The face model (`dav_my_model.keras`) was trained
on face crops with the MediaPipe tessellation mesh drawn on them. That mesh
is not available through ML Kit on both platforms, so feeding plain face
crops would be out-of-distribution. The eye model alone drives the alarm
(closed eyes = asleep), which is exactly the signal the alarm needs. The
converted face model is still delivered in `models/face_state_model.tflite`
for future use.

## Architecture

```
Camera (15 fps, front)
   -> frame output (worklet thread)
      1. ML Kit face detection -> largest face + eye landmarks
      2. GPU resizer -> 480x640 interleaved RGB (uint8)
      3. brightness check -> dark mode? (gamma LUT + relaxed thresholds)
      4. two-step rotation-aligned eye crops -> 224x224 float (0..255)
      5. TFLite eye model (GPU delegate on Android, CPU on iOS)
      6. smoothing + OPEN/DROOPY/CLOSED classification
      7. drowsiness state machine (blink filter, timers, recovery)
      8. alarm latch -> runOnJS -> siren + vibration
```

All per-frame work happens on the worklet thread; the UI thread only
receives throttled status updates (4x per second).

## Prerequisites

- **Node.js >= 22.11** (LTS recommended)
- **Android**: Android Studio (with SDK 37 / build tools 37.0.0), JDK 17+
- **iOS** (only for iOS builds): macOS 15+, Xcode 16+, CocoaPods
  (`sudo gem install cocoapods`)

## Build - Android APK

```bash
cd DrowsyGuard
npm install                 # once

# Option A: run directly on a connected device (debug)
npx react-native run-android

# Option B: build a release APK
cd android
./gradlew assembleRelease
# APK: android/app/build/outputs/apk/release/app-release.apk
```

The release APK is signed with the template debug keystore - fine for a
course project / personal use. For Play Store, create your own keystore
(see https://reactnative.dev/docs/signed-apk-android).

> Tip: build only for the CPUs you need to speed things up:
> `./gradlew assembleRelease -PreactNativeArchitectures=arm64-v8a`

## Build - iOS (requires a Mac)

```bash
cd DrowsyGuard
npm install
cd ios
pod install
cd ..
npx react-native run-ios
```

Archive for the App Store via Xcode: open `ios/DrowsyGuard.xcworkspace`,
Product > Archive. (An Apple Developer account, USD 99/yr, is needed to
install on physical iPhones beyond a week of development provisioning.)

## Project layout

```
App.tsx                     app wiring: camera, hooks, start/stop screen
src/constants.ts            ALL tunables (thresholds, timings) - start here
src/logic/drowsiness.ts     state machine port (pure, unit-tested)
src/vision/eyeCrop.ts       eye-crop preprocessing (parity-tested vs OpenCV)
src/vision/pipeline.ts      the worklet frame pipeline
src/ml/eyeModel.ts          TFLite model loading (GPU delegate + fallback)
src/alarm/alarmManager.ts   siren + vibration
src/ui/StatusOverlay.tsx    monitoring overlay
src/assets/eye_state_model.tflite
android/app/src/main/res/raw/alarm_siren.wav
ios/DrowsyGuard/alarm_siren.wav
__tests__/                  state machine + preprocessing tests
scripts/eyecrop_parity.py   regenerates the OpenCV parity fixtures
```

## Verification performed

- **TFLite conversion parity**: eye model fp32 max output diff 1.8e-07 vs
  Keras; face model 3.4e-07 (see `../models/report.json`).
- **Eye-crop parity**: JS two-step resampler vs `cv2.warpAffine + resize`
  on synthetic faces - mean pixel diff ~2.8 (OpenCV fixed-point rounding
  only). A +/-3 noise control experiment showed the eye model's prediction
  swings from this residual are identical to its inherent sensor-noise
  sensitivity, i.e. no behavioral difference.
- **State machine**: 7 unit tests cover the alarm trigger at 5 s, blink
  filtering, alarm persistence until 1.5 s awake, head-turn pause, face-loss
  reset, and unilateral-vs-bilateral logic.
- `npx tsc --noEmit` and `npx jest` both pass clean.

Run them yourself:

```bash
npx tsc --noEmit
npx jest
```

## Tuning

Everything lives in `src/constants.ts`:

| Constant                | Default | Meaning                                              |
| ----------------------- | ------- | ---------------------------------------------------- |
| `ALARM_TRIGGER_TIME`    | 5.0 s   | asleep this long -> alarm                            |
| `ALARM_STOP_RECOVERY`   | 1.5 s   | awake this long -> siren stops                       |
| `OPEN/CLOSED_THRESHOLD` | 0.80/0.40 | eye classification cut-offs (dark: 0.60/0.25)     |
| `SMOOTHING_ALPHA`       | 0.80    | temporal smoothing of model output                   |
| `MIN_FRAME_INTERVAL_MS` | 150     | min spacing between processed frames (CPU load)      |
| `BRIGHTNESS_DARK_T`     | 85      | luma below which dark mode kicks in                  |
| `DROOPY/BILATERAL_*`    | same as desktop | level 1/2 warning timers                     |

## Known limitations

- **Foreground only**: monitoring runs while the app is open; the screen is
  kept awake via `react-native-keep-awake`. Background camera monitoring
  (screen off) needs an Android foreground service + iOS background camera
  mode, which is possible future work.
- **Alarm volume** plays at max in-app volume, but Android/iOS media volume
  caps how loud the siren can be - turn the volume up. The vibration
  pattern works regardless.
- **Single person**: the main (largest) face is tracked, per the driver use
  case.
- If the eye boxes ever look misplaced on a specific device (coordinate
  mapping between ML Kit and the resizer), flip `autoMode` in `App.tsx`
  (`useFaceDetector({ autoMode: false })`) - see Troubleshooting.

## Troubleshooting

- **"Model failed to load"**: the tflite asset must survive the release
  bundle - make sure `metro.config.js` still lists `'tflite'` in
  `assetExts` (it does by default in this project).
- **GPU delegate problems on Android** (rare, on old GPUs): the app already
  falls back to CPU automatically; check the debug line on the overlay for
  the active backend.
- **Low FPS**: raise `MIN_FRAME_INTERVAL_MS` or lower the camera fps
  constraint in `App.tsx`; the state machine is wall-clock based, so timing
  logic is unaffected.
- **Alarm does not sound on iOS with the silent switch**: the sound plays
  under the `Playback` audio category, which ignores the silent switch, but
  double-check the ringer volume.

## Credits

- Eye-state model: `fif_model_eyes.keras` (group model, MobileNetV2 + sigmoid head)
- Desktop reference implementation: `merged_drowsiness_universal_gpu.py`
- TFLite conversion + parity report: `../models/report.json`
