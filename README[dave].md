# Drowsiness Detection System

A small deep-learning project that classifies a face as **fatigued** or **active** and runs the trained model on a live webcam feed. A CNN is trained on face crops that have a MediaPipe face mesh drawn on top of them, and a webcam script turns the model's output into a smoothed "drowsiness" score with an on-screen alert.

> Adapted from the original [Driver-Drowsiness-Detection](https://github.com/Ahmedsaed/Driver-Drowsiness-Detection) project and updated for current libraries (MediaPipe Tasks API, Keras 3 `.keras` models, `tf.data` pipelines).

## How it works

```
image / webcam frame
  -> MediaPipe FaceLandmarker (full image)      find the face
  -> crop to the landmark box (+10% margin)
  -> MediaPipe FaceLandmarker (on the crop)     get the face mesh
  -> draw white mesh tessellation on the crop
  -> resize to 145x145, scale to [0, 1]
  -> CNN (sigmoid output)                       1 = active, 0 = fatigue
```

The mesh is drawn directly onto the image before it reaches the CNN. The notebook does this to help the model focus on facial structure (eyes, mouth, head pose).

**Label mapping:** `["Fatigue Subjects", "Active Subjects"]` gives Fatigue = 0 and Active = 1. The webcam script therefore reports `drowsiness = 1 - model_output`.

## Dataset

[Drowsiness Prediction Dataset](https://www.kaggle.com/datasets/rakibuleceruet/drowsiness-prediction-dataset) on Kaggle (`0 FaceImages` folder), downloaded in the notebook with `kagglehub`.

| Class | Images |
|---|---|
| Fatigue Subjects | 4,551 |
| Active Subjects | 4,560 |
| **Total** | **9,111** |

Split 80/20 with `random_state=42`: 7,288 training and 1,823 test images.

## Model

| | |
|---|---|
| Input | 145 x 145 x 3 |
| Architecture | 4 x Conv2D (16, 32, 64, 128 filters; kernels 3, 5, 10, 12) with BatchNorm, MaxPooling and Dropout 0.1, then Dense 128 (Dropout 0.25), Dense 64, Dense 1 (sigmoid) |
| Parameters | 1,423,713 |
| Loss / optimizer | Binary cross-entropy / Adam |
| Training | 10 epochs, batch size 32 |
| Augmentation | Horizontal flip, rotation up to 30 degrees, zoom up to 20% (training set only) |

### Results (test set, 1,823 images)

Overall accuracy is **91.8%**, with a loss of 0.229.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Fatigue Subjects | 0.98 | 0.85 | 0.91 | 883 |
| Active Subjects | 0.88 | 0.98 | 0.92 | 940 |

The model is more likely to miss a fatigued face (recall 0.85) than to flag an active one as fatigued.

## Project files

| File | Purpose |
|---|---|
| `drowsiness_detection_system_updated.ipynb` | Data preprocessing, training, evaluation, and model export |
| `webcam_drowsiness_test.py` | Real-time webcam demo using the trained model |
| `my_model.keras` | Trained model, created by the notebook (not included until you train it) |
| `face_landmarker.task` | MediaPipe face landmark model, downloaded automatically on first run |

## Installation

Use a recent Python 3 version that TensorFlow supports.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -U mediapipe opencv-python tensorflow numpy
```

Use `opencv-python`, not `opencv-python-headless`, because the webcam window needs `cv2.imshow`.

The notebook also uses `kagglehub`, `scikit-learn`, `pandas` and `matplotlib`. `visualkeras` and `pydot` (with Graphviz) are optional and only used for architecture diagrams.

## Training the model

1. Open `drowsiness_detection_system_updated.ipynb` in Colab, Kaggle or Jupyter.
2. Run all cells. The notebook downloads the dataset and the `face_landmarker.task` file, then preprocesses the images, trains the CNN and evaluates it.
3. The last training cell saves `my_model.keras`. Copy it next to `webcam_drowsiness_test.py`.

The dataset path in the notebook (`/kaggle/input/...`) is meant for Kaggle and Colab. If you run it locally, change the `output_dir` and `direc` paths.

## Running the webcam test

```bash
python webcam_drowsiness_test.py
```

Press **q** to quit. On the first run the script downloads `face_landmarker.task` (about 4 MB) next to itself.

**On screen**
- Status label (`AWAKE`, `TIRED`, `DROWSY`, `NO FACE` or `LANDMARKS FAIL`), a drowsiness percentage and a bar.
- A coloured box around the face.
- A small preview in the top-right corner showing exactly what the model sees (the crop with the mesh).
- A red border and **WAKE UP!** when the score stays in the drowsy range for `ALERT_SECONDS`.

**Settings** (at the top of the script)

| Setting | Default | Meaning |
|---|---|---|
| `MODEL_PATH` | `my_model.keras` | Trained model file |
| `CAMERA_INDEX` | `0` | Try `1` for an external webcam |
| `SMOOTH_FRAMES` | `10` | Rolling average length, to reduce flicker |
| `LOW_T`, `HIGH_T` | `0.35`, `0.65` | Below LOW_T is awake, between is tired, above HIGH_T is drowsy |
| `ALERT_SECONDS` | `2.0` | Time in the drowsy range before the alert appears |
| `FACE_MARGIN` | `0.1` | Padding around the face box (matches the notebook) |

## Troubleshooting

- **`module 'mediapipe' has no attribute 'solutions'`**: recent MediaPipe versions removed that legacy API. This project uses the Tasks API instead, so make sure you are running the updated script. If the error persists, check that no file or folder named `mediapipe` sits next to the script (`python -c "import mediapipe; print(mediapipe.__file__)"` should point into `site-packages`).
- **`Cannot open webcam`**: change `CAMERA_INDEX`. On Linux, also check that your user can read `/dev/video0` (usually the `video` group).
- **`face_landmarker.task` fails to download**: download it manually from the URL in the script and put it in the same folder as the script.
- **`cv2.imshow` is "not implemented"**: you have `opencv-python-headless` installed. Run `pip uninstall opencv-python-headless` and then `pip install opencv-python`.
- **Always `NO FACE` or `LANDMARKS FAIL`**: improve the lighting and sit closer to the camera, facing it directly.
- **Error loading the model**: the model must be the Keras 3 `.keras` file produced by the notebook. Older `.h5` files from the original project are not compatible with this script.
- **No TensorFlow wheel for your Python version**: TensorFlow often lags behind new Python releases, so use the newest Python version it supports.

## Limitations

- The model classifies **single frames** by appearance. It does not measure blinks, eye closure over time, or head movement. The smoothing and the 2-second alert timer are simple heuristics, and the thresholds have not been tuned.
- The test set doubles as the validation set during training, so there is no separate held-out evaluation. Validation accuracy also swung noticeably between early epochs.
- Results come from one dataset. Performance on a live webcam depends on lighting, camera angle and the person, and has not been measured.
- This is a learning and demonstration project. It is **not** a safety-certified driver monitoring system and should not be relied on to prevent drowsy driving.

## Acknowledgements

- Original project: [Ahmedsaed/Driver-Drowsiness-Detection](https://github.com/Ahmedsaed/Driver-Drowsiness-Detection)
- Dataset: [rakibuleceruet/drowsiness-prediction-dataset](https://www.kaggle.com/datasets/rakibuleceruet/drowsiness-prediction-dataset) on Kaggle
- [MediaPipe](https://ai.google.dev/edge/mediapipe), [TensorFlow / Keras](https://www.tensorflow.org/), [OpenCV](https://opencv.org/)
