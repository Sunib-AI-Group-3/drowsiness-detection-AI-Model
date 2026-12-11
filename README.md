# VigilAI — Dual-Model Real-Time Drowsiness Detection Web App

Full-stack drowsiness monitoring system connecting the **Dark Glassmorphism React HUD (`Frontend/`)** directly to the **Dual-Model AI Inference Engine (`based_model/` + `backend/`)**:
- **Eye Model (`fif_model_eyes.keras`)**: Aligned 224×224 eye CNN classifying left/right eye openness (`OPEN`, `DROOPY`, `CLOSED`) with low-light gamma boost and Sobel/std occlusion validation.
- **Face Mesh Model (`dav_my_model.keras`)**: YuNet multi-face tracking + MediaPipe 468-point Face Landmarker tessellation fed into a 145×145 facial fatigue classifier.
- **Adaptive Sensor Fusion & Anti-False-Alarm Engine**: Dynamic `55% Eye + 45% Face` fusion with single-model takeover (yawning vs. eye closure), blink/spike duration filtering, head-pose misalignment (`LOOKING AWAY`) pause, bilateral/unilateral/droopy closure timers, and 30s abnormal episode tracking.
- **Universal Hardware Auto-Selector**: Automatically uses `TensorFlow CUDA`, `ONNX Runtime GPU (CUDA / DirectML / OpenVINO / CoreML)`, `OpenVINO GPU`, or `TensorFlow CPU`.

---

## Project Structure

```text
├── based_model/
│   ├── dav_my_model.keras                   # 145x145 Face Mesh drowsiness model
│   ├── fif_model_eyes.keras                 # 224x224 Eye state CNN model
│   └── merged_drowsiness_universal_gpu.py   # Standalone desktop OpenCV script
├── backend/
│   ├── engine.py                            # Thread-safe dual-model inference & per-session tracker
│   ├── alerts_store.py                      # Built-in SQLite alert history store
│   └── main.py                              # FastAPI REST + WebSocket + SPA static server
├── Frontend/                                # Vite + React + TypeScript + Tailwind glassmorphic UI
│   ├── src/                                 # Live Browser AI, Edge Cam MJPEG, & Simulation HUD
│   └── vercel.json                          # Native Vercel SPA config (optional split deploy)
├── requirements.txt                         # Python backend dependencies
├── run.py                                   # Cross-platform unified build + server launcher
├── start.ps1 / start.sh                     # One-command native setup & launch scripts
├── Procfile / render.yaml / .python-version # Native PaaS deployment configs (No Docker)
```

---

## Quick Start (Local — No Docker)

### Option A: One-Command Unified Launch
**Windows (PowerShell):**
```powershell
.\start.ps1
```

**Linux / macOS:**
```bash
chmod +x start.sh
./start.sh
```
Open **http://localhost:8000** — FastAPI serves both the compiled React UI and the live WebSocket AI engine.

*(Optional GPU acceleration inside `.venv`)*:
- **Windows (Any NVIDIA / AMD / Intel GPU via DirectML):** `.venv\Scripts\pip install onnxruntime-directml tf2onnx`
- **Linux (NVIDIA CUDA):** `.venv/bin/pip install "tensorflow[and-cuda]"`
- **Intel Integrated / Arc GPU:** `.venv/bin/pip install openvino`

### Option B: Split Dev Mode (Hot-Reload Frontend + Backend)
1. **Terminal 1 — Python AI Backend (Port 8000):**
   ```bash
   python -m venv .venv
   # Windows: .\.venv\Scripts\pip install -r requirements.txt
   # Linux/macOS: .venv/bin/pip install -r requirements.txt
   python run.py --api-only --reload
   ```
2. **Terminal 2 — Vite Dev Server (Port 5173, proxies `/api` & WebSockets to `:8000`):**
   ```bash
   cd Frontend
   npm install
   npm run dev
   ```

---

## Camera & Demo Modes in the UI

Switch modes anytime from the top bar:
1. **Browser AI (Default — Cloud & Local Ready)**: Captures webcam frames in the browser via `getUserMedia`, streams them over `/api/ws/detect` with single-frame backpressure, and renders live tracked AR bounding boxes, eye landmarks, and dual-model telemetry (toggle **AR HUD / CV2 HUD** in the live feed header to view either the glass AR overlay or the raw OpenCV 468-pt tessellation popup).
2. **Edge Cam**: Streams `/api/server-cam/stream.mjpg` directly from the host machine's `cv2.VideoCapture(0)` for local/embedded edge monitors.
3. **Simulate**: Interactive 5-scenario telemetry simulator (`Awake`, `Low`, `High`, `Microsleep`, `Looking Away`) via the bottom dock.

---

## Native Cloud Deployment (No Docker)

### 1. Single-Service Native Python Deploy (Render / Railway / VPS)
Everything deploys as a single native service (Node builds `Frontend/dist`, Python Uvicorn serves `/` + `/api/*`):
- **Render**: Connect repository -> Render automatically reads `render.yaml` (`runtime: python`):
  - **Build Command**: `pip install -r requirements.txt && cd Frontend && npm ci && npm run build`
  - **Start Command**: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
- **Railway / Heroku-style PaaS**: Uses `.python-version` (`3.11`), `requirements.txt`, and `Procfile` (`web: uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}`). Run `cd Frontend && npm ci && npm run build` in the build step to bundle the UI.

### 2. Split Frontend (Vercel / Netlify) + Native Python Backend
1. Deploy the Python backend (`requirements.txt` + `Procfile`) to Render, Railway, or a Linux/Windows VM.
2. Deploy `Frontend/` to **Vercel** or **Netlify**:
   - Root Directory: `Frontend`
   - Environment Variable: `VITE_API_BASE_URL=https://your-backend-domain.example.com`
   - *(Optional)* `VITE_SUPABASE_URL` & `VITE_SUPABASE_ANON_KEY` if using Supabase for alert history instead of the built-in backend SQLite store.
