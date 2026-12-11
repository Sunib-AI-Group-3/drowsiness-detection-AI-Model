import asyncio
import base64
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Literal, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.alerts_store import alerts_store
from backend.engine import TrackerSession, engine

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIST = Path(
    os.environ.get("VIGILAI_FRONTEND_DIST", str(ROOT_DIR / "Frontend" / "dist"))
).resolve()


class AlertCreate(BaseModel):
    type: Literal["HIGH DROWSINESS", "SUSPECTED MICROSLEEP"]
    score: float = Field(..., ge=0.0, le=100.0)
    duration_seconds: float = Field(..., ge=0.0)


# =========================================================
# OPTIONAL ON-DEMAND LOCAL/EDGE SERVER CAMERA BROADCASTER
# =========================================================


class ServerCameraManager:
    """On-demand OpenCV webcam manager. Opens camera only while subscribers exist."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._latest_jpeg: Optional[bytes] = None
        self._latest_telemetry: Optional[Dict[str, Any]] = None
        self._frame_seq = 0
        self._error: Optional[str] = None
        self._cond = threading.Condition()

    def subscribe(self) -> None:
        with self._lock:
            self._subscribers += 1
            if not self._running:
                self._running = True
                self._error = None
                self._thread = threading.Thread(target=self._loop, daemon=True)
                self._thread.start()

    def unsubscribe(self) -> None:
        with self._lock:
            self._subscribers = max(0, self._subscribers - 1)
            if self._subscribers == 0:
                self._running = False
                with self._cond:
                    self._cond.notify_all()

    def _loop(self) -> None:
        cam_index = int(os.environ.get("VIGILAI_CAMERA_INDEX", "0"))
        cap = cv2.VideoCapture(cam_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            with self._cond:
                self._error = f"Server camera (index {cam_index}) unavailable on this host."
                self._running = False
                self._cond.notify_all()
            cap.release()
            return

        session = TrackerSession()
        target_dt = 1.0 / 16.0

        try:
            while True:
                with self._lock:
                    if not self._running or self._subscribers <= 0:
                        break

                t0 = time.monotonic()
                ret, frame = cap.read()
                if not ret or frame is None:
                    time.sleep(0.05)
                    continue

                telemetry, annotated = engine.process_frame(
                    frame, session, mirror=True, annotate=True
                )
                out_img = annotated if annotated is not None else frame
                ok, buf = cv2.imencode(".jpg", out_img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok:
                    with self._cond:
                        self._latest_jpeg = buf.tobytes()
                        self._latest_telemetry = telemetry
                        self._frame_seq += 1
                        self._cond.notify_all()

                elapsed = time.monotonic() - t0
                if elapsed < target_dt:
                    time.sleep(target_dt - elapsed)
        finally:
            cap.release()
            with self._cond:
                self._running = False
                self._cond.notify_all()

    def wait_for_frame(self, last_seq: int, timeout: float = 1.0):
        with self._cond:
            if self._frame_seq == last_seq and self._error is None and self._running:
                self._cond.wait(timeout=timeout)
            return self._frame_seq, self._latest_jpeg, self._latest_telemetry, self._error


server_cam = ServerCameraManager()


# =========================================================
# FASTAPI LIFESPAN & APP CONFIGURATION
# =========================================================


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await asyncio.to_thread(engine.initialize)
    yield
    engine.close()


app = FastAPI(
    title="VigilAI Drowsiness Detection API",
    version="1.0.0",
    description="Dual-Model Eye CNN + 468-pt Face Mesh Drowsiness Monitor Backend",
    lifespan=lifespan,
)

cors_origins_env = os.environ.get("VIGILAI_CORS_ORIGINS", "*")
allow_origins = (
    ["*"]
    if cors_origins_env.strip() == "*"
    else [o.strip() for o in cors_origins_env.split(",") if o.strip()]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _decode_image_bytes(raw_bytes: bytes) -> Optional[np.ndarray]:
    if not raw_bytes:
        return None
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


# =========================================================
# REST & WEBSOCKET API ROUTES
# =========================================================


@app.get("/api/health")
async def health_check():
    return {
        "status": "ok",
        "ready": engine.ready,
        "backend": engine.backend_label,
        "frontend_bundled": FRONTEND_DIST.exists(),
    }


@app.post("/api/detect")
async def detect_single_frame(
    file: UploadFile = File(...),
    mirror: bool = Query(True, description="Mirror image horizontally like selfie webcam"),
    annotate: bool = Query(False, description="Include base64 annotated JPEG frame"),
):
    data = await file.read()
    frame = _decode_image_bytes(data)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image payload.")

    session = TrackerSession()
    telemetry, annotated = await asyncio.to_thread(
        engine.process_frame, frame, session, mirror, annotate
    )
    if annotate and annotated is not None:
        ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            telemetry["annotatedFrame"] = (
                "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
            )
    return telemetry


@app.websocket("/api/ws/detect")
async def ws_detect(websocket: WebSocket):
    """
    Real-time browser webcam inference WebSocket.
    Accepts binary JPEG frames (or JSON commands / base64 frames) and returns live telemetry JSON.
    """
    await websocket.accept()
    session = TrackerSession()
    mirror = True
    annotate = False

    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            frame_bytes: Optional[bytes] = None
            if message.get("bytes") is not None:
                frame_bytes = message["bytes"]
            elif message.get("text") is not None:
                txt = message["text"]
                try:
                    payload = json.loads(txt)
                except json.JSONDecodeError:
                    continue

                cmd = payload.get("type")
                if cmd == "config":
                    mirror = bool(payload.get("mirror", mirror))
                    annotate = bool(payload.get("annotate", annotate))
                    await websocket.send_json(
                        {"type": "ack", "mirror": mirror, "annotate": annotate, "backend": engine.backend_label}
                    )
                    continue
                if cmd == "reset":
                    session.reset()
                    await websocket.send_json({"type": "reset_ack"})
                    continue
                if cmd == "ping":
                    await websocket.send_json({"type": "pong", "ts": payload.get("ts")})
                    continue

                b64 = payload.get("frame")
                if isinstance(b64, str):
                    if "," in b64:
                        b64 = b64.split(",", 1)[1]
                    frame_bytes = base64.b64decode(b64)

            if not frame_bytes:
                continue

            frame = _decode_image_bytes(frame_bytes)
            if frame is None:
                continue

            telemetry, annotated = await asyncio.to_thread(
                engine.process_frame, frame, session, mirror, annotate
            )
            if annotate and annotated is not None:
                ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
                if ok:
                    telemetry["annotatedFrame"] = (
                        "data:image/jpeg;base64,"
                        + base64.b64encode(buf.tobytes()).decode("ascii")
                    )

            await websocket.send_json(telemetry)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await websocket.close(code=1011, reason=str(exc)[:120])
        except Exception:
            pass


@app.get("/api/server-cam/stream.mjpg")
def server_cam_mjpeg():
    """MJPEG annotated stream from the host machine's OpenCV VideoCapture."""

    def generate():
        server_cam.subscribe()
        last_seq = -1
        try:
            while True:
                seq, jpg, _, err = server_cam.wait_for_frame(last_seq, timeout=1.5)
                if err:
                    break
                if jpg is not None and seq != last_seq:
                    last_seq = seq
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                    )
        finally:
            server_cam.unsubscribe()

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.websocket("/api/ws/server-cam")
async def ws_server_cam(websocket: WebSocket):
    """Pushes synchronized JSON telemetry while server-cam mode is active."""
    await websocket.accept()
    server_cam.subscribe()
    last_seq = -1
    try:
        while True:
            seq, _, telemetry, err = await asyncio.to_thread(
                server_cam.wait_for_frame, last_seq, 1.0
            )
            if err:
                await websocket.send_json({"type": "error", "message": err})
                break
            if telemetry is not None and seq != last_seq:
                last_seq = seq
                await websocket.send_json(telemetry)
            await asyncio.sleep(0.01)
    except WebSocketDisconnect:
        pass
    finally:
        server_cam.unsubscribe()


@app.get("/api/alerts")
async def get_alerts(limit: int = Query(50, ge=1, le=200)):
    return alerts_store.list_alerts(limit=limit)


@app.post("/api/alerts")
async def create_alert(payload: AlertCreate):
    return alerts_store.add_alert(
        alert_type=payload.type,
        score=payload.score,
        duration_seconds=payload.duration_seconds,
    )


@app.delete("/api/alerts")
async def clear_all_alerts():
    alerts_store.clear_alerts()
    return {"cleared": True}


# =========================================================
# STATIC SPA SERVING (Single-Service Production Deployment)
# =========================================================

if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            return JSONResponse({"detail": "Not Found"}, status_code=404)
        candidate = (FRONTEND_DIST / full_path).resolve()
        if (
            full_path
            and candidate.is_file()
            and str(candidate).startswith(str(FRONTEND_DIST))
        ):
            return FileResponse(str(candidate))
        index_html = FRONTEND_DIST / "index.html"
        if index_html.exists():
            return FileResponse(str(index_html))
        return JSONResponse({"detail": "Frontend build not found"}, status_code=404)
