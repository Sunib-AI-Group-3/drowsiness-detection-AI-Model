"""
Native launcher for VigilAI (Frontend + Dual-Model FastAPI Backend).

Usage:
  python run.py              # Builds Frontend (if needed) and starts unified server on port 8000
  python run.py --rebuild    # Forces fresh npm run build before starting server
  python run.py --port 8080  # Custom port
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import uvicorn

ROOT_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT_DIR / "Frontend"
DIST_DIR = FRONTEND_DIR / "dist"


def build_frontend(force: bool = False) -> None:
    if DIST_DIR.exists() and not force:
        return

    npm_bin = shutil.which("npm")
    if not npm_bin:
        print("[WARN] 'npm' not found on PATH; skipping frontend build (API-only mode).")
        return

    if not (FRONTEND_DIR / "node_modules").exists():
        print("[VigilAI] Installing frontend dependencies (npm install)...")
        subprocess.run([npm_bin, "install"], cwd=str(FRONTEND_DIR), check=True)

    print("[VigilAI] Building production frontend (npm run build)...")
    subprocess.run([npm_bin, "run", "build"], cwd=str(FRONTEND_DIR), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VigilAI Drowsiness Monitor")
    parser.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild Frontend/dist")
    parser.add_argument("--api-only", action="store_true", help="Skip frontend build check")
    parser.add_argument("--reload", action="store_true", help="Enable Uvicorn auto-reload")
    args = parser.parse_args()

    if not args.api_only:
        build_frontend(force=args.rebuild)

    print(f"[VigilAI] Starting server at http://localhost:{args.port}")
    uvicorn.run(
        "backend.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
