import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("VIGILAI_DATA_DIR", str(ROOT_DIR / "backend" / "data")))
DB_PATH = DATA_DIR / "alerts.db"


class AlertsStore:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS alert_history (
                        id TEXT PRIMARY KEY,
                        type TEXT NOT NULL,
                        score REAL NOT NULL,
                        duration_seconds REAL NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                conn.commit()

    def list_alerts(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT id, type, score, duration_seconds, created_at
                    FROM alert_history
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
                return [dict(r) for r in rows]

    def add_alert(self, alert_type: str, score: float, duration_seconds: float) -> Dict[str, Any]:
        record = {
            "id": str(uuid.uuid4()),
            "type": alert_type,
            "score": float(score),
            "duration_seconds": float(duration_seconds),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO alert_history (id, type, score, duration_seconds, created_at)
                    VALUES (:id, :type, :score, :duration_seconds, :created_at)
                    """,
                    record,
                )
                conn.commit()
        return record

    def clear_alerts(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute("DELETE FROM alert_history")
                conn.commit()


alerts_store = AlertsStore()
