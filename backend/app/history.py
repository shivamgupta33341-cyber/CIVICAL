"""SQLite-backed scan history storage for CIVICAL."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
from typing import Any

import cv2
import numpy as np


def _resolve_db_path() -> Path:
    default_dir = Path(__file__).resolve().parent
    if not (os.getenv("VERCEL") or os.getenv("RENDER")) and os.access(default_dir, os.W_OK):
        return default_dir / "civical_history.db"
    runtime_dir = Path(tempfile.gettempdir()) / "civical_data"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    return runtime_dir / "civical_history.db"


DB_PATH = _resolve_db_path()
_DB_LOCK = threading.Lock()


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_history_db() -> None:
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scan_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    scan_type TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    detector TEXT,
                    model_mode TEXT,
                    fake_score REAL,
                    xception_score REAL,
                    efficientnet_score REAL,
                    verdict TEXT,
                    confidence TEXT,
                    faces_detected INTEGER DEFAULT 0,
                    faces_analyzed INTEGER DEFAULT 0,
                    thumbnail TEXT,
                    details_json TEXT
                )
                """
            )
            conn.commit()
        finally:
            conn.close()


def make_thumbnail_data_url(image_bgr: np.ndarray | None, max_width: int = 160) -> str | None:
    if image_bgr is None or image_bgr.size == 0:
        return None
    h, w = image_bgr.shape[:2]
    scale = min(1.0, max_width / max(h, w))
    resized = (
        cv2.resize(
            image_bgr,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        if scale < 1.0
        else image_bgr
    )
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    if not ok:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def record_scan(
    *,
    scan_type: str,
    filename: str,
    detector: str | None = None,
    model_mode: str | None = None,
    fake_score: float | None = None,
    xception_score: float | None = None,
    efficientnet_score: float | None = None,
    verdict: str | None = None,
    confidence: str | None = None,
    faces_detected: int = 0,
    faces_analyzed: int = 0,
    thumbnail: str | None = None,
    details: dict[str, Any] | None = None,
) -> int:
    init_history_db()
    created_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    details_str = json.dumps(details or {}, default=str)[:8000]

    with _DB_LOCK:
        conn = _connect()
        try:
            cur = conn.execute(
                """
                INSERT INTO scan_history (
                    created_at, scan_type, filename, detector, model_mode,
                    fake_score, xception_score, efficientnet_score,
                    verdict, confidence, faces_detected, faces_analyzed,
                    thumbnail, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    scan_type,
                    filename[:255],
                    detector,
                    model_mode,
                    fake_score,
                    xception_score,
                    efficientnet_score,
                    verdict,
                    confidence,
                    int(faces_detected),
                    int(faces_analyzed),
                    thumbnail,
                    details_str,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)
        finally:
            conn.close()


def list_history(
    *,
    limit: int = 100,
    scan_type: str | None = None,
    verdict: str | None = None,
) -> dict[str, Any]:
    init_history_db()
    limit = max(1, min(500, int(limit)))
    clauses = []
    params: list[Any] = []
    if scan_type and scan_type != "all":
        clauses.append("scan_type = ?")
        params.append(scan_type)
    if verdict and verdict != "all":
        clauses.append("verdict = ?")
        params.append(verdict)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    with _DB_LOCK:
        conn = _connect()
        try:
            rows = conn.execute(
                f"""
                SELECT id, created_at, scan_type, filename, detector, model_mode,
                       fake_score, xception_score, efficientnet_score,
                       verdict, confidence, faces_detected, faces_analyzed,
                       thumbnail, details_json
                FROM scan_history
                {where_sql}
                ORDER BY id DESC
                LIMIT ?
                """,
                [*params, limit],
            ).fetchall()

            all_stats = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN verdict = 'Likely Fake' THEN 1 ELSE 0 END) AS fake_count,
                    SUM(CASE WHEN verdict = 'Likely Real' THEN 1 ELSE 0 END) AS real_count,
                    SUM(CASE WHEN verdict = 'Uncertain' THEN 1 ELSE 0 END) AS uncertain_count,
                    AVG(fake_score) AS avg_fake_score
                FROM scan_history
                """
            ).fetchone()
        finally:
            conn.close()

    items = []
    for row in rows:
        item = dict(row)
        raw_details = item.pop("details_json", None)
        try:
            item["details"] = json.loads(raw_details) if raw_details else {}
        except json.JSONDecodeError:
            item["details"] = {}
        items.append(item)

    return {
        "items": items,
        "summary": {
            "total": int(all_stats["total"] or 0),
            "fake_count": int(all_stats["fake_count"] or 0),
            "real_count": int(all_stats["real_count"] or 0),
            "uncertain_count": int(all_stats["uncertain_count"] or 0),
            "avg_fake_score": (
                round(float(all_stats["avg_fake_score"]), 2)
                if all_stats["avg_fake_score"] is not None
                else None
            ),
        },
    }


def delete_history_entry(entry_id: int) -> bool:
    init_history_db()
    with _DB_LOCK:
        conn = _connect()
        try:
            cur = conn.execute("DELETE FROM scan_history WHERE id = ?", (int(entry_id),))
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()


def clear_history() -> int:
    init_history_db()
    with _DB_LOCK:
        conn = _connect()
        try:
            cur = conn.execute("DELETE FROM scan_history")
            conn.commit()
            return int(cur.rowcount)
        finally:
            conn.close()
