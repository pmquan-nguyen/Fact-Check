"""SQLite storage: check history, the 24 h page cache and user feedback."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS checks (
    id TEXT PRIMARY KEY, created_at TEXT NOT NULL, hypothesis TEXT NOT NULL,
    language TEXT NOT NULL, answer TEXT NOT NULL, confidence REAL, result TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS checks_created ON checks(created_at);
CREATE TABLE IF NOT EXISTS pages (
    url_hash TEXT PRIMARY KEY, url TEXT NOT NULL, fetched_at REAL NOT NULL,
    title TEXT, published TEXT, text TEXT);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT, check_id TEXT NOT NULL, agree INTEGER NOT NULL,
    note TEXT, created_at TEXT NOT NULL);
"""


def url_hash(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()


class Store:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    # --- page cache -------------------------------------------------------
    def get_page(self, url: str, max_age_s: float) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM pages WHERE url_hash=?", (url_hash(url),)).fetchone()
        if row is None or time.time() - row["fetched_at"] > max_age_s:
            return None
        return dict(row)

    def put_page(self, url: str, title: str, published: str | None, text: str,
                 fetched_at: float | None = None) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO pages VALUES (?,?,?,?,?,?)",
                (url_hash(url), url, fetched_at or time.time(), title, published, text))
            self._conn.commit()

    def prune_pages(self, max_age_s: float) -> int:
        """Delete cached page text older than the cache window (only snippets live longer)."""
        with self._lock:
            cur = self._conn.execute("DELETE FROM pages WHERE fetched_at < ?", (time.time() - max_age_s,))
            self._conn.commit()
            return cur.rowcount

    # --- history ------------------------------------------------------------
    def save_check(self, result: dict) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO checks VALUES (?,?,?,?,?,?,?)",
                (result["id"], result["created_at"], result["hypothesis"], result["language"],
                 result["answer"], result["confidence"], json.dumps(result, ensure_ascii=False)))
            self._conn.commit()

    def get_check(self, check_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT result FROM checks WHERE id=?", (check_id,)).fetchone()
        return json.loads(row["result"]) if row else None

    def list_checks(self, limit: int = 50, offset: int = 0) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, created_at, hypothesis, language, answer, confidence FROM checks "
                "ORDER BY created_at DESC LIMIT ? OFFSET ?", (limit, offset)).fetchall()
        return [dict(r) for r in rows]

    # --- feedback -----------------------------------------------------------
    def add_feedback(self, check_id: str, agree: bool, note: str | None, created_at: str) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO feedback (check_id, agree, note, created_at) VALUES (?,?,?,?)",
                (check_id, int(agree), note, created_at))
            self._conn.commit()
            return int(cur.lastrowid)

    def feedback_for(self, check_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT agree, note, created_at FROM feedback WHERE check_id=? ORDER BY id",
                (check_id,)).fetchall()
        return [dict(r) for r in rows]
