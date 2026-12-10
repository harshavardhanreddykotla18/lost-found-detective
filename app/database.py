"""Dual-environment SQLite database layer for Lost & Found Detective."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from typing import Iterator


def _is_dir_writable(path: str) -> bool:
    """Return True if the directory is writable in the current environment."""
    if not os.access(path, os.W_OK):
        return False
    probe = os.path.join(path, ".write_probe")
    try:
        with open(probe, "wb") as fh:
            fh.write(b"")
        os.remove(probe)
        return True
    except OSError:
        return False


def get_db_path() -> str:
    """Resolve SQLite database path for Vercel/serverless or local/Cloud Run."""
    override = os.getenv("DB_PATH")
    if override:
        return override

    if os.getenv("VERCEL") or not _is_dir_writable(os.getcwd()):
        return "/tmp/lost_found.db"

    return os.path.abspath("./lost_found.db")


def get_connection() -> sqlite3.Connection:
    """Create a configured SQLite connection with safe WAL pragma."""
    db_path = get_db_path()
    parent = os.path.dirname(db_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    conn = sqlite3.connect(db_path, timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row

    try:
        conn.execute("PRAGMA busy_timeout=5000;")
    except sqlite3.Error:
        pass

    try:
        conn.execute("PRAGMA journal_mode=WAL;")
    except sqlite3.Error:
        pass

    try:
        conn.execute("PRAGMA foreign_keys=ON;")
    except sqlite3.Error:
        pass

    return conn


@contextmanager
def db_session() -> Iterator[sqlite3.Connection]:
    """Context manager yielding a committed/rolled-back SQLite connection."""
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Initialize database tables and indexes if they do not already exist."""
    with db_session() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                item_type TEXT NOT NULL CHECK(item_type IN ('lost', 'found')),
                title TEXT NOT NULL,
                description TEXT NOT NULL,
                location TEXT NOT NULL,
                latitude REAL,
                longitude REAL,
                event_time TEXT NOT NULL,
                secret_detail TEXT NOT NULL DEFAULT '',
                contact_info TEXT NOT NULL,
                delete_pin TEXT NOT NULL,
                photo_data TEXT,
                photo_mime TEXT,
                attributes_json TEXT NOT NULL DEFAULT '{}',
                is_demo INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'open',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS matches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                lost_item_id INTEGER NOT NULL,
                found_item_id INTEGER NOT NULL,
                overall_score INTEGER NOT NULL,
                semantic_score INTEGER NOT NULL,
                location_score INTEGER NOT NULL,
                time_score INTEGER NOT NULL,
                reasoning TEXT NOT NULL,
                challenge_question TEXT NOT NULL,
                failed_attempts INTEGER NOT NULL DEFAULT 0,
                is_locked INTEGER NOT NULL DEFAULT 0,
                is_verified INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                UNIQUE(lost_item_id, found_item_id),
                FOREIGN KEY(lost_item_id) REFERENCES items(id) ON DELETE CASCADE,
                FOREIGN KEY(found_item_id) REFERENCES items(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_items_type ON items(item_type, created_at DESC)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_matches_score ON matches(overall_score DESC)"
        )
