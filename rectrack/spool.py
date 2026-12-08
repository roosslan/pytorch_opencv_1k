"""Дисковая очередь строк ClickHouse с подтверждением после вставки."""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from uuid import UUID

_COLUMN_DECODERS = {
    "ts": datetime.fromisoformat,
    "captured_at": datetime.fromisoformat,
    "last_seen": datetime.fromisoformat,
    "session_id": UUID,
    "track_uid": UUID,
}


class ClickHouseSpool:
    def __init__(self, path: Path, destination: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._destination = destination
        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS pending (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    destination TEXT NOT NULL,
                    table_name TEXT NOT NULL,
                    payload TEXT NOT NULL
                )
            """)
            db.execute("""
                CREATE INDEX IF NOT EXISTS pending_destination
                ON pending (destination, id)
            """)

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self._path)
        try:
            with db:
                yield db
        finally:
            db.close()

    def add(self, rows):
        with self._connect() as db:
            db.executemany(
                "INSERT INTO pending (destination, table_name, payload) VALUES (?, ?, ?)",
                (
                    (self._destination, table, json.dumps(row, default=str))
                    for table, row in rows
                ),
            )

    def pending(self) -> int:
        with self._connect() as db:
            return db.execute(
                "SELECT count(*) FROM pending WHERE destination = ?", (self._destination,)
            ).fetchone()[0]

    def watermark(self) -> int:
        with self._connect() as db:
            return db.execute(
                "SELECT coalesce(max(id), 0) FROM pending WHERE destination = ?",
                (self._destination,),
            ).fetchone()[0]

    def batch(self, watermark, limit, columns):
        with self._connect() as db:
            records = db.execute(
                """
                SELECT id, table_name, payload FROM pending
                WHERE destination = ? AND id <= ? ORDER BY id LIMIT ?
                """,
                (self._destination, watermark, limit),
            ).fetchall()
        batches = {}
        for record_id, table, payload in records:
            ids, rows = batches.setdefault(table, ([], []))
            row = json.loads(payload)
            for index, column in enumerate(columns[table]):
                if column in _COLUMN_DECODERS:
                    row[index] = _COLUMN_DECODERS[column](row[index])
            ids.append((record_id,))
            rows.append(row)
        return batches

    def acknowledge(self, ids):
        with self._connect() as db:
            db.executemany("DELETE FROM pending WHERE id = ?", ids)
