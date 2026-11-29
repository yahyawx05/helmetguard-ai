import sqlite3
from contextlib import closing

FIELDS = ("event_id", "timestamp", "session_id", "track_id", "helmet_status", "confidence",
          "event_type", "source_ms", "confirmation_ms")


class EventStore:
    def __init__(self, path):
        self.path = path
        with closing(self.connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, session_id TEXT NOT NULL,
                    track_id INTEGER NOT NULL, helmet_status TEXT NOT NULL, confidence REAL NOT NULL,
                    event_type TEXT NOT NULL, source_ms INTEGER NOT NULL, confirmation_ms REAL NOT NULL,
                    UNIQUE(session_id, track_id)
                )
            """)

    def connect(self):
        db = sqlite3.connect(self.path, timeout=2)
        db.row_factory = sqlite3.Row
        return db

    def save(self, event):
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                tuple(event[field] for field in FIELDS),
            )

    def list(self, limit, session_id=None):
        query = "SELECT * FROM events"
        args = []
        if session_id:
            query += " WHERE session_id = ?"
            args.append(session_id)
        query += " ORDER BY timestamp DESC, rowid DESC LIMIT ?"
        args.append(limit)
        with closing(self.connect()) as db:
            return [dict(row) for row in db.execute(query, args)]
