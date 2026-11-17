"""SQLite access helpers.

WAL mode allows concurrent readers with a single writer across processes;
busy_timeout makes the loser of a write race wait instead of failing.
Connections run in autocommit mode (isolation_level=None); every state
mutation is a single statement, hence atomic.

Task states:
  uploading   accepting chunks
  published   verified and downloadable (terminal)
  failed      digest mismatch, publishing rejected (terminal)
  cancelling  cancel requested; chunk cleanup is pending or was interrupted
              (chunk upload and finalize are refused; cleanup can be retried)
  cancelled   all chunks and their DB rows removed (terminal)
"""
from __future__ import annotations

import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id            TEXT PRIMARY KEY,
    filename      TEXT NOT NULL,
    size          INTEGER NOT NULL,
    sha256        TEXT NOT NULL,
    chunk_size    INTEGER NOT NULL,
    total_chunks  INTEGER NOT NULL,
    state         TEXT NOT NULL DEFAULT 'uploading'
                  CHECK (state IN ('uploading', 'published', 'failed',
                                   'cancelling', 'cancelled')),
    created_at    TEXT NOT NULL,
    published_at  TEXT,
    cancelled_at  TEXT
);

CREATE TABLE IF NOT EXISTS chunks (
    task_id     TEXT NOT NULL REFERENCES tasks(id),
    chunk_index INTEGER NOT NULL,
    sha256      TEXT NOT NULL,
    size        INTEGER NOT NULL,
    PRIMARY KEY (task_id, chunk_index)
);
"""

# CHECK constraint of databases created before cancellation existed.
_LEGACY_CHECK = "state IN ('uploading', 'published', 'failed')"
_NEW_CHECK = (
    "state IN ('uploading', 'published', 'failed',"
    " 'cancelling', 'cancelled')"
)


def connect(db_path) -> sqlite3.Connection:
    conn = sqlite3.connect(
        str(db_path), timeout=30.0, isolation_level=None, check_same_thread=False
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=FULL")
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db(db_path) -> None:
    conn = connect(db_path)
    try:
        conn.executescript(SCHEMA)
        _migrate(conn)
    finally:
        conn.close()


def _migrate(conn: sqlite3.Connection) -> None:
    """Upgrade a pre-cancellation database in place.

    SQLite cannot alter a CHECK constraint, so the tasks table is rebuilt
    via the classic 12-step rename/copy/swap inside a transaction. The
    chunks table references tasks(id), which never changes.
    """
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(tasks)")}
    sql = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='tasks'"
    ).fetchone()["sql"]
    needs_check = _LEGACY_CHECK in sql and _NEW_CHECK not in sql
    needs_column = "cancelled_at" not in cols
    if not needs_check and not needs_column:
        return

    conn.execute("PRAGMA foreign_keys=OFF")
    try:
        conn.execute("BEGIN IMMEDIATE")
        if needs_check:
            conn.execute("ALTER TABLE tasks RENAME TO tasks_legacy")
            conn.execute(
                "CREATE TABLE tasks ("
                "id TEXT PRIMARY KEY, filename TEXT NOT NULL,"
                " size INTEGER NOT NULL, sha256 TEXT NOT NULL,"
                " chunk_size INTEGER NOT NULL, total_chunks INTEGER NOT NULL,"
                " state TEXT NOT NULL DEFAULT 'uploading' CHECK (" + _NEW_CHECK + "),"
                " created_at TEXT NOT NULL, published_at TEXT, cancelled_at TEXT)"
            )
            select_cols = (
                "id, filename, size, sha256, chunk_size, total_chunks, state,"
                " created_at, published_at"
            )
            if needs_column:
                select_cols += ", NULL"
            conn.execute(
                f"INSERT INTO tasks SELECT {select_cols} FROM tasks_legacy"
            )
            conn.execute("DROP TABLE tasks_legacy")
        else:
            # Newer CHECK already in place; only the column is missing.
            conn.execute("ALTER TABLE tasks ADD COLUMN cancelled_at TEXT")
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.execute("PRAGMA foreign_keys=ON")
