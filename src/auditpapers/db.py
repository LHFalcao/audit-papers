"""Database access: one thin layer over SQLite and PostgreSQL.

SQLite needs no service and backs development, tests and CI.
PostgreSQL is the production target. The SQL in ``sql/core`` is written in the
subset both accept; dialect-specific guards live in ``sql/sqlite`` and
``sql/postgres``.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .hashing import sha256_text_normalized
from .ids import utcnow

SQL_DIR = Path(__file__).parent / "sql"
DEFAULT_URL = "sqlite:///var/auditpapers.sqlite"


def database_url() -> str:
    return os.environ.get("AUDITPAPERS_DB_URL", DEFAULT_URL)


class Database:
    def __init__(self, url: str | None = None):
        self.url = url or database_url()
        self._depth = 0
        if self.url.startswith("sqlite:///"):
            path = self.url[len("sqlite:///"):]
            if path != ":memory:":
                Path(path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(path, isolation_level=None)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA foreign_keys = ON")
            self.dialect = "sqlite"
        elif self.url.startswith(("postgresql://", "postgres://")):
            import psycopg  # optional dependency: pip install 'auditpapers[postgres]'
            from psycopg.rows import dict_row

            self._conn = psycopg.connect(self.url, autocommit=True, row_factory=dict_row)
            self.dialect = "postgres"
        else:
            raise ValueError("database URL must start with sqlite:/// or postgresql://")

    # -- statements ---------------------------------------------------------
    def _sql(self, sql: str) -> str:
        return sql if self.dialect == "sqlite" else sql.replace("?", "%s")

    def execute(self, sql: str, params: Sequence[Any] = ()) -> int:
        cursor = self._conn.execute(self._sql(sql), tuple(params))
        return cursor.rowcount

    def query(self, sql: str, params: Sequence[Any] = ()) -> list[dict]:
        cursor = self._conn.execute(self._sql(sql), tuple(params))
        return [dict(row) for row in cursor.fetchall()]

    def one(self, sql: str, params: Sequence[Any] = ()) -> dict | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    # -- transactions -------------------------------------------------------
    @contextmanager
    def tx(self) -> Iterator[Database]:
        """Transaction; nested calls become savepoints."""
        if self._depth == 0:
            self._conn.execute("BEGIN IMMEDIATE" if self.dialect == "sqlite" else "BEGIN")
        else:
            self._conn.execute(f"SAVEPOINT sp_{self._depth}")
        self._depth += 1
        try:
            yield self
        except BaseException:
            self._depth -= 1
            if self._depth == 0:
                self._conn.execute("ROLLBACK")
            else:
                self._conn.execute(f"ROLLBACK TO SAVEPOINT sp_{self._depth}")
                self._conn.execute(f"RELEASE SAVEPOINT sp_{self._depth}")
            raise
        else:
            self._depth -= 1
            if self._depth == 0:
                self._conn.execute("COMMIT")
            else:
                self._conn.execute(f"RELEASE SAVEPOINT sp_{self._depth}")

    # -- migrations ---------------------------------------------------------
    def migrate(self) -> list[str]:
        """Apply pending migrations in order. Returns the names applied now."""
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migration "
            "(name TEXT PRIMARY KEY, sha256 TEXT NOT NULL, applied_at TEXT NOT NULL)"
        )
        done = {row["name"]: row["sha256"] for row in self.query("SELECT name, sha256 FROM schema_migration")}
        files = sorted((SQL_DIR / "core").glob("*.sql")) + sorted((SQL_DIR / self.dialect).glob("*.sql"))
        applied = []
        for path in files:
            name = f"{path.parent.name}/{path.name}"
            text = path.read_text(encoding="utf-8")
            digest = sha256_text_normalized(text)
            if name in done:
                if done[name] != digest:
                    raise RuntimeError(
                        f"migration {name} changed after it was applied; add a new file instead"
                    )
                continue
            if self.dialect == "sqlite":
                self._conn.executescript(text)
            else:
                self._conn.execute(text)
            self.execute(
                "INSERT INTO schema_migration (name, sha256, applied_at) VALUES (?, ?, ?)",
                (name, digest, utcnow()),
            )
            applied.append(name)
        return applied

    def close(self) -> None:
        self._conn.close()


def connect(url: str | None = None, migrate: bool = True) -> Database:
    database = Database(url)
    if migrate:
        database.migrate()
    return database
