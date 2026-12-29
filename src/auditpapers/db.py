"""Database access: one thin layer over SQLite and PostgreSQL.

SQLite needs no service and backs development, tests and CI.
PostgreSQL is the production target. The SQL in ``sql/core`` is written in the
subset both accept; dialect-specific guards live in ``sql/sqlite`` and
``sql/postgres``.

Two SQLite settings belong to the connection, and the guards rely on both: foreign keys,
and recursive triggers. Without the second, REPLACE and INSERT OR REPLACE delete the row
in their way without firing its delete guard, so one statement rewrites an approved
decision or the audit log. Every ``Database`` sets both; a raw ``sqlite3`` connection to
the same file must set them too (``PRAGMA foreign_keys = ON; PRAGMA recursive_triggers =
ON``). PostgreSQL has no REPLACE: its INSERT ... ON CONFLICT DO UPDATE meets the update
guards.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .hashing import sha256_text_normalized
from .ids import utcnow

SQL_DIR = Path(__file__).parent / "sql"
HOME_FILE = "auditpapers.sqlite"
# What `database_url` gives when AUDITPAPERS_DB_URL names no database. The commands and the
# session hook read it as "none was named" and open the file of their home (`home_url`);
# only a `Database()` built with no address, outside them, opens this path as written.
DEFAULT_URL = f"sqlite:///var/{HOME_FILE}"


def database_url() -> str:
    return os.environ.get("AUDITPAPERS_DB_URL", DEFAULT_URL)


def home_file(home: str | Path) -> Path:
    """The SQLite file of a home (AUDITPAPERS_HOME, by default `var`): `<home>/auditpapers.sqlite`.

    Which database a command opens: this file of its home, unless AUDITPAPERS_DB_URL names
    another (`cli._db_url`; the session hook follows the same rule for a hook started by hand).
    """
    return Path(home) / HOME_FILE


def home_url(home: str | Path) -> str:
    """The address of a home's own database (`home_file`), as `connect` takes it."""
    return f"sqlite:///{home_file(home).as_posix()}"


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
            # The delete a REPLACE implies fires the delete guards only with this on.
            self._conn.execute("PRAGMA recursive_triggers = ON")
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
        """The statement as the driver takes it: PostgreSQL marks a parameter with ``%s``.

        Every ``?`` is replaced, also one inside a quoted text, and the driver then reads any ``%`` as a
        parameter mark: SQL text holds no literal ``?`` or ``%``, and a LIKE pattern travels as a
        parameter (tests/test_postgres.py looks for one in the source).
        """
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
                # SQLite may have ended the transaction itself (a full disk, an I/O error); the
                # ROLLBACK must not put its own error in place of the body's.
                self._rollback_quietly()
            else:
                self._conn.execute(f"ROLLBACK TO SAVEPOINT sp_{self._depth}")
                self._conn.execute(f"RELEASE SAVEPOINT sp_{self._depth}")
            raise
        else:
            self._depth -= 1
            if self._depth == 0:
                try:
                    self._conn.execute("COMMIT")
                except BaseException:
                    # A COMMIT that fails (the file held by a reader past the busy timeout, a full
                    # disk) leaves SQLite's transaction open. Close it, so that the next tx() starts
                    # one of its own and the locks are let go; the write is lost and says so.
                    self._rollback_quietly()
                    raise
            else:
                self._conn.execute(f"RELEASE SAVEPOINT sp_{self._depth}")

    def _rollback_quietly(self) -> None:
        # A ROLLBACK that finds nothing to undo is no news: the caller raises the first error.
        with contextlib.suppress(Exception):
            self._conn.execute("ROLLBACK")

    # -- migrations ---------------------------------------------------------
    def migrate(self) -> list[str]:
        """Apply pending migrations in order. Returns the names applied now.

        Each file and its row in ``schema_migration`` are one transaction: a file that fails
        part way leaves nothing behind and is applied whole once it is fixed. On SQLite the
        BEGIN is inside the script, because ``executescript`` commits a transaction opened
        before it.

        Order: every pending file of ``core`` by name, then every pending file of the dialect by name;
        the numbers are shared across the folders by convention only. So on a new database a core file
        runs before any guard, and on a database that exists it runs after every guard applied earlier:
        a core file is written to work in both orders, and tests/test_coretests_history.py is where the
        second order is rehearsed.
        ``sql/README.md`` says what the numbers pair and which definition is in force when a later
        file replaced an earlier one.
        """
        if self._depth:
            raise RuntimeError("migrations run on their own, outside any transaction")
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
            record = ("INSERT INTO schema_migration (name, sha256, applied_at) VALUES (?, ?, ?)",
                      (name, digest, utcnow()))
            if self.dialect == "sqlite":
                try:
                    self._conn.executescript("BEGIN IMMEDIATE;\n" + text)
                    self.execute(*record)
                    self._conn.execute("COMMIT")
                except BaseException:
                    if self._conn.in_transaction:
                        self._rollback_quietly()
                    raise
            else:
                with self.tx():
                    self._conn.execute(text)
                    self.execute(*record)
            applied.append(name)
        return applied

    def close(self) -> None:
        self._conn.close()


def connect(url: str | None = None, migrate: bool = True) -> Database:
    database = Database(url)
    if migrate:
        database.migrate()
    return database
