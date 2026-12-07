"""A stand-in for a PyMySQL connection, for unit tests that must not need MySQL.

Statements are recorded with whitespace collapsed. Answers are chosen by the first registered SQL fragment
that the statement contains; a statement without an answer returns no rows and ``rowcount`` 1.
"""

from __future__ import annotations

from typing import Callable, List, Tuple, Union

Answer = Union[Tuple[List[dict], int], Callable[[str, tuple], Tuple[List[dict], int]]]


class FakeCursor:
    def __init__(self, conn: "FakeConnection") -> None:
        self._conn = conn
        self._rows: List[dict] = []
        self.rowcount = 0

    def execute(self, sql: str, params=()) -> None:
        sql = " ".join(sql.split())
        params = tuple(params or ())
        self._conn.statements.append((sql, params))
        self._rows, self.rowcount = self._conn.answer(sql, params)

    def executemany(self, sql: str, seq) -> None:
        for params in seq:
            self.execute(sql, params)

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        pass


class FakeConnection:
    def __init__(self) -> None:
        self.statements: List[Tuple[str, tuple]] = []
        self.commits = 0
        self.rollbacks = 0
        self._answers: List[Tuple[str, Answer]] = []

    def on(self, fragment: str, rows=None, rowcount: int = 1) -> "FakeConnection":
        """Answers statements containing ``fragment`` with ``rows`` (a list, or a function of sql and params)."""
        if callable(rows):
            self._answers.append((fragment, rows))
        else:
            self._answers.append((fragment, (list(rows or []), rowcount)))
        return self

    def answer(self, sql: str, params: tuple):
        for fragment, answer in self._answers:
            if fragment in sql:
                return answer(sql, params) if callable(answer) else answer
        return [], 1

    def cursor(self) -> FakeCursor:
        return FakeCursor(self)

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1

    def sql(self, fragment: str) -> List[Tuple[str, tuple]]:
        """Recorded statements that contain ``fragment``."""
        return [item for item in self.statements if fragment in item[0]]
