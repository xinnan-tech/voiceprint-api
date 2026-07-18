"""Tests for the database connection layer.

Goal of this cycle: the connection module must be importable without a running
MySQL (no eager connect at import), and a pooled connection must only be
created lazily on first use. A fake connection factory is injected so these
tests need no real database.
"""

from app.database.connection import DatabaseConnection


class FakeCursor:
    def __init__(self):
        self.closed = False
        self.executed = []

    def execute(self, sql, params=None):
        self.executed.append((sql, params))

    def close(self):
        self.closed = True


class FakeConnection:
    def __init__(self):
        self.cursor_obj = FakeCursor()
        self.closed = False
        self.rolled_back = False

    def cursor(self):
        return self.cursor_obj

    def rollback(self):
        self.rolled_back = True

    def close(self):
        self.closed = True


def test_no_connection_created_at_init():
    """Constructing DatabaseConnection must not open any connection."""
    created = []

    def factory():
        conn = FakeConnection()
        created.append(conn)
        return conn

    DatabaseConnection(connection_factory=factory)

    assert created == []


def test_get_cursor_opens_lazily_and_returns_connection():
    """First get_cursor() pulls a connection; it is closed (returned to pool)."""
    created = []

    def factory():
        conn = FakeConnection()
        created.append(conn)
        return conn

    db = DatabaseConnection(connection_factory=factory)

    with db.get_cursor() as cursor:
        cursor.execute("SELECT 1")

    assert len(created) == 1
    assert created[0].cursor_obj.executed == [("SELECT 1", None)]
    assert created[0].cursor_obj.closed is True
    assert created[0].closed is True  # returned to the pool


def test_get_cursor_rolls_back_on_error():
    created = []

    def factory():
        conn = FakeConnection()
        created.append(conn)
        return conn

    db = DatabaseConnection(connection_factory=factory)

    try:
        with db.get_cursor():
            raise ValueError("boom")
    except ValueError:
        pass

    assert created[0].rolled_back is True
    assert created[0].closed is True
