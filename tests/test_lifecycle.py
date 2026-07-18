"""Tests for application lifespan wiring.

On startup the app cleans up stale temp files; on shutdown it closes the DB
connection pool (replacing the old __del__-based cleanup). Model warmup is
skipped via VOICEPRINT_SKIP_WARMUP so no model is loaded.
"""

from fastapi.testclient import TestClient


def test_lifespan_cleans_temp_on_startup_and_closes_db_on_shutdown(monkeypatch):
    monkeypatch.setenv("VOICEPRINT_SKIP_WARMUP", "1")

    from app import application
    from app.utils.audio_utils import audio_processor
    from app.database.connection import db_connection

    cleaned = []
    closed = []
    monkeypatch.setattr(
        audio_processor, "cleanup_stale_temp_files", lambda *a, **k: cleaned.append(1)
    )
    monkeypatch.setattr(db_connection, "close", lambda: closed.append(1))

    with TestClient(application.app):
        assert cleaned == [1]  # startup cleaned temp files
        assert closed == []  # not yet closed

    assert closed == [1]  # shutdown closed the DB pool
