"""Tests for stale temp-file cleanup.

Temp WAV files can be orphaned in the tmp dir if the process is killed mid
request. A cleanup helper removes files older than a max age while keeping
recent ones.
"""

import os
import time

from app.utils.audio_utils import AudioProcessor


def test_cleanup_removes_old_files_and_keeps_recent(tmp_path):
    ap = AudioProcessor()
    ap.tmp_dir = str(tmp_path)

    old = tmp_path / "old.wav"
    old.write_bytes(b"x" * 10)
    recent = tmp_path / "recent.wav"
    recent.write_bytes(b"x" * 10)

    old_ts = time.time() - 7200  # 2 hours ago
    os.utime(old, (old_ts, old_ts))

    removed = ap.cleanup_stale_temp_files(max_age_seconds=3600)

    assert removed == 1
    assert not old.exists()
    assert recent.exists()


def test_cleanup_handles_missing_dir(tmp_path):
    ap = AudioProcessor()
    ap.tmp_dir = str(tmp_path / "does-not-exist")
    # must not raise
    assert ap.cleanup_stale_temp_files(max_age_seconds=3600) == 0
