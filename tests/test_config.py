"""Tests for configuration defaults.

The similarity threshold default must be safe (not accept almost everything).
0.2 is far too low for speaker-verification cosine scores; unknown speakers
routinely score in that range, causing false accepts.
"""

from app.core.config import Settings


def _settings_with(config: dict) -> Settings:
    s = Settings.__new__(Settings)  # bypass file loading
    s._config = config
    return s


def test_similarity_threshold_default_is_safe():
    s = _settings_with({})
    assert s.similarity_threshold >= 0.5


def test_similarity_threshold_reads_config_value():
    s = _settings_with({"voiceprint": {"similarity_threshold": 0.7}})
    assert s.similarity_threshold == 0.7


def test_max_audio_bytes_has_default():
    s = _settings_with({})
    assert s.max_audio_bytes == 10 * 1024 * 1024
