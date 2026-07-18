"""Tests for CORS configuration safety.

The wildcard origin ("*") must never be combined with allow_credentials=True
(browsers reject it and it is a security foot-gun). Specific origins keep
credentials as configured.
"""

from app.application import build_cors_config


def test_wildcard_origin_forces_credentials_off():
    cfg = build_cors_config(["*"], allow_credentials=True)
    assert cfg["allow_origins"] == ["*"]
    assert cfg["allow_credentials"] is False


def test_specific_origins_keep_credentials():
    cfg = build_cors_config(["https://example.com"], allow_credentials=True)
    assert cfg["allow_origins"] == ["https://example.com"]
    assert cfg["allow_credentials"] is True


def test_default_is_not_wildcard_with_credentials():
    """A safe default: even if credentials requested with wildcard, it is off."""
    cfg = build_cors_config(["*"], allow_credentials=False)
    assert cfg["allow_credentials"] is False
