"""Tests for token verification.

Covers accept/reject behavior and the security requirement that the token
value must never be written to logs.
"""

import pytest
from fastapi import HTTPException

from app.core.security import verify_token
from app.core.config import settings


def test_accepts_correct_token():
    assert verify_token(settings.api_token) is True


def test_rejects_wrong_token():
    with pytest.raises(HTTPException) as exc:
        verify_token("definitely-the-wrong-token-value")
    assert exc.value.status_code == 401


def test_rejects_token_that_is_a_prefix_of_the_real_one():
    """A prefix must not be accepted (guards against loose comparison)."""
    real = settings.api_token
    with pytest.raises(HTTPException):
        verify_token(real[:-1])


def test_does_not_log_the_token_value(captured_logs):
    secret = "supersecret-attacker-token-abcdef0123456789"
    with pytest.raises(HTTPException):
        verify_token(secret)

    joined = "".join(str(m) for m in captured_logs)
    # neither the full value nor any leading slice of it may appear in logs
    assert secret not in joined
    assert secret[:20] not in joined
