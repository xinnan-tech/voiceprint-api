"""Endpoint tests using TestClient with an injected fake service.

These verify auth wiring and response shapes without loading the model or
touching MySQL. The voiceprint service is provided via a FastAPI dependency
(`get_voiceprint_service`) so it can be overridden here.
"""

import pytest
from fastapi.testclient import TestClient

from app.core.config import settings


class FakeService:
    def __init__(self):
        self.identify_result = ("alice", 0.91)
        self.register_result = True
        self.delete_result = True
        self.calls = []

    def identify_voiceprint(self, candidate_ids, audio_bytes):
        self.calls.append(("identify", candidate_ids, len(audio_bytes)))
        return self.identify_result

    def register_voiceprint(self, speaker_id, audio_bytes):
        self.calls.append(("register", speaker_id, len(audio_bytes)))
        return self.register_result

    def delete_voiceprint(self, speaker_id):
        self.calls.append(("delete", speaker_id))
        return self.delete_result


@pytest.fixture
def client_and_fake(monkeypatch):
    monkeypatch.setenv("VOICEPRINT_SKIP_WARMUP", "1")
    from app.application import app
    from app.api.v1 import voiceprint as vp_module

    fake = FakeService()
    app.dependency_overrides[vp_module.get_voiceprint_service] = lambda: fake
    with TestClient(app) as client:
        yield client, fake
    app.dependency_overrides.clear()


WAV = {"file": ("sample.wav", b"\x00" * 2000, "audio/wav")}


def test_identify_requires_auth(client_and_fake):
    client, _ = client_and_fake
    resp = client.post("/voiceprint/identify", data={"speaker_ids": "alice"}, files=WAV)
    assert resp.status_code in (401, 403)


def test_identify_returns_match(client_and_fake):
    client, fake = client_and_fake
    fake.identify_result = ("alice", 0.91)
    resp = client.post(
        "/voiceprint/identify",
        data={"speaker_ids": "alice,bob"},
        files={"file": ("sample.wav", b"\x00" * 2000, "audio/wav")},
        headers={"Authorization": f"Bearer {settings.api_token}"},
    )
    assert resp.status_code == 200
    assert resp.json() == {"speaker_id": "alice", "score": 0.91}
    assert fake.calls[0][0] == "identify"
    assert fake.calls[0][1] == ["alice", "bob"]


def test_register_success(client_and_fake):
    client, fake = client_and_fake
    fake.register_result = True
    resp = client.post(
        "/voiceprint/register",
        data={"speaker_id": "alice"},
        files={"file": ("sample.wav", b"\x00" * 2000, "audio/wav")},
        headers={"Authorization": f"Bearer {settings.api_token}"},
    )
    assert resp.status_code == 200
    assert resp.json()["success"] is True


def test_delete_success(client_and_fake):
    client, fake = client_and_fake
    fake.delete_result = True
    resp = client.delete(
        "/voiceprint/alice",
        headers={"Authorization": f"Bearer {settings.api_token}"},
    )
    assert resp.status_code == 200
    assert resp.json()["success"] is True


def test_health_wrong_key_does_not_log_key(client_and_fake, captured_logs):
    client, _ = client_and_fake
    secret = "attacker-health-key-abcdef0123456789xyz"
    resp = client.get("/voiceprint/health", params={"key": secret})
    assert resp.status_code == 401
    joined = "".join(str(m) for m in captured_logs)
    assert secret not in joined
