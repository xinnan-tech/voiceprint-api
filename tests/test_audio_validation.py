"""Tests that register/identify validate audio content before running inference.

Audio that is too short, too long, or larger than the configured max size must
be rejected *before* the model is loaded or invoked (so the pipeline factory is
never called).
"""

import io
import numpy as np
import soundfile as sf
import pytest

from app.services.voiceprint_service import VoiceprintService


def make_wav_bytes(duration: float, sr: int = 16000) -> bytes:
    n = int(sr * duration)
    data = (np.random.RandomState(0).randn(n) * 0.1).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV")
    return buf.getvalue()


def _service_with_spy():
    calls = []

    def factory():
        calls.append(1)
        return object()

    return VoiceprintService(pipeline_factory=factory), calls


def test_register_rejects_too_short_audio():
    svc, calls = _service_with_spy()
    ok = svc.register_voiceprint("u1", make_wav_bytes(0.1))  # < 0.5s
    assert ok is False
    assert calls == []  # model never loaded/invoked


def test_register_rejects_oversized_audio():
    svc, calls = _service_with_spy()
    svc.max_audio_bytes = 500  # tiny cap; a 1s wav is far larger
    ok = svc.register_voiceprint("u1", make_wav_bytes(1.0))
    assert ok is False
    assert calls == []


def test_identify_rejects_too_short_audio():
    svc, calls = _service_with_spy()
    name, score = svc.identify_voiceprint(["u1"], make_wav_bytes(0.1))
    assert (name, score) == ("", 0.0)
    assert calls == []
