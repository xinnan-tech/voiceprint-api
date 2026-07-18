"""Tests for VoiceprintService model decoupling.

The model must NOT be loaded when the module is imported. It must load lazily
on first use, and the pipeline factory must be injectable so tests never hit
the network / ModelScope hub.
"""

import sys
import importlib
import pytest


@pytest.fixture(autouse=True)
def spy_pipeline(monkeypatch):
    """Replace modelscope's pipeline loader with a counting spy and force a
    fresh import of the service module so module-level code runs under the spy
    (no real model download in any case)."""
    import modelscope.pipelines as mp

    calls = []
    monkeypatch.setattr(mp, "pipeline", lambda *a, **k: (calls.append(1), object())[1])
    sys.modules.pop("app.services.voiceprint_service", None)
    yield calls
    sys.modules.pop("app.services.voiceprint_service", None)


def test_module_import_does_not_load_model(spy_pipeline):
    importlib.import_module("app.services.voiceprint_service")
    assert spy_pipeline == []  # model must not load at import time


def test_pipeline_created_lazily_and_cached(spy_pipeline):
    mod = importlib.import_module("app.services.voiceprint_service")
    VoiceprintService = mod.VoiceprintService

    calls = []
    svc = VoiceprintService(pipeline_factory=lambda: calls.append(1) or object())

    assert calls == []  # not created in __init__
    first = svc.pipeline
    assert calls == [1]  # created on first access
    second = svc.pipeline
    assert calls == [1]  # cached, not recreated
    assert first is second


def test_calculate_similarity_is_cosine(spy_pipeline):
    import numpy as np

    mod = importlib.import_module("app.services.voiceprint_service")
    svc = mod.VoiceprintService(pipeline_factory=lambda: object())

    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    c = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    assert svc.calculate_similarity(a, b) == pytest.approx(1.0)
    assert svc.calculate_similarity(a, c) == pytest.approx(0.0)
