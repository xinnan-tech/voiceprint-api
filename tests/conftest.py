"""Shared pytest fixtures.

Requires a test config at data/.voiceprint.yaml (gitignored). The token there
is used by the auth tests.
"""

import pytest
from loguru import logger


@pytest.fixture
def captured_logs():
    """Capture loguru log messages emitted during a test.

    Returns a list of formatted log records; add/remove a temporary sink so we
    don't disturb the app's normal handlers.
    """
    messages = []
    sink_id = logger.add(lambda m: messages.append(m), level="DEBUG")
    try:
        yield messages
    finally:
        logger.remove(sink_id)
