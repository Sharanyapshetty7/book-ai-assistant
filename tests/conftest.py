import pytest

from app import config


@pytest.fixture(autouse=True)
def default_settings(monkeypatch):
    """Tests use the standard settings even if config.py was changed to save quota."""
    monkeypatch.setattr(config, "GROUNDING_CHECK", True)
    monkeypatch.setattr(config, "MAX_RETRIES", 1)
    monkeypatch.setattr(config, "RERANK", False)       # no model download in tests
    monkeypatch.setattr(config, "NEIGHBORS", 0)
