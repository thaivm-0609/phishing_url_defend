"""Thiết lập dùng chung cho pytest."""

from __future__ import annotations

import pytest

from src.config import reset_settings


@pytest.fixture(autouse=True)
def _reset_config():
    reset_settings()
    yield
    reset_settings()
