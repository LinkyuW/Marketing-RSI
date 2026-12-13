"""FastAPI Control Plane and Data Plane backend for Marketing-RSI v2."""

from __future__ import annotations

__all__ = ["create_app"]


def create_app(*args, **kwargs):
    from harness_rsi.backend.app import create_app as _create_app

    return _create_app(*args, **kwargs)
