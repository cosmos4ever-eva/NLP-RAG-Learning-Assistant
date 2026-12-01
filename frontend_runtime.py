"""Helpers for loading the Streamlit frontend across cloud hot updates."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any


def resolve_frontend_renderer(
    module: Any,
    reload_module: Callable[[Any], Any] = importlib.reload,
) -> Callable[[], None]:
    """Return the renderer, refreshing a module cached before a cloud hot update."""
    renderer = getattr(module, "render_app", None)
    if not callable(renderer):
        module = reload_module(module)
        renderer = getattr(module, "render_app", None)
    if not callable(renderer):
        raise ImportError("frontend.app does not expose a callable render_app")
    return renderer
