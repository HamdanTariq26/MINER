"""Render a resolved dashboard into a self-contained browser preview."""

import json
from importlib.resources import files


def render_preview(dashboard):
    """Embed validated data safely for the local renderer."""
    template = files("src.dashboard").joinpath("preview.html").read_text(encoding="utf-8")
    payload = json.dumps(dashboard, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    return template.replace("{{MINER_DASHBOARD}}", payload)
