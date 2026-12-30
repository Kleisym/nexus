"""NEXUS Embedded Control Plane & Interactive Studio UI package."""
from __future__ import annotations

from .quant_lab import AVAILABLE_FORMATS, run_quant_comparison
from .refutation import run_refutation_suite
from .resources import apply_resource_preset, get_resource_status, list_presets
from .routes import register_studio_routes
from .studio import render_studio_html

__all__ = [
    "AVAILABLE_FORMATS",
    "apply_resource_preset",
    "get_resource_status",
    "list_presets",
    "register_studio_routes",
    "render_studio_html",
    "run_quant_comparison",
    "run_refutation_suite",
]
