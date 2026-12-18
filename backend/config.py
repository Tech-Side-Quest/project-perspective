"""Paths, limits and defaults shared by the server, scripts and tests."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
MANIFEST_PATH = MODELS_DIR / "manifest.json"
# Tests point this elsewhere so they never touch a running server's sessions.
RUNTIME_DIR = Path(os.environ.get("PERSPECTIVE_RUNTIME", str(ROOT / "runtime")))
SESSIONS_DIR = RUNTIME_DIR / "sessions"
EXPORTS_DIR = RUNTIME_DIR / "exports"
FRONTEND_DIST = ROOT / "frontend" / "dist"
GALLERY_DIR = ROOT / "gallery"

HOST = "127.0.0.1"
PORT = int(os.environ.get("PERSPECTIVE_PORT", "8770"))

# Upload limits. Decoding is bounded by pixel count, not just bytes, so a small
# compressed file cannot expand into an enormous bitmap.
MAX_UPLOAD_BYTES = 60 * 1024 * 1024
MAX_SOURCE_PIXELS = 80_000_000
# Working copy used for depth, geometry and rendering. The original upload is kept untouched.
WORKING_LONG_SIDE = 2048
# Sessions kept in memory at once (older ones are evicted and their files removed).
MAX_SESSIONS = 3

# Default model ids (must exist in models/manifest.json). Overridable for benchmarks.
DEPTH_MODEL_ID = os.environ.get("PERSPECTIVE_DEPTH_MODEL", "")
INPAINT_MODEL_ID = os.environ.get("PERSPECTIVE_INPAINT_MODEL", "")


def manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text())


def model_entry(model_id: str) -> dict:
    for m in manifest()["models"]:
        if m["id"] == model_id:
            return m
    raise KeyError(model_id)


def selected_model(role: str) -> dict:
    override = DEPTH_MODEL_ID if role == "depth" else INPAINT_MODEL_ID
    if override:
        return model_entry(override)
    for m in manifest()["models"]:
        if m["role"] == role and m["selected"]:
            return m
    raise KeyError(f"no selected {role} model in manifest")


def model_path(entry: dict) -> Path:
    return ROOT / entry["local_path"]


def model_bytes(entry: dict) -> int:
    return sum(int(f["size"]) for f in entry["files"])
