"""Model registry: loads the selected depth and inpainting models once, reports truthful status."""
from __future__ import annotations

import threading
import time

from .. import config


class ModelSlot:
    def __init__(self, role: str):
        self.role = role
        self.entry: dict | None = None
        self.model = None
        self.state = "not_loaded"  # not_loaded | loading | ready | error | missing
        self.error: str | None = None
        self.load_ms: float | None = None
        self.lock = threading.Lock()       # serialises inference
        self._load_lock = threading.Lock()

    def info(self) -> dict:
        e = self.entry or {}
        return {"role": self.role, "state": self.state, "id": e.get("id"), "name": e.get("name"),
                "variant": e.get("variant"), "precision": e.get("precision"), "runtime": e.get("runtime"),
                "bytes": config.model_bytes(e) if e else None, "licence": e.get("license"), "load_ms": self.load_ms,
                "error": self.error}

    def ensure(self):
        with self._load_lock:
            if self.state == "ready":
                return self.model
            self.state, self.error = "loading", None
            try:
                self.entry = config.selected_model(self.role)
                missing = [f["path"] for f in self.entry["files"] if not _file_ok(self.entry, f)]
                if missing:
                    self.state = "missing"
                    self.error = "model files missing; run ./scripts/setup.sh (python scripts/download_models.py)"
                    raise RuntimeError(self.error)
                t = time.perf_counter()
                if self.role == "depth":
                    from ..models.depth import create
                else:
                    from ..models.inpainting import create
                self.model = create(self.entry)
                self.load_ms = round((time.perf_counter() - t) * 1000, 1)
                self.state = "ready"
                return self.model
            except Exception as e:  # noqa: BLE001 — reported to the UI as a sanitised status
                if self.state != "missing":
                    self.state, self.error = "error", f"{type(e).__name__}: {str(e)[:200]}"
                raise


def _file_ok(entry: dict, f: dict) -> bool:
    lp = config.model_path(entry)
    p = lp / f["path"].split(".mlpackage/", 1)[1] if ".mlpackage/" in f["path"] else lp
    return p.exists() and p.stat().st_size == int(f["size"])


DEPTH = ModelSlot("depth")
INPAINT = ModelSlot("inpainting")


def preload_async() -> None:
    def run():
        for slot in (DEPTH, INPAINT):
            try:
                slot.ensure()
            except Exception:  # noqa: BLE001 — state already recorded
                pass
    threading.Thread(target=run, name="model-preload", daemon=True).start()


def status() -> str:
    states = {DEPTH.state, INPAINT.state}
    if "error" in states or "missing" in states:
        return "ERROR"
    if states == {"ready"}:
        return "MODELS READY"
    return "LOADING MODELS"
