"""V4 STUDIO job manager and scene store (app side; no torch here).

* Scenes live in runtime/v4/scenes/<id>/ : inputs/ (uploaded bytes, EXIF untouched), meta.json, and after a
  build scene.ply (SHARP's 3D Gaussians). They stay on this machine;
  DELETE /api/v4/scenes/<id> removes one, `rm -rf runtime/v4` removes all.
* ONE worker child process (.venv-v4/bin/python -I backend/v4/worker.py), started on the first build, ONE job
  at a time (409 otherwise), stopped after IDLE_S without jobs. A SHARP forward pass cannot be interrupted:
  a cancelled job finishes its pass and its result is discarded.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .. import config
from ..v3 import sysmem

ROOT = config.ROOT
V4_PYTHON = ROOT / ".venv-v4" / "bin" / "python"
WORKER = ROOT / "backend" / "v4" / "worker.py"
SCENES = config.RUNTIME_DIR / "v4" / "scenes"
SHARP_CKPT = ROOT / "models" / "v4" / "sharp" / "sharp_2572gikvuh.pt"
SHARP_BYTES = 2_809_738_232
IDLE_S = float(os.environ.get("PERSPECTIVE_V4_IDLE_S", "180"))
TERMINAL = ("done", "error", "cancelled")
_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{2,63}$")


class V4Error(RuntimeError):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


@dataclass
class Job:
    id: str
    scene_id: str
    kind: str                 # sharp | render
    settings: dict
    created: float = field(default_factory=time.time)
    state: str = "queued"     # queued | running | done | error | cancelled
    stage: str = ""
    detail: str = ""
    step: int = 0
    total_steps: int = 0
    started: float | None = None
    finished: float | None = None
    error_kind: str | None = None
    error: str | None = None
    result: dict | None = None
    events: list = field(default_factory=list)
    cancel_requested: bool = False
    max_pressure: int = 0
    footprint_gb: float = 0.0

    def public(self) -> dict:
        d = asdict(self)
        d["elapsed_s"] = round((self.finished or time.time()) - (self.started or self.created), 1)
        d["events"] = self.events[-30:]
        return d


def scene_dir(sid: str) -> Path:
    if not _ID.match(sid or ""):
        raise V4Error("bad scene id", 404)
    d = SCENES / sid
    if not (d / "meta.json").exists():
        raise V4Error("scene not found", 404)
    return d


def read_meta(sid: str) -> dict:
    return json.loads((scene_dir(sid) / "meta.json").read_text())


def write_meta(sid: str, meta: dict) -> None:
    p = scene_dir(sid) / "meta.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=1, default=str))
    tmp.replace(p)


def list_scenes() -> list[dict]:
    out = []
    if not SCENES.exists():
        return out
    for d in sorted(SCENES.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        mp = d / "meta.json"
        if not mp.exists():
            continue
        try:
            m = json.loads(mp.read_text())
        except json.JSONDecodeError:
            continue
        out.append({"id": d.name, "title": m.get("title") or d.name, "mode": m.get("mode"),
                    "status": m.get("status"), "photos": len(m.get("photos", [])),
                    "has_scene": (d / "scene.ply").exists(), "created": m.get("created")})
    return out


def new_scene(mode: str = "single", title: str | None = None) -> tuple[str, Path]:
    if mode != "single":
        raise V4Error("mode must be 'single'")
    sid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    d = SCENES / sid
    (d / "inputs").mkdir(parents=True)
    meta = {"id": sid, "mode": mode, "title": title or "Single photo",
            "created": time.time(), "status": "uploaded", "photos": [], "reference": None}
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    return sid, d


def delete_scene(sid: str) -> None:
    d = scene_dir(sid)
    if MANAGER and MANAGER.active and MANAGER.jobs[MANAGER.active].scene_id == sid:
        raise V4Error("a job is running on this scene", 409)
    shutil.rmtree(d)


class Manager:
    def __init__(self):
        self.lock = threading.RLock()
        self.proc: subprocess.Popen | None = None
        self.jobs: dict[str, Job] = {}
        self.active: str | None = None
        self.worker_state = "stopped"
        self.last_used = time.time()
        self._stderr_tail: list[str] = []
        threading.Thread(target=self._watchdog, daemon=True).start()

    def status(self) -> dict:
        ck = SHARP_CKPT.exists() and SHARP_CKPT.stat().st_size == SHARP_BYTES
        with self.lock:
            active = self.jobs[self.active].public() if self.active else None
        return {"environment": {"present": V4_PYTHON.exists()},
                "single": {"available": V4_PYTHON.exists() and ck, "model": "Apple SHARP (sharp_2572gikvuh.pt)",
                           "checkpoint_present": ck, "checkpoint_bytes": SHARP_BYTES, "precision": "fp32",
                           "license": "Apple ML Research Model License (research use only, non-commercial)",
                           "install": "./scripts/setup_v4.sh" if not (V4_PYTHON.exists() and ck) else None},
                "worker": self.worker_state, "active_job": active, "memory": sysmem.snapshot(),
                "total_memory_gb": sysmem.gb(sysmem.total_memory()),
                "removal": "rm -rf .venv-v4 models/v4 runtime/v4  (V1/V2/V3 keep working)"}

    # ------------------------------------------------------------------ worker
    def _start_worker(self) -> None:
        if self.proc and self.proc.poll() is None:
            return
        if not V4_PYTHON.exists():
            raise V4Error("V4 is not installed: the isolated environment .venv-v4 is missing", 503)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "VIRTUAL_ENV"))}
        env.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1")
        self.worker_state = "booting"
        self.proc = subprocess.Popen([str(V4_PYTHON), "-I", str(WORKER)], cwd=ROOT, env=env, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        threading.Thread(target=self._read_events, args=(self.proc,), daemon=True).start()
        threading.Thread(target=self._read_stderr, args=(self.proc,), daemon=True).start()

    def _send(self, obj: dict) -> None:
        if not self.proc or self.proc.poll() is not None or not self.proc.stdin:
            raise V4Error("V4 worker is not running", 503)
        self.proc.stdin.write(json.dumps(obj) + "\n")
        self.proc.stdin.flush()

    def _read_stderr(self, proc) -> None:
        for line in proc.stderr:
            self._stderr_tail = (self._stderr_tail + [line.rstrip()])[-60:]

    def _read_events(self, proc) -> None:
        for line in proc.stdout:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            self._on_event(ev)
        with self.lock:
            if self.proc is proc:
                self.worker_state, self.proc = "stopped", None
                if self.active:
                    j = self.jobs[self.active]
                    if j.state not in TERMINAL:
                        j.state = "cancelled" if j.cancel_requested else "error"
                        if j.state == "error":
                            j.error_kind = "worker_exit"
                            j.error = f"V4 worker exited (code {proc.poll()}): " + " | ".join(self._stderr_tail[-3:])
                        j.finished = time.time()
                        self._finish_scene(j)
                    self.active = None

    def _on_event(self, ev: dict) -> None:
        kind = ev.get("event")
        with self.lock:
            if kind == "ready":
                self.worker_state = "busy" if self.active else "ready"
                return
            j = self.jobs.get(ev.get("job_id") or "")
            if j is None:
                return
            if kind not in ("progress",):
                j.events.append({k: v for k, v in ev.items() if k not in ("result",)})
            if kind == "started":
                j.state, j.started = "running", j.started or time.time()
            elif kind == "stage":
                j.stage, j.detail = ev.get("stage", ""), ev.get("detail", "")
                j.total_steps = ev.get("total_steps", j.total_steps)
            elif kind == "progress":
                j.step, j.total_steps = ev.get("step", j.step), ev.get("total_steps", j.total_steps)
                j.footprint_gb = ev.get("footprint_gb", j.footprint_gb)
                j.max_pressure = max(j.max_pressure, ev.get("pressure", 0))
            elif kind in TERMINAL:
                j.finished = time.time()
                if kind == "done":
                    res = ev.get("result") or {}
                    ok = res.get("ok", True)
                    j.state = "done" if ok else "error"
                    j.result = res | {"elapsed_s": ev.get("elapsed_s"), "worker_peak_gb": ev.get("worker_peak_gb")}
                    if not ok:
                        why = res.get("reason")
                        j.error_kind = "failed"
                        j.error = f"{res.get('stage', 'build')} failed" + (f": {why}" if why else "")
                elif kind == "cancelled":
                    j.state = "cancelled"
                else:
                    j.state, j.error_kind, j.error = "error", ev.get("kind"), ev.get("message")
                self._finish_scene(j)
                if self.active == j.id:
                    self.active = None
                self.worker_state = "ready"
                self.last_used = time.time()

    def _finish_scene(self, j: Job) -> None:
        if j.kind == "render":
            return
        try:
            meta = read_meta(j.scene_id)
            meta["status"] = {"done": "ready", "cancelled": "cancelled"}.get(j.state, "failed")
            meta["last_job"] = j.public()
            if j.state == "done" and j.result:
                meta["result"] = j.result
                meta.update(scene_geometry(j.scene_id, meta))
            else:
                # a cancel can land after the worker already wrote scene.ply (e.g. during 'saving'): an output the
                # user cancelled is not kept, so a scene is never 'cancelled' and viewable at the same time
                (scene_dir(j.scene_id) / "scene.ply").unlink(missing_ok=True)
            write_meta(j.scene_id, meta)
        except Exception as e:  # noqa: BLE001
            self._stderr_tail.append(f"meta update failed: {e}")

    # ------------------------------------------------------------------ jobs
    def submit(self, scene_id: str, kind: str, payload: dict, settings: dict | None = None) -> Job:
        with self.lock:
            if self.active:
                raise V4Error(f"job {self.active} is running; one V4 job at a time", 409)
            self._start_worker()
            j = Job(id=uuid.uuid4().hex[:12], scene_id=scene_id, kind=kind, settings=settings or {})
            self.jobs[j.id] = j
            self.active = j.id
            self.worker_state = "busy"
            self._send({"cmd": kind, "job_id": j.id, **payload})
            for old in [k for k, v in self.jobs.items() if v.state in TERMINAL][:-20]:
                self.jobs.pop(old, None)
            return j

    def cancel(self, jid: str) -> Job:
        with self.lock:
            j = self.jobs.get(jid)
            if not j:
                raise V4Error("job not found", 404)
            if j.state in TERMINAL:
                return j
            j.cancel_requested = True
            try:
                self._send({"cmd": "cancel", "job_id": jid})
            except V4Error:
                pass
            return j

    def stop_worker(self) -> None:
        with self.lock:
            p = self.proc
        if not p or p.poll() is not None:
            return
        if self.active:
            p.terminate()
        else:
            try:
                self._send({"cmd": "shutdown"})
                p.wait(timeout=8)
                return
            except Exception:  # noqa: BLE001
                p.terminate()
        try:
            p.wait(timeout=8)
        except subprocess.TimeoutExpired:
            p.kill()

    def _watchdog(self) -> None:
        while True:
            time.sleep(2.0)
            with self.lock:
                idle = self.proc is not None and not self.active and time.time() - self.last_used > IDLE_S
            if idle:
                self.stop_worker()


def scene_geometry(sid: str, meta: dict) -> dict:
    """What the viewer needs: the source camera in the scene frame and the coordinate-system label."""
    res = meta.get("result") or {}
    w, h = res.get("size") or [None, None]
    f = res.get("f_px")
    ref = meta.get("reference")
    return {"coordinate_system": "metric estimate (SHARP; scale predicted, not measured)",
            "cameras": [{"name": ref, "viewmat": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                         "K": [[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], "size": [w, h]}] if f else []}


MANAGER: Manager | None = None


def manager() -> Manager:
    global MANAGER
    if MANAGER is None:
        MANAGER = Manager()
    return MANAGER
