"""V3 job manager (app side). Owns at most ONE worker child process (.venv-v3/bin/python backend/v3/worker.py).

* Nothing is started until the user explicitly asks for a V3 reconstruction.
* One job at a time; a second request while one runs is refused (HTTP 409), never queued silently.
* Every job is bound to (session, view id, scene version, camera, mask mode, outpaint policy, mask hash).
  A result whose binding no longer matches the live scene is reported as STALE and never shown as current.
* Cancel: the worker stops at the next diffusion step; if it has not acknowledged within CANCEL_GRACE_S
  (e.g. stuck in model loading) the manager terminates its OWN child process - nothing else.
* Watchdog: while a job runs, system memory pressure is sampled every second; CRITICAL for
  CRITICAL_SUSTAIN_S in a row terminates the worker (the engine's per-step guard usually stops first).
* Idle: the worker (and its ~7 GB of weights) is shut down after IDLE_SHUTDOWN_S without a job.
* Failure is never papered over: there is no fallback to LaMa under the V3 label.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .. import config
from . import presets as PR
from . import sysmem

ROOT = config.ROOT
V3_PYTHON = ROOT / ".venv-v3" / "bin" / "python"
WORKER = ROOT / "backend" / "v3" / "worker.py"
MODELS_DIR = ROOT / "models" / "v3"
JOBS_DIR = config.RUNTIME_DIR / "v3" / "jobs"
CANCEL_GRACE_S = 20.0
CRITICAL_SUSTAIN_S = 10.0
IDLE_SHUTDOWN_S = float(os.environ.get("PERSPECTIVE_V3_IDLE_S", "300"))
MAX_JOBS_KEPT = 12
MPS_ENV = {"PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.75", "PYTORCH_MPS_LOW_WATERMARK_RATIO": "0.6"}
TERMINAL = ("done", "error", "cancelled")


class V3Error(RuntimeError):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


@dataclass
class Job:
    id: str
    session_id: str
    view_id: str
    scene_version: int
    camera: dict
    mode: str
    outpaint: str
    preset: str
    settings: dict
    mask_sha: str
    mask_stats: dict
    crop: list | None
    created: float = field(default_factory=time.time)
    state: str = "queued"       # queued | starting | loading | generating | compositing | done | error | cancelled
    phase: str = ""
    step: int = 0
    total_steps: int = 0
    started: float | None = None
    finished: float | None = None
    error_kind: str | None = None
    error: str | None = None
    result: dict | None = None
    cancel_requested: bool = False
    max_pressure: int = 0
    edit: str | None = None
    input_key: str = ""          # hash of EVERY input that changes the output (see Manager.submit)
    effective_steps: int = 0     # per crop and candidate: int(steps * strength)
    reused: int = 0              # how many later identical requests were answered with this result

    def public(self) -> dict:
        d = asdict(self)
        d["elapsed_s"] = round((self.finished or time.time()) - (self.started or self.created), 1)
        if self.result:
            d["result"] = {k: v for k, v in self.result.items() if k not in ("settings",)}
            d["result"]["candidates"] = [{k: v for k, v in c.items() if k != "path"} for c in self.result.get("candidates", [])]
        return d


def installed_models() -> dict:
    """What is on disk, verified against models/v3/manifest.json (sizes only here; the download
    script verified SHA-256 when it wrote the files)."""
    out = {}
    mp = MODELS_DIR / "manifest.json"
    man = json.loads(mp.read_text()) if mp.exists() else {"models": {}}
    for mid, m in man.get("models", {}).items():
        files = m.get("files", [])
        present = all((MODELS_DIR / mid / f["path"]).exists() and (MODELS_DIR / mid / f["path"]).stat().st_size == f["size"] for f in files)
        out[mid] = {"name": m.get("name"), "license": m.get("license"), "revision": m.get("revision"), "repo": m.get("repo"),
                    "bytes": sum(f["size"] for f in files), "location": str(MODELS_DIR / mid), "verified": present,
                    "files": len(files)}
    return out


class Manager:
    def __init__(self):
        self.lock = threading.RLock()
        self.proc: subprocess.Popen | None = None
        self.jobs: dict[str, Job] = {}
        self.active: str | None = None
        self.worker_state = "stopped"   # stopped | booting | ready | busy | stopping
        self.worker_info: dict = {}
        self.last_used = time.time()
        self._stderr_tail: list[str] = []
        self._watch = threading.Thread(target=self._watchdog, daemon=True)
        self._watch.start()

    # ---------------------------------------------------------------- availability
    def status(self) -> dict:
        models = installed_models()
        env_ok = V3_PYTHON.exists()
        with self.lock:
            active = self.jobs[self.active].public() if self.active else None
        return {"available": env_ok and any(m["verified"] for m in models.values()),
                "environment": {"python": str(V3_PYTHON.relative_to(ROOT)) if V3_PYTHON.is_relative_to(ROOT) else V3_PYTHON.name,
                                "present": env_ok},
                "models": models, "worker": self.worker_state, "worker_info": self.worker_info,
                "active_job": active, "presets": PR.public(), "memory": sysmem.snapshot(),
                "total_memory_gb": sysmem.gb(sysmem.total_memory()),
                "removal": "rm -rf models/v3 .venv-v3 runtime/v3  (V1/V2 keep working)"}

    # ---------------------------------------------------------------- worker process
    def _start_worker(self) -> None:
        if self.proc and self.proc.poll() is None:
            return
        if not V3_PYTHON.exists():
            raise V3Error("V3 is not installed: the isolated environment .venv-v3 is missing (see docs/INSTALLATION.md)", 503)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "VIRTUAL_ENV"))}
        env.update(MPS_ENV, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1",
                   TOKENIZERS_PARALLELISM="false", DO_NOT_TRACK="1")
        self.worker_state = "booting"
        self.proc = subprocess.Popen([str(V3_PYTHON), "-I", str(WORKER)], cwd=ROOT, env=env, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        threading.Thread(target=self._read_events, args=(self.proc,), daemon=True).start()
        threading.Thread(target=self._read_stderr, args=(self.proc,), daemon=True).start()

    def _send(self, obj: dict) -> None:
        if not self.proc or self.proc.poll() is not None or not self.proc.stdin:
            raise V3Error("V3 worker is not running", 503)
        self.proc.stdin.write(json.dumps(obj) + "\n")
        self.proc.stdin.flush()

    def _read_stderr(self, proc) -> None:
        for line in proc.stderr:
            self._stderr_tail = (self._stderr_tail + [line.rstrip()])[-40:]

    def _read_events(self, proc) -> None:
        for line in proc.stdout:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            self._on_event(ev)
        # process ended
        with self.lock:
            if self.proc is proc:
                self.worker_state = "stopped"
                self.proc = None
                if self.active:
                    j = self.jobs[self.active]
                    if j.state not in TERMINAL:
                        j.state = "cancelled" if j.cancel_requested else "error"
                        if j.state == "error":
                            j.error_kind = j.error_kind or "worker_exit"
                            j.error = j.error or f"V3 worker exited (code {proc.poll()}): " + " | ".join(self._stderr_tail[-3:])
                        j.finished = time.time()
                    self.active = None

    def _on_event(self, ev: dict) -> None:
        kind = ev.get("event")
        with self.lock:
            if kind == "ready":
                self.worker_state = "ready" if not self.active else "busy"
                self.worker_info = {"device": ev.get("device"), "dtype": ev.get("dtype"), "pid": self.proc.pid if self.proc else None}
                return
            if kind in ("pong", "unloaded", "booting", "bye", "cancel_ack"):
                return
            j = self.jobs.get(ev.get("job_id") or "")
            if j is None:
                return
            if kind == "started":
                j.state, j.total_steps, j.started = "generating", ev.get("total_steps", 0), j.started or time.time()
            elif kind == "phase":
                j.phase = ev.get("phase", "")
                j.state = {"loading": "loading", "compositing": "compositing"}.get(j.phase, j.state)
            elif kind == "progress":
                j.state, j.step, j.total_steps = "generating", ev.get("step", j.step), ev.get("total_steps", j.total_steps)
            elif kind in ("done", "error", "cancelled"):
                j.finished = time.time()
                if kind == "done":
                    j.state, j.result = "done", ev.get("result")
                elif kind == "cancelled":
                    j.state = "cancelled"
                else:
                    j.state, j.error_kind, j.error = "error", ev.get("kind"), ev.get("message")
                if self.active == j.id:
                    self.active = None
                self.worker_state = "ready"
                self.last_used = time.time()

    def stop_worker(self, reason: str = "") -> bool:
        with self.lock:
            p = self.proc
        if not p:
            return False
        self.worker_state = "stopping"
        try:
            self._send({"cmd": "shutdown"})
            p.wait(timeout=8)
        except Exception:  # noqa: BLE001
            p.terminate()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
        return True

    def shutdown(self) -> None:
        """Server is stopping: never leave a worker (and gigabytes of model memory) behind. A worker in the
        middle of a job would only read 'shutdown' after the job, so it is terminated instead."""
        if self.proc is None or self.proc.poll() is not None:
            return
        if self.active:
            self._kill_worker()
        else:
            self.stop_worker("server shutdown")

    def _kill_worker(self) -> None:
        with self.lock:
            p = self.proc
        if p and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()

    def _watchdog(self) -> None:
        crit_since = None
        while True:
            time.sleep(1.0)
            with self.lock:
                active = self.jobs.get(self.active) if self.active else None
                proc = self.proc
            if active:
                lvl = sysmem.pressure_level()
                active.max_pressure = max(active.max_pressure, lvl)
                crit_since = (crit_since or time.time()) if lvl >= 4 else None
                if crit_since and time.time() - crit_since >= CRITICAL_SUSTAIN_S:
                    active.error_kind = "memory_pressure"
                    active.error = f"system memory pressure stayed CRITICAL for {CRITICAL_SUSTAIN_S:.0f} s; the V3 worker was stopped"
                    active.state = "error"
                    active.finished = time.time()
                    self._kill_worker()
                    crit_since = None
                cancel_at = getattr(active, "_cancel_at", None)
                if active.cancel_requested and active.state not in TERMINAL and cancel_at and time.time() - cancel_at > CANCEL_GRACE_S:
                    self._kill_worker()  # our own child only; _read_events then marks the job cancelled
            elif proc and time.time() - self.last_used > IDLE_SHUTDOWN_S:
                self.stop_worker("idle")

    # ---------------------------------------------------------------- jobs
    def submit(self, *, session_id: str, view_id: str, scene_version: int, camera: dict, render: np.ndarray,
               mask: np.ndarray, mask_stats: dict, crop: list | None, mode: str, outpaint: str, preset: str,
               overrides: dict, prefill: np.ndarray | None = None, edit: str | None = None, force: bool = False) -> Job:
        settings = PR.settings_for(preset, overrides)
        sha = hashlib.sha256(np.packbits(mask).tobytes() + str(mask.shape).encode()).hexdigest()[:16]
        # every input that changes the pixels: the exact render, the exact final mask, the start image and all
        # resolved settings (model, prompt, negative prompt, seed, steps, strength, guidance, candidates, crop
        # strategy, ROI, ...). Same key = same request; a later identical request reuses the finished result.
        h = hashlib.sha256()
        for part in (render.tobytes(), str(render.shape).encode(), sha.encode(),
                     b"" if prefill is None else hashlib.sha256(prefill.tobytes()).digest(),
                     json.dumps(settings, sort_keys=True).encode(), json.dumps(crop).encode()):
            h.update(part)
        key = h.hexdigest()[:20]
        with self.lock:
            if not force:
                for old in sorted(self.jobs.values(), key=lambda j: -j.created):
                    if (old.input_key == key and old.state == "done" and old.result
                            and (old.session_id, old.view_id, old.scene_version) == (session_id, view_id, scene_version)
                            and all(Path(c["path"]).exists() for c in old.result.get("candidates", []))):
                        old.reused += 1
                        return old
            if self.active:
                raise V3Error(f"a V3 reconstruction is already running (job {self.active}); cancel it or wait", 409)
            if not mask.any():
                raise V3Error("the mask is empty: nothing to generate", 400)
            jid = uuid.uuid4().hex[:12]
            d = JOBS_DIR / jid
            d.mkdir(parents=True, exist_ok=True)
            Image.fromarray(render).save(d / "render.png", compress_level=1)
            Image.fromarray(mask.astype(np.uint8) * 255).save(d / "mask.png", compress_level=1)
            if prefill is not None:
                Image.fromarray(prefill).save(d / "prefill.png", compress_level=1)
            j = Job(jid, session_id, view_id, scene_version, camera, mode, outpaint, preset, settings, sha, mask_stats, crop,
                    edit=edit, input_key=key)
            j.effective_steps = PR.effective_steps(settings)
            self.jobs[jid] = j
            self.active = jid
            self.last_used = time.time()
            self._prune()
            j.state = "starting"
            j.started = time.time()
            try:
                self._start_worker()
                self._send({"cmd": "run", "job_id": jid, "render": str(d / "render.png"), "mask": str(d / "mask.png"),
                            "prefill": str(d / "prefill.png") if prefill is not None else None, "out_dir": str(d / "out"),
                            "settings": settings})
            except Exception as e:
                j.state, j.error_kind, j.error, j.finished = "error", "worker_start", str(e), time.time()
                self.active = None
                raise
            return j

    def cancel(self, jid: str) -> Job:
        with self.lock:
            j = self.get(jid)
            if j.state in TERMINAL:
                return j
            j.cancel_requested = True
            j._cancel_at = time.time()  # type: ignore[attr-defined]
        try:
            self._send({"cmd": "cancel", "job_id": jid})
        except V3Error:
            with self.lock:
                j.state, j.finished = "cancelled", time.time()
                if self.active == jid:
                    self.active = None
        return j

    def get(self, jid: str) -> Job:
        j = self.jobs.get(jid)
        if j is None:
            raise V3Error("unknown V3 job (results are kept for the last few jobs only)", 404)
        return j

    def image_path(self, jid: str, idx: int) -> Path:
        j = self.get(jid)
        if j.state != "done" or not j.result:
            raise V3Error(f"job {jid} has no result (state {j.state})", 409)
        cands = j.result.get("candidates", [])
        if not 0 <= idx < len(cands):
            raise V3Error("no such candidate", 404)
        return Path(cands[idx]["path"])

    def _prune(self) -> None:
        old = sorted((j for j in self.jobs.values() if j.state in TERMINAL), key=lambda j: j.created)
        for j in old[:-MAX_JOBS_KEPT] if len(old) > MAX_JOBS_KEPT else []:
            self.jobs.pop(j.id, None)
            shutil.rmtree(JOBS_DIR / j.id, ignore_errors=True)


MANAGER: Manager | None = None


def manager() -> Manager:
    global MANAGER
    if MANAGER is None:
        MANAGER = Manager()
    return MANAGER
