"""V3 worker: a child process of the app, started on explicit request, running in .venv-v3.

Protocol: one JSON object per line. stdin = commands, stdout = events (nothing else is ever written to
stdout; library output is redirected to stderr).
  {"cmd": "ping"}                                  -> {"event": "pong", "memory": {...}}
  {"cmd": "run", "job_id", "render", "mask", "prefill"?, "out_dir", "settings": {...}}
        -> started, phase(loading|prompt|generating|compositing), progress(step, total_steps, ...),
           then exactly one of done(result) | error(kind, message) | cancelled
  {"cmd": "cancel", "job_id"}                      handled immediately by the reader thread
  {"cmd": "unload"} / {"cmd": "shutdown"}
One job at a time: a run that arrives while another is active is answered with error kind 'busy'.
Error kinds: busy, bad_request, model_missing, out_of_memory, memory_pressure, failed.
"""
from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

_OUT = sys.stdout
sys.stdout = sys.stderr  # libraries must never corrupt the event stream
_out_lock = threading.Lock()


def emit(**ev) -> None:
    ev.setdefault("t", round(time.time(), 3))
    with _out_lock:
        _OUT.write(json.dumps(ev, default=str) + "\n")
        _OUT.flush()


def main() -> int:
    from backend.v3 import sysmem
    emit(event="booting", pid=os.getpid())
    import numpy as np
    from PIL import Image
    from backend.v3 import engine as E

    eng = E.Engine()
    guard = sysmem.PressureGuard(E.MemoryPressure)
    eng.guard = guard
    cmds: "queue.Queue[dict]" = queue.Queue()
    state = {"active": None, "cancel": set()}

    def reader():
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                c = json.loads(line)
            except json.JSONDecodeError:
                emit(event="error", kind="bad_request", message="not JSON")
                continue
            if c.get("cmd") == "cancel":
                state["cancel"].add(c.get("job_id"))
                emit(event="cancel_ack", job_id=c.get("job_id"))
            elif c.get("cmd") == "run" and state["active"] is not None:
                emit(event="error", job_id=c.get("job_id"), kind="busy", message=f"job {state['active']} is running")
            else:
                cmds.put(c)
        cmds.put({"cmd": "shutdown"})

    threading.Thread(target=reader, daemon=True).start()
    emit(event="ready", device=eng.device, dtype=str(eng.dtype).replace("torch.", ""), memory=sysmem.snapshot())
    while True:
        c = cmds.get()
        cmd = c.get("cmd")
        if cmd == "shutdown":
            emit(event="bye")
            return 0
        if cmd == "ping":
            emit(event="pong", model=eng.model_id, memory=sysmem.snapshot(), mps=eng.mps_memory())
            continue
        if cmd == "unload":
            eng.unload()
            emit(event="unloaded", memory=sysmem.snapshot())
            continue
        if cmd != "run":
            emit(event="error", kind="bad_request", message=f"unknown command {cmd!r}")
            continue
        jid = c.get("job_id")
        state["active"] = jid
        t0 = time.perf_counter()
        guard.count = 0
        job_peak = sysmem.reset_interval_peak()   # per-job peak; lifetime max would carry an earlier, larger model
        try:
            st = E.Settings(**c.get("settings", {}))
            if st.model not in E.MODELS:
                raise ValueError(f"unknown model {st.model}")
            render = np.asarray(Image.open(c["render"]).convert("RGB"))
            mask = np.asarray(Image.open(c["mask"]).convert("L")) > 127
            prefill = np.asarray(Image.open(c["prefill"]).convert("RGB")) if c.get("prefill") else None
            out_dir = Path(c["out_dir"])
            out_dir.mkdir(parents=True, exist_ok=True)
            emit(event="started", job_id=jid, total_steps=eng.steps_per_candidate(st) * st.candidates, memory=sysmem.snapshot())
            if eng.model_id != st.model:
                emit(event="phase", job_id=jid, phase="loading", model=st.model)

            def progress(p):
                emit(event="progress", job_id=jid, elapsed_s=round(time.perf_counter() - t0, 2), **p)

            def cancel():
                return jid in state["cancel"]

            res = eng.inpaint(render, mask, st, prefill=prefill, on_progress=progress, cancel=cancel)
            emit(event="phase", job_id=jid, phase="compositing")
            cands = []
            for i, cand in enumerate(res["candidates"]):
                p = out_dir / f"candidate_{i}.png"
                Image.fromarray(cand["final"]).save(p, compress_level=1)
                cands.append({k: v for k, v in cand.items() if k not in ("final", "generated")} | {"path": str(p),
                             "preserved": bool(np.array_equal(cand["final"][~mask], render[~mask]))})
            mem = sysmem.snapshot()
            mem["job_max_phys_footprint"] = mem.get("interval_max_phys_footprint") if job_peak else None
            result = {k: v for k, v in res.items() if k != "candidates"} | {"candidates": cands,
                      "elapsed_s": round(time.perf_counter() - t0, 2), "memory": mem, "mps": eng.mps_memory(),
                      "max_pressure_level": guard.max_level}
            (out_dir / "result.json").write_text(json.dumps(result, indent=1, default=str))
            emit(event="done", job_id=jid, result=result)
        except E.Cancelled:
            emit(event="cancelled", job_id=jid, elapsed_s=round(time.perf_counter() - t0, 2))
        except E.MemoryPressure as e:
            eng.unload()
            emit(event="error", job_id=jid, kind="memory_pressure", message=str(e))
        except FileNotFoundError as e:
            emit(event="error", job_id=jid, kind="model_missing", message=str(e))
        except (ValueError, KeyError, TypeError) as e:
            emit(event="error", job_id=jid, kind="bad_request", message=f"{type(e).__name__}: {e}")
        except RuntimeError as e:
            oom = "out of memory" in str(e).lower()
            if oom:
                eng.unload()
            emit(event="error", job_id=jid, kind="out_of_memory" if oom else "failed", message=str(e)[:500])
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            emit(event="error", job_id=jid, kind="failed", message=f"{type(e).__name__}: {str(e)[:500]}")
        finally:
            state["active"] = None
            state["cancel"].discard(jid)


if __name__ == "__main__":
    raise SystemExit(main())
