"""V4 worker: a child process of the app, started on explicit request, running in .venv-v4.

Protocol: one JSON object per line on stdin (commands) and stdout (events; nothing else is written to stdout).
  {"cmd": "ping"}
  {"cmd": "sharp",  "job_id", "image", "out_dir", "f_px"?}          single photo -> scene.ply (SHARP, fp32)
  {"cmd": "render", "job_id", "ply", "viewmat", "K", "size", "out"}  reference render of a camera -> PNG
  {"cmd": "cancel", "job_id"}   handled by the reader thread (SHARP cannot be interrupted mid-forward: it
                                finishes its pass, then the result is discarded)
  {"cmd": "shutdown"}
Events: started, stage(name), done(result) | error(kind, message) | cancelled.
Memory policy: ONE heavy model at a time. SHARP is loaded for a job and unloaded right after it. Nothing stays
resident between jobs.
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
sys.stdout = sys.stderr
_lock = threading.Lock()


def emit(**ev) -> None:
    ev.setdefault("t", round(time.time(), 3))
    with _lock:
        _OUT.write(json.dumps(ev, default=str) + "\n")
        _OUT.flush()


class Cancelled(Exception):
    pass


def run_sharp(c: dict, state: dict) -> dict:
    import math
    import numpy as np
    from PIL import Image, ImageOps
    from backend.v4 import sharp_engine as SE
    from backend.v3 import sysmem
    jid, out = c["job_id"], Path(c["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    im = ImageOps.exif_transpose(Image.open(c["image"])).convert("RGB")
    rgb = np.asarray(im)
    h, w = rgb.shape[:2]
    if c.get("f_px"):
        f_px, f_src = float(c["f_px"]), "given"
    else:
        from sharp.utils import io as sio
        _, _, f_px = sio.load_rgb(Path(c["image"]))
        f_src = "EXIF (SHARP loader; 30 mm equivalent when absent)"
    emit(event="stage", job_id=jid, stage="loading", detail="SHARP checkpoint (2.8 GB, fp32)")
    eng = SE.SharpEngine(precision="fp32")
    eng.load()
    if jid in state["cancel"]:
        eng.unload()
        raise Cancelled()
    emit(event="stage", job_id=jid, stage="predicting", detail=f"1536x1536 network pass on {eng.device}")
    g, st = eng.predict(rgb, f_px)
    emit(event="stage", job_id=jid, stage="saving")
    SE.save(g, f_px, (w, h), out / "scene.ply")
    del g
    eng.unload()
    import gc
    gc.collect()
    if jid in state["cancel"]:
        raise Cancelled()
    Image.fromarray(rgb).save(out / "input.png")
    st.update({"f_px": f_px, "f_source": f_src, "load_s": round(eng.load_s, 2), "params": eng.params,
               "checkpoint": SE.CHECKPOINT.name, "checkpoint_sha256": SE.CHECKPOINT_SHA256,
               "hfov_deg": round(math.degrees(2 * math.atan(w / 2 / f_px)), 2), "size": [w, h],
               "ply_bytes": (out / "scene.ply").stat().st_size, "after_unload": sysmem.snapshot()})
    (out / "sharp.json").write_text(json.dumps(st, indent=1))
    return st


def run_render(c: dict) -> dict:
    import numpy as np
    from PIL import Image
    from backend.v4 import splat_render as SR
    sp, _ = SR.load_ply(c["ply"])
    w, h = c["size"]
    t = time.perf_counter()
    r = SR.render(sp, np.array(c["viewmat"], float), np.array(c["K"], float), int(w), int(h))
    Path(c["out"]).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(r["rgb"], 0, 1) * 255 + 0.5).astype(np.uint8)).save(c["out"])
    a = Path(c["out"]).with_suffix(".alpha.png")
    Image.fromarray((np.clip(r["alpha"], 0, 1) * 255 + 0.5).astype(np.uint8)).save(a)
    return {"out": c["out"], "alpha": str(a), "render_s": round(time.perf_counter() - t, 2),
            "coverage": round(float((r["alpha"] > 0.5).mean()), 4), "stats": r["stats"]}


def main() -> int:
    from backend.v3 import sysmem
    emit(event="ready", pid=os.getpid(), memory=sysmem.snapshot())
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
            elif c.get("cmd") in ("sharp", "render") and state["active"] is not None:
                emit(event="error", job_id=c.get("job_id"), kind="busy", message=f"job {state['active']} is running")
            else:
                cmds.put(c)
        cmds.put({"cmd": "shutdown"})

    threading.Thread(target=reader, daemon=True).start()
    while True:
        c = cmds.get()
        cmd = c.get("cmd")
        if cmd == "shutdown":
            emit(event="bye")
            return 0
        if cmd == "ping":
            emit(event="pong", memory=sysmem.snapshot())
            continue
        if cmd not in ("sharp", "render"):
            emit(event="error", kind="bad_request", message=f"unknown command {cmd!r}")
            continue
        jid = c.get("job_id")
        state["active"] = jid
        t0 = time.perf_counter()
        sysmem.reset_interval_peak()
        try:
            emit(event="started", job_id=jid, kind=cmd)
            res = run_sharp(c, state) if cmd == "sharp" else run_render(c)
            mem = sysmem.snapshot()
            emit(event="done", job_id=jid, result=res, elapsed_s=round(time.perf_counter() - t0, 2),
                 worker_peak_gb=round((mem.get("interval_max_phys_footprint") or 0) / 2 ** 30, 2))
        except Cancelled:
            emit(event="cancelled", job_id=jid, elapsed_s=round(time.perf_counter() - t0, 2))
        except FileNotFoundError as e:
            emit(event="error", job_id=jid, kind="missing", message=str(e))
        except (ValueError, KeyError, TypeError) as e:
            traceback.print_exc()
            emit(event="error", job_id=jid, kind="bad_request", message=f"{type(e).__name__}: {e}")
        except RuntimeError as e:
            traceback.print_exc()
            kind = "out_of_memory" if "out of memory" in str(e).lower() else "failed"
            emit(event="error", job_id=jid, kind=kind, message=str(e)[:500])
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            emit(event="error", job_id=jid, kind="failed", message=f"{type(e).__name__}: {str(e)[:500]}")
        finally:
            state["active"] = None
            state["cancel"].discard(jid)


if __name__ == "__main__":
    raise SystemExit(main())
