"""Measure the V1/V2 pipeline (and optionally V4) against a RUNNING server, on the bundled gallery photos.

    .venv/bin/python scripts/benchmark_pipeline.py                # V1 + V2 on six CC0 gallery photos
    .venv/bin/python scripts/benchmark_pipeline.py --v4 desk      # also one real SHARP build (~12 GB peak)

Writes benchmarks/pipeline_<date>.json and prints a table. Timings come from the server's own measurements
(wall clock around each model call); memory is the server's RSS and, for V4, the worker's peak physical
footprint. Numbers depend on the machine, power source and background load, which are recorded too.
These are timings on real photos, NOT accuracy measurements: no ground truth exists for these photos.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PHOTOS = ["desk", "indoor_living_room", "architecture_concert_hall", "landscape_lake", "street_alley", "thin_bicycles"]
CAMERA = {"orbit_az": 4.0, "orbit_el": 1.5, "pivot_z": 2.0}


def call(base: str, path: str, method: str = "GET", body=None, raw: bytes | None = None, ctype: str | None = None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    headers = {"Content-Type": ctype or "application/json"} if data is not None else {}
    req = urllib.request.Request(base + path, method=method, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())


def machine() -> dict:
    def sysctl(k):
        try:
            return subprocess.run(["sysctl", "-n", k], capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""
    return {"chip": sysctl("machdep.cpu.brand_string"), "memory_gb": round(int(sysctl("hw.memsize") or 0) / 2 ** 30, 1),
            "macos": platform.mac_ver()[0], "python": platform.python_version()}


def run_v12(base: str, photo: str, engine: str) -> dict:
    sid = call(base, f"/api/sessions/gallery/{photo}", "POST")["session"]
    try:
        t = time.perf_counter()
        d = call(base, f"/api/sessions/{sid}/depth", "POST")
        depth_wall = (time.perf_counter() - t) * 1000
        sc = call(base, f"/api/sessions/{sid}/scene", "POST", {"engine": engine})["scene"]
        v = call(base, f"/api/sessions/{sid}/render", "POST", {"camera": CAMERA})
        a = call(base, f"/api/sessions/{sid}/views/{v['view_id']}/inpaint", "POST")["ai"]
        dep = d.get("depth") or {}
        mesh = sc.get("mesh") or {}
        return {"photo": photo, "engine": engine, "working_size": dep.get("working_size"),
                "depth_inference_ms": dep.get("inference_ms"), "depth_total_ms": dep.get("total_ms") or round(depth_wall, 1),
                "mesh_build_ms": mesh.get("build_ms") or sc.get("build_ms"), "triangles": mesh.get("triangles"),
                "render_ms": v["stats"].get("render_ms"), "mask_ms": v["stats"].get("mask_ms"),
                "missing_fraction": v["stats"].get("coverage"), "lama_total_ms": a.get("total_ms"), "lama_crops": len(a.get("crops", [])),
                "valid_pixels_preserved": a.get("preserved_valid_pixels")}
    finally:
        call(base, f"/api/sessions/{sid}", "DELETE")


def run_v4(base: str, photo: str) -> dict:
    p = ROOT / "gallery" / "photos" / f"{photo}.jpg"
    boundary = "----perspectivebench"
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"mode\"\r\n\r\nsingle\r\n"
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"{p.name}\"\r\nContent-Type: image/jpeg\r\n\r\n").encode() \
        + p.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    m = call(base, "/api/v4/scenes", "POST", raw=body, ctype=f"multipart/form-data; boundary={boundary}")
    sid = m["id"]
    try:
        t = time.perf_counter()
        j = call(base, f"/api/v4/scenes/{sid}/build", "POST", {})
        while j["state"] not in ("done", "error", "cancelled"):
            time.sleep(1)
            j = call(base, f"/api/v4/jobs/{j['id']}")
        wall = time.perf_counter() - t
        if j["state"] != "done":
            return {"photo": photo, "error": j.get("error")}
        meta = call(base, f"/api/v4/scenes/{sid}")
        r = meta["result"]
        cam = meta["cameras"][0]
        w, h = cam["size"]
        out = {"photo": photo, "build_wall_s": round(wall, 1), "load_s": r.get("load_s"), "predict_s": r.get("predict_s"),
               "gaussians": r.get("gaussians"), "ply_mb": round(r.get("ply_bytes", 0) / 1e6, 1),
               "peak_footprint_gb": r.get("peak_footprint_gb"), "max_pressure": r.get("max_pressure"),
               "swap_growth_gb": round((r.get("swap_after_gb") or 0) - (r.get("swap_before_gb") or 0), 2), "device": r.get("device")}
        for scale in (0.5, 1.0):
            K = [[cam["K"][0][0] * scale, 0, cam["K"][0][2] * scale], [0, cam["K"][1][1] * scale, cam["K"][1][2] * scale], [0, 0, 1]]
            rj = call(base, f"/api/v4/scenes/{sid}/render", "POST", {"viewmat": cam["viewmat"], "K": K, "size": [round(w * scale), round(h * scale)]})
            while rj["state"] not in ("done", "error", "cancelled"):
                time.sleep(0.5)
                rj = call(base, f"/api/v4/jobs/{rj['id']}")
            out[f"reference_render_{round(w * scale)}x{round(h * scale)}_s"] = (rj.get("result") or {}).get("render_s")
        return out
    finally:
        call(base, f"/api/v4/scenes/{sid}", "DELETE")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=None, help="server URL (default: from runtime/server.port, else 8770)")
    ap.add_argument("--photos", nargs="*", default=PHOTOS)
    ap.add_argument("--v4", nargs="?", const="desk", default=None, help="also run one real SHARP build on this gallery photo")
    a = ap.parse_args()
    pf = ROOT / "runtime" / "server.port"
    base = a.url or f"http://127.0.0.1:{pf.read_text().strip() if pf.exists() else '8770'}"
    sysinfo = call(base, "/api/system")
    rec = {"date": time.strftime("%Y-%m-%d %H:%M"), "machine": machine(), "power": sysinfo.get("power"),
           "low_power_mode": sysinfo.get("low_power_mode"), "camera": CAMERA, "v1_v2": [], "v4": None}
    for photo in a.photos:
        for engine in ("v1", "v2"):
            r = run_v12(base, photo, engine)
            rec["v1_v2"].append(r)
            print(f"{engine} {photo:28s} depth {r['depth_total_ms']} ms · mesh {r['mesh_build_ms']} ms · render {r['render_ms']} ms · "
                  f"LaMa {r['lama_total_ms']} ms · missing {r['missing_fraction']}", flush=True)
    rec["server_rss_mb"] = call(base, "/api/system").get("process_rss_mb")
    for engine in ("v1", "v2"):
        rows = [r for r in rec["v1_v2"] if r["engine"] == engine]
        rec[f"{engine}_median"] = {k: round(statistics.median(r[k] for r in rows if r[k] is not None), 1)
                                   for k in ("depth_total_ms", "mesh_build_ms", "render_ms", "lama_total_ms")}
        print(engine, "median", rec[f"{engine}_median"])
    if a.v4:
        rec["v4"] = run_v4(base, a.v4)
        print("v4", rec["v4"])
    out = ROOT / "benchmarks" / f"pipeline_{time.strftime('%Y%m%d')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    print("wrote", out.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
