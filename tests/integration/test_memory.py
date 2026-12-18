"""Repeated-use memory test: many photo -> depth -> render -> AI cycles must not grow without bound."""
import gc
import os

import psutil
from fastapi.testclient import TestClient

from backend import config
from backend.main import create_app
from tests.conftest import ROOT

ITEMS = ["desk", "portrait_car", "landscape_lake", "architecture_concert_hall", "synthetic_disc_layers", "street_alley"]


def test_repeated_use_memory_is_bounded():
    c = TestClient(create_app(preload=False))
    proc = psutil.Process(os.getpid())
    rss = []
    for i in range(18):
        sid = c.post(f"/api/sessions/gallery/{ITEMS[i % len(ITEMS)]}").json()["session"]
        assert c.post(f"/api/sessions/{sid}/depth").status_code == 200
        for tx in (0.04, -0.04):
            vid = c.post(f"/api/sessions/{sid}/render", json={"camera": {"tx": tx}}).json()["view_id"]
            assert c.post(f"/api/sessions/{sid}/views/{vid}/inpaint").status_code == 200
        gc.collect()
        rss.append(proc.memory_info().rss / 2**20)
    from backend.services import pipeline as P
    assert len(P.STORE.sessions) <= config.MAX_SESSIONS
    assert len(list(config.SESSIONS_DIR.iterdir())) <= config.MAX_SESSIONS
    warm = max(rss[5:9])
    late = max(rss[-4:])
    out = ROOT / "artifacts" / "test_runs" / "memory.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    import json
    out.write_text(json.dumps({"cycles": len(rss), "rss_mb": [round(x, 1) for x in rss], "warm_peak_mb": round(warm, 1),
                               "late_peak_mb": round(late, 1), "growth_mb": round(late - warm, 1)}, indent=1))
    assert late - warm < 300, rss
    c.delete("/api/sessions")
