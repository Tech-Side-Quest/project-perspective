"""PERSPECTIVE server — FastAPI app, bound to 127.0.0.1 only. Run via ./scripts/start.sh."""
from __future__ import annotations

import logging
import os
import shutil

from fastapi import FastAPI
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import config
from .api.routes import install_error_handlers, router
from .api.v3_routes import router as v3_router
from .api.v4_routes import router as v4_router
from .services import registry


def create_app(preload: bool = True) -> FastAPI:
    app = FastAPI(title="PERSPECTIVE — Tech Side Quest EP.004", docs_url=None, redoc_url=None, openapi_url=None)
    # Reject requests whose Host header is not local (DNS-rebinding protection).
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
    install_error_handlers(app)
    app.include_router(router)
    app.include_router(v3_router)
    app.include_router(v4_router)

    @app.middleware("http")
    async def security_headers(request, call_next):
        resp = await call_next(request)
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; "
            # V4: Spark (Gaussian splat renderer) compiles WebAssembly and runs its sorter in a blob: worker
            "script-src 'self' 'wasm-unsafe-eval'; worker-src 'self' blob:; connect-src 'self'; font-src 'self'; "
            "object-src 'none'; frame-ancestors 'none'")
        return resp

    # Privacy: sessions never outlive the server process.
    shutil.rmtree(config.SESSIONS_DIR, ignore_errors=True)
    config.SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

    if config.GALLERY_DIR.exists():
        app.mount("/gallery", StaticFiles(directory=config.GALLERY_DIR), name="gallery")
    if config.FRONTEND_DIST.exists():
        app.mount("/assets", StaticFiles(directory=config.FRONTEND_DIST / "assets"), name="assets")

        @app.get("/")
        def index():
            return FileResponse(config.FRONTEND_DIST / "index.html", headers={"Cache-Control": "no-store"})

        @app.get("/studio")
        def studio():
            p = config.FRONTEND_DIST / "studio.html"
            if not p.exists():
                return JSONResponse({"error": "studio not built"}, status_code=503)
            return FileResponse(p, headers={"Cache-Control": "no-store"})

        @app.get("/favicon.svg")
        def favicon():
            return FileResponse(config.FRONTEND_DIST / "favicon.svg")
    else:
        @app.get("/")
        def no_frontend():
            return JSONResponse({"error": "frontend not built: run ./scripts/setup.sh"}, status_code=503)

    def _stop_v3_worker():
        from .v3 import jobs
        if jobs.MANAGER is not None:
            jobs.MANAGER.shutdown()
    app.router.on_shutdown.append(_stop_v3_worker)

    def _stop_v4_worker():
        from .v4 import jobs as v4jobs
        if v4jobs.MANAGER is not None:
            v4jobs.MANAGER.stop_worker()
    app.router.on_shutdown.append(_stop_v4_worker)

    if preload and os.environ.get("PERSPECTIVE_NO_PRELOAD") != "1":
        registry.preload_async()
    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=config.HOST, port=config.PORT, log_level="info")
