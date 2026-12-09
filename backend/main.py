"""FastAPI application entry point for WeldSight-Q."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.api.routes import router as api_router
from backend.config import PROJECT_ROOT, resolve_project_path
from backend.service import WeldSightService


def create_app(warmup: bool = True, config_path: Path | str | None = None) -> FastAPI:
    service = WeldSightService(config_path=config_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if warmup:
            service.warmup_models()
        yield

    app = FastAPI(
        title="WeldSight-Q API",
        description="Quality-Aware Multi-Model Radiographic Weld Inspection System",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.weldsight_service = service

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router)

    artifacts_dir = resolve_project_path(
        service.cfg.get("runtime", {}).get("artifacts_dir", "runtime_data/inspections")
    )
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/artifacts", StaticFiles(directory=str(artifacts_dir)), name="artifacts")

    frontend_dir = PROJECT_ROOT / "frontend"
    if frontend_dir.exists():
        app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="frontend_static")

        @app.get("/", include_in_schema=False)
        def serve_index():
            return FileResponse(str(frontend_dir / "index.html"))

    return app


app = create_app(warmup=True)
