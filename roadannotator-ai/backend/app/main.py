"""RoadAnnotator AI backend entry point.  Run:  uvicorn app.main:app  (from the backend folder)."""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import Settings, get_settings
from .db import make_engine, make_session_factory, run_migrations
from .routers import auth, segments, sensors, spec, system
from .security import LoginThrottle
from .services import jobs as jobs_service
from .services import segments_service as seg
from .services import spec_service
from .services.secrets_store import SecretStore


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{(settings.data_dir / 'roadannotator.db').as_posix()}"
        run_migrations(url)
        engine = make_engine(url)
        app.state.engine = engine
        app.state.session_factory = make_session_factory(engine)
        app.state.secrets = SecretStore(settings)
        app.state.jobs = jobs_service.JobManager(app.state, app.state.session_factory, settings.max_concurrent_jobs)
        jobs_service.register_default_handlers(app.state.jobs)
        with app.state.session_factory() as db:
            spec_service.ensure_seed(db, settings.spec_seed_path)
        app.state.jobs.recover()
        yield
        app.state.jobs.shutdown()
        engine.dispose()

    app = FastAPI(title="RoadAnnotator AI", version=settings.app_version, lifespan=lifespan,
                  docs_url="/api/docs" if settings.enable_api_docs else None,
                  redoc_url=None, openapi_url="/api/openapi.json" if settings.enable_api_docs else None)
    app.state.settings = settings
    app.state.segments_client_factory = seg.default_client_factory  # replaced by a fake in tests
    app.state.asset_transport = None  # tests inject an httpx mock transport
    app.state.throttle = LoginThrottle(settings.login_max_failures, settings.login_lock_minutes)

    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=True,
                       allow_methods=["GET", "POST", "PUT", "DELETE"], allow_headers=["Content-Type", "X-CSRF-Token"])

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Content-Security-Policy",
                                    "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'")
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    @app.exception_handler(seg.GatewayError)
    async def gateway_error(_: Request, exc: seg.GatewayError):
        return JSONResponse(status_code=exc.status, content={"detail": {"code": exc.code, "message": exc.message}})

    for r in (auth.router, system.router, segments.router, spec.router, sensors.router):
        app.include_router(r)

    dist: Path = settings.frontend_dist
    if dist.is_dir() and (dist / "index.html").exists():
        if (dist / "assets").is_dir():
            app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def spa(full_path: str):
            if full_path.startswith("api/"):
                return JSONResponse(status_code=404, content={"detail": "Not found."})
            candidate = (dist / full_path).resolve()
            if full_path and candidate.is_file() and dist.resolve() in candidate.parents:
                return FileResponse(candidate)
            return FileResponse(dist / "index.html")

    return app


app = create_app()
