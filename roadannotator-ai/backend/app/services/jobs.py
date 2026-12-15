"""Persistent background jobs with progress, cancellation and restart recovery.

Jobs run in worker threads, never in the request thread, so the website stays responsive.
A job interrupted by a restart is marked 'interrupted' (never silently re-run).
"""
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import Job, utcnow
from . import segments_service as seg


class JobCancelled(Exception):
    pass


class JobContext:
    def __init__(self, manager: "JobManager", job_id: str, params: dict, event: threading.Event):
        self._m, self.job_id, self.params, self._event = manager, job_id, params or {}, event

    def progress(self, fraction: float, message: str | None = None) -> None:
        with self._m.session_factory() as db:
            job = db.get(Job, self.job_id)
            if job:
                job.progress = max(0.0, min(1.0, fraction))
                if message:
                    job.message = message[:255]
                db.commit()

    def cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self.cancelled():
            raise JobCancelled()

    @property
    def app_state(self):
        return self._m.app_state

    def db(self) -> Session:
        return self._m.session_factory()


Handler = Callable[[JobContext], dict]


class JobManager:
    def __init__(self, app_state, session_factory, max_workers: int):
        self.app_state, self.session_factory = app_state, session_factory
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="ra-job")
        self._events: dict[str, threading.Event] = {}
        self._handlers: dict[str, Handler] = {}

    def register(self, job_type: str, fn: Handler) -> None:
        self._handlers[job_type] = fn

    def recover(self) -> int:
        with self.session_factory() as db:
            stuck = list(db.scalars(select(Job).where(Job.status.in_(["queued", "running"]))))
            for j in stuck:
                j.status, j.message, j.finished_at = "interrupted", "Interrupted by a restart. Start it again if needed.", utcnow()
            db.commit()
            return len(stuck)

    def submit(self, job_type: str, params: dict, username: str | None) -> str:
        if job_type not in self._handlers:
            raise ValueError(f"Unknown job type '{job_type}'.")
        job_id = str(uuid.uuid4())
        with self.session_factory() as db:
            db.add(Job(id=job_id, type=job_type, status="queued", params=params, created_by=username))
            db.commit()
        self._events[job_id] = threading.Event()
        self._pool.submit(self._run, job_id)
        return job_id

    def cancel(self, job_id: str) -> bool:
        with self.session_factory() as db:
            job = db.get(Job, job_id)
            if not job or job.status not in ("queued", "running"):
                return False
            job.cancel_requested = True
            db.commit()
        ev = self._events.get(job_id)
        if ev:
            ev.set()
        return True

    def _run(self, job_id: str) -> None:
        event = self._events.setdefault(job_id, threading.Event())
        with self.session_factory() as db:
            job = db.get(Job, job_id)
            if event.is_set() or not job:
                if job:
                    job.status, job.finished_at, job.message = "cancelled", utcnow(), "Cancelled before it started."
                    db.commit()
                return
            job.status, job.started_at = "running", utcnow()
            params, job_type = job.params or {}, job.type
            db.commit()
        status, result, error, message = "succeeded", None, None, "Done."
        try:
            result = self._handlers[job_type](JobContext(self, job_id, params, event))
        except (JobCancelled, seg.ScanCancelled):
            status, message = "cancelled", "Cancelled."
        except seg.GatewayError as exc:
            status, error, message = "failed", exc.message, exc.message
        except Exception as exc:  # never swallowed silently: recorded on the job
            status, error, message = "failed", f"{type(exc).__name__}: {exc}"[:2000], "Failed."
        with self.session_factory() as db:
            job = db.get(Job, job_id)
            job.status, job.result, job.error, job.message = status, result, error, message
            job.progress = 1.0 if status == "succeeded" else job.progress
            job.finished_at = utcnow()
            db.commit()
        self._events.pop(job_id, None)

    def shutdown(self) -> None:
        for ev in self._events.values():
            ev.set()
        self._pool.shutdown(wait=False, cancel_futures=True)


# ---- handlers -------------------------------------------------------------------------------------------

def selftest(ctx: JobContext) -> dict:
    """Diagnostic job that exercises progress and cancellation of the job system itself."""
    steps = max(1, min(int(ctx.params.get("steps", 5)), 50))
    delay = max(0.0, min(float(ctx.params.get("delay", 0.2)), 2.0))
    for i in range(steps):
        ctx.check()
        time.sleep(delay)
        ctx.progress((i + 1) / steps, f"Step {i + 1} of {steps}")
    return {"steps": steps}


def scan_dataset(ctx: JobContext) -> dict:
    identifier = ctx.params["identifier"]
    labelset = ctx.params.get("labelset") or "ground-truth"
    with ctx.db() as db:
        client = seg.connect(ctx.app_state, db)
    return seg.scan_samples(client, identifier, labelset, ctx.progress, ctx.cancelled)


def inspect_assets(ctx: JobContext) -> dict:
    """Fetch fresh signed links through the official SDK, then inspect a few assets (bounded, nothing stored)."""
    import json
    from pathlib import Path
    from ..models import SensorManifest
    from ..sensors import inspection
    from ..sensors.service import analyse  # noqa: F401  (report already stored)
    mid = int(ctx.params["manifest_id"])
    with ctx.db() as db:
        m = db.get(SensorManifest, mid)
        report, uuid_ = m.report, m.sample_uuid
        sanitized = json.loads(Path(m.stored_path).read_text(encoding="utf-8"))
        client = seg.connect(ctx.app_state, db)
    ctx.progress(0.02, "Requesting fresh asset links from Segments.ai")
    sample = seg.call(client.get_sample, uuid_, include_signed_url=True)
    fresh = inspection.signed_map(seg.to_plain(getattr(sample, "attributes", None)) or {})
    if not fresh:
        raise seg.GatewayError(409, "no_signed_links", "Segments.ai returned no signed asset links for this sample.")
    attrs = sanitized.get("attributes", sanitized)
    return inspection.inspect(report, attrs.get("ortho_images") or [], fresh, list(ctx.params.get("frame_indices", [0])),
                              bool(ctx.params.get("include_ortho", True)),
                              allowed_hosts=ctx.app_state.settings.asset_hosts, transport=ctx.app_state.asset_transport,
                              progress=ctx.progress, cancelled=ctx.cancelled)


def register_default_handlers(manager: JobManager) -> None:
    manager.register("sensors.inspect_assets", inspect_assets)
    manager.register("system.selftest", selftest)
    manager.register("segments.scan_dataset", scan_dataset)
