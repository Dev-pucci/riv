from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..models import AppSetting, AuditEvent, Job, ModelVersion, SensorManifest
from ..security import Principal, get_db, require
from ..services import spec_service
from ..services.audit import audit
from ..services.secrets_store import SEGMENTS_KEY

router = APIRouter(prefix="/api", tags=["system"])

# Editable settings. Everything else is read-only runtime information.
SETTING_RULES = {
    "default_labelset": (str, 1, 64),
    "processing_frame_interval": (int, 1, 1000),
    "processing_max_samples": (int, 1, 100000),
}


def get_setting(db: Session, key: str, default=None):
    row = db.get(AppSetting, key)
    return row.value if row else default


def put_setting(db: Session, key: str, value) -> None:
    row = db.get(AppSetting, key)
    if row:
        row.value = value
    else:
        db.add(AppSetting(key=key, value=value))
    db.commit()


def job_out(j: Job) -> dict:
    return {"id": j.id, "type": j.type, "status": j.status, "progress": j.progress, "message": j.message,
            "params": j.params, "result": j.result, "error": j.error, "created_by": j.created_by,
            "created_at": j.created_at.isoformat() + "Z", "started_at": j.started_at and j.started_at.isoformat() + "Z",
            "finished_at": j.finished_at and j.finished_at.isoformat() + "Z"}


@router.get("/system/status")
def status(request: Request, p: Principal = Depends(require("viewer")), db: Session = Depends(get_db)):
    s = request.app.state.settings
    active, latest = spec_service.active_spec(db), spec_service.latest_spec(db)
    counts = dict(db.execute(select(Job.status, func.count()).group_by(Job.status)).all())
    active_model = db.scalar(select(ModelVersion).where(ModelVersion.status == "active").limit(1))
    errors = db.scalars(select(Job).where(Job.status == "failed").order_by(Job.created_at.desc()).limit(5))
    failed_audit = db.scalars(select(AuditEvent).where(AuditEvent.ok.is_(False)).order_by(AuditEvent.id.desc()).limit(5))
    latest_manifest = db.scalar(select(SensorManifest).order_by(SensorManifest.id.desc()).limit(1))
    return {
        "version": s.app_version,
        "sensors": {"manifest_count": db.scalar(select(func.count()).select_from(SensorManifest)),
                    "latest": ({"name": latest_manifest.name, "frames": latest_manifest.frame_count,
                                "cameras": latest_manifest.camera_count, "format": latest_manifest.adapter}
                               if latest_manifest else None)},
        "segments": {"api_key_configured": request.app.state.secrets.has(db, SEGMENTS_KEY),
                     "selected_dataset": get_setting(db, "selected_dataset")},
        "spec": {"active_version": active.version if active else None,
                 "latest_version": latest.version if latest else None,
                 "latest_status": latest.status if latest else None},
        "model": {"active": ({"name": active_model.name, "version": active_model.version} if active_model else None),
                  "registered_count": db.scalar(select(func.count()).select_from(ModelVersion))},
        "jobs": counts,
        "recent_errors": [{"source": "job", "type": j.type, "message": j.error, "at": j.created_at.isoformat() + "Z"} for j in errors]
                         + [{"source": "audit", "type": e.action, "message": e.target, "at": e.ts.isoformat() + "Z"} for e in failed_audit],
        "phase_notes": "AI engine, training and pre-label upload are not built yet (Phases 5 to 10).",
    }


@router.get("/settings")
def read_settings(request: Request, p: Principal = Depends(require("viewer")), db: Session = Depends(get_db)):
    s = request.app.state.settings
    return {
        "editable": {k: get_setting(db, k) for k in SETTING_RULES},
        "rules": {k: {"type": t.__name__, "min": lo, "max": hi} for k, (t, lo, hi) in SETTING_RULES.items()},
        "runtime": {"version": s.app_version, "data_dir": str(s.data_dir), "max_upload_mb": s.max_upload_mb,
                    "session_ttl_hours": s.session_ttl_hours, "cookie_secure": s.cookie_secure,
                    "max_concurrent_jobs": s.max_concurrent_jobs},
    }


class SettingsUpdate(BaseModel):
    values: dict


@router.put("/settings")
def update_settings(body: SettingsUpdate, p: Principal = Depends(require("admin")), db: Session = Depends(get_db)):
    for key, value in body.values.items():
        if key not in SETTING_RULES:
            raise HTTPException(422, f"'{key}' is not an editable setting.")
        typ, lo, hi = SETTING_RULES[key]
        if typ is int and (isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi):
            raise HTTPException(422, f"{key} must be a whole number from {lo} to {hi}.")
        if typ is str and (not isinstance(value, str) or not lo <= len(value.strip()) <= hi):
            raise HTTPException(422, f"{key} must be text of {lo} to {hi} characters.")
    for key, value in body.values.items():
        put_setting(db, key, value.strip() if isinstance(value, str) else value)
    audit(db, p.username, "settings.update", detail=body.values)
    return {"ok": True}


@router.get("/audit")
def audit_log(limit: int = 100, p: Principal = Depends(require("viewer")), db: Session = Depends(get_db)):
    rows = db.scalars(select(AuditEvent).order_by(AuditEvent.id.desc()).limit(max(1, min(limit, 500))))
    return [{"id": e.id, "ts": e.ts.isoformat() + "Z", "actor": e.actor, "action": e.action, "target": e.target,
             "detail": e.detail, "ok": e.ok} for e in rows]


@router.get("/models")
def models(p: Principal = Depends(require("viewer")), db: Session = Depends(get_db)):
    rows = db.scalars(select(ModelVersion).order_by(ModelVersion.id.desc()))
    return [{"id": m.id, "name": m.name, "version": m.version, "architecture": m.architecture, "status": m.status,
             "spec_version": m.spec_version, "dataset_version": m.dataset_version, "metrics": m.metrics,
             "created_at": m.created_at.isoformat() + "Z", "notes": m.notes} for m in rows]


@router.get("/sync-history")
def sync_history(limit: int = 200, p: Principal = Depends(require("viewer")), db: Session = Depends(get_db)):
    from ..models import PreLabelUpload
    rows = db.scalars(select(PreLabelUpload).order_by(PreLabelUpload.id.desc()).limit(max(1, min(limit, 1000))))
    return [{"id": r.id, "dataset": r.dataset, "sample_uuid": r.sample_uuid, "frame_id": r.frame_id,
             "labelset": r.labelset, "model_version": r.model_version, "spec_version": r.spec_version,
             "status": r.status, "dry_run": r.dry_run, "error": r.error, "created_at": r.created_at.isoformat() + "Z"}
            for r in rows]


@router.get("/jobs")
def list_jobs(limit: int = 50, p: Principal = Depends(require("viewer")), db: Session = Depends(get_db)):
    rows = db.scalars(select(Job).order_by(Job.created_at.desc()).limit(max(1, min(limit, 200))))
    return [job_out(j) for j in rows]


@router.get("/jobs/{job_id}")
def get_job(job_id: str, p: Principal = Depends(require("viewer")), db: Session = Depends(get_db)):
    j = db.get(Job, job_id)
    if not j:
        raise HTTPException(404, "No such job.")
    return job_out(j)


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str, request: Request, p: Principal = Depends(require("operator")), db: Session = Depends(get_db)):
    if not request.app.state.jobs.cancel(job_id):
        raise HTTPException(409, "That job is not running or does not exist.")
    audit(db, p.username, "job.cancel", job_id)
    return {"ok": True}


class SelfTest(BaseModel):
    steps: int = 5
    delay: float = 0.2


@router.post("/jobs/selftest")
def run_selftest(body: SelfTest, request: Request, p: Principal = Depends(require("operator")), db: Session = Depends(get_db)):
    job_id = request.app.state.jobs.submit("system.selftest", body.model_dump(), p.username)
    audit(db, p.username, "job.submit", job_id, {"type": "system.selftest"})
    return {"id": job_id}
