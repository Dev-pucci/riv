import json
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import SensorManifest
from ..security import Principal, get_db, require
from ..sensors import service as sensor_service
from ..sensors.adapters import segments_pointcloud as adapter
from ..services.audit import audit

router = APIRouter(prefix="/api/sensors", tags=["sensors"])


def _summary(m: SensorManifest) -> dict:
    r = m.report
    sev = {}
    for f in r.get("findings", []):
        sev[f["severity"]] = sev.get(f["severity"], 0) + 1
    return {"id": m.id, "name": m.name, "sample_uuid": m.sample_uuid, "adapter": m.adapter, "size_bytes": m.size_bytes,
            "frames": m.frame_count, "cameras": m.camera_count, "ortho_images": r.get("counts", {}).get("ortho_images", 0),
            "findings": sev, "scene": r.get("scene", {}), "created_by": m.created_by, "created_at": m.created_at.isoformat() + "Z"}


def _get(db: Session, mid: int) -> SensorManifest:
    m = db.get(SensorManifest, mid)
    if not m:
        raise HTTPException(404, "No such manifest.")
    return m


def load_sanitized(m: SensorManifest) -> dict:
    return json.loads(Path(m.stored_path).read_text(encoding="utf-8"))


@router.post("/manifests")
async def upload_manifest(request: Request, file: UploadFile = File(...), p: Principal = Depends(require("operator")),
                          db: Session = Depends(get_db)):
    settings = request.app.state.settings
    limit = settings.max_manifest_mb * 1024 * 1024
    raw = await file.read(limit + 1)
    if len(raw) > limit:
        raise HTTPException(413, f"The manifest is larger than {settings.max_manifest_mb} MB.")
    try:
        result = sensor_service.ingest(raw)
    except adapter.UnsupportedFormat as exc:
        raise HTTPException(415, {"message": exc.problems[0], "problems": exc.problems})
    except adapter.ManifestError as exc:
        raise HTTPException(422, {"message": "The manifest is not valid.", "problems": exc.problems[:50]})
    existing = db.scalar(select(SensorManifest).where(SensorManifest.source_sha256 == result.source_sha256))
    if existing:
        return {**_summary(existing), "duplicate": True}
    folder = settings.data_dir / "manifests" / uuid.uuid4().hex
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "sanitized.json"
    path.write_text(json.dumps(result.sanitized), encoding="utf-8")
    sample = result.sequence.sample
    m = SensorManifest(source_sha256=result.source_sha256, sample_uuid=sample.get("uuid"), name=sample.get("name"),
                       adapter=result.sequence.source_format, size_bytes=result.size_bytes,
                       frame_count=len(result.sequence.frames), camera_count=result.report["counts"]["cameras"],
                       stored_path=str(path), report=result.report, created_by=p.username)
    db.add(m)
    db.commit()
    audit(db, p.username, "sensors.manifest_upload", m.name, {"frames": m.frame_count, "sha256": m.source_sha256,
                                                              "credentials_removed": result.report["credentials"]["signed_url_fields_removed"]})
    return {**_summary(m), "duplicate": False}


@router.get("/manifests")
def list_manifests(p: Principal = Depends(require("viewer")), db: Session = Depends(get_db)):
    return [_summary(m) for m in db.scalars(select(SensorManifest).order_by(SensorManifest.id.desc()))]


@router.get("/manifests/{mid}")
def manifest_report(mid: int, p: Principal = Depends(require("viewer")), db: Session = Depends(get_db)):
    m = _get(db, mid)
    return {**_summary(m), "report": m.report}


@router.get("/manifests/{mid}/frames")
def frames(mid: int, offset: int = 0, limit: int = 50, p: Principal = Depends(require("viewer")), db: Session = Depends(get_db)):
    m = _get(db, mid)
    seq, _ = adapter.parse(load_sanitized(m))
    limit = max(1, min(limit, 200))
    rows, prev = [], None
    ts_unit = m.report.get("timing", {}).get("unit", {}).get("unit")
    scale = {"s": 1e-3, "ms": 1.0, "us": 1e3, "ns": 1e6}.get(ts_unit)
    for f in seq.frames[:offset + limit]:
        delta = None
        if prev is not None and scale and isinstance(f.timestamp, (int, float)) and isinstance(prev, (int, float)):
            delta = round((f.timestamp - prev) / scale, 1)
        prev = f.timestamp
        if f.index >= offset:
            rows.append({"index": f.index, "name": f.name, "timestamp": f.timestamp, "delta_ms": delta,
                         "ego": {"position": [round(v, 3) for v in f.ego.position]} if f.ego else None,
                         "pcd": f.pcd.public(), "cameras": [{"name": c.cal.name, "asset": c.asset.public()} for c in f.cameras]})
    return {"total": len(seq.frames), "offset": offset, "frames": rows}


class InspectBody(BaseModel):
    frame_indices: list[int] = Field(default_factory=lambda: [0], max_length=3)
    include_ortho: bool = True


@router.post("/manifests/{mid}/inspect-assets")
def inspect_assets(mid: int, body: InspectBody, request: Request, p: Principal = Depends(require("operator")),
                   db: Session = Depends(get_db)):
    m = _get(db, mid)
    if not m.sample_uuid:
        raise HTTPException(409, "This manifest has no sample uuid, so fresh asset links cannot be requested from Segments.ai.")
    bad = [i for i in body.frame_indices if not 0 <= i < m.frame_count]
    if bad:
        raise HTTPException(422, f"Frame indices out of range: {bad}.")
    job_id = request.app.state.jobs.submit("sensors.inspect_assets", {"manifest_id": mid, **body.model_dump()}, p.username)
    audit(db, p.username, "job.submit", job_id, {"type": "sensors.inspect_assets", "manifest": mid})
    return {"id": job_id}
