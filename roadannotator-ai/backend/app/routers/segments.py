from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import CategoryMapping
from ..security import Principal, get_db, require
from ..services import compat, segments_service as seg, spec_service
from ..services.audit import audit
from ..services.secrets_store import SEGMENTS_KEY
from .system import get_setting, put_setting

router = APIRouter(prefix="/api/segments", tags=["segments"])


def _spec_for(db: Session):
    row = spec_service.latest_spec(db)
    if not row:
        raise HTTPException(409, "No annotation specification exists yet.")
    return row


def _mappings(db: Session, identifier: str) -> dict:
    rows = db.scalars(select(CategoryMapping).where(CategoryMapping.dataset == identifier))
    return {r.spec_class_id: {"id": r.category_id, "name": r.category_name} for r in rows}


@router.get("/status")
def status(p: Principal = Depends(require("viewer")), db: Session = Depends(get_db), request: Request = None):
    return {"api_key_configured": request.app.state.secrets.has(db, SEGMENTS_KEY),
            "selected_dataset": get_setting(db, "selected_dataset")}


class KeyBody(BaseModel):
    api_key: str = Field(min_length=10, max_length=512)


@router.put("/key")
def set_key(body: KeyBody, request: Request, p: Principal = Depends(require("admin")), db: Session = Depends(get_db)):
    request.app.state.secrets.set(db, SEGMENTS_KEY, body.api_key.strip())
    audit(db, p.username, "segments.key_set")
    return {"api_key_configured": True}


@router.delete("/key")
def delete_key(request: Request, p: Principal = Depends(require("admin")), db: Session = Depends(get_db)):
    request.app.state.secrets.delete(db, SEGMENTS_KEY)
    audit(db, p.username, "segments.key_delete")
    return {"api_key_configured": False}


@router.post("/test")
def test_connection(request: Request, p: Principal = Depends(require("operator")), db: Session = Depends(get_db)):
    try:
        info = seg.test_connection(seg.connect(request.app.state, db))
    except seg.GatewayError as exc:
        audit(db, p.username, "segments.test", ok=False, detail={"code": exc.code})
        raise
    audit(db, p.username, "segments.test", detail={"user": info["username"]})
    return {"ok": True, **info}


@router.get("/datasets")
def datasets(request: Request, p: Principal = Depends(require("operator")), db: Session = Depends(get_db)):
    return seg.list_datasets(seg.connect(request.app.state, db))


@router.get("/dataset")
def dataset(identifier: str, request: Request, p: Principal = Depends(require("operator")), db: Session = Depends(get_db)):
    details = seg.dataset_details(seg.connect(request.app.state, db), identifier)
    row = _spec_for(db)
    report = compat.build_compat_report(row.content, details, row.status == "approved", _mappings(db, identifier))
    report["spec_status"] = row.status
    return {"dataset": details, "compatibility": report}


class SelectBody(BaseModel):
    identifier: str = Field(min_length=3, max_length=160)


@router.put("/selected-dataset")
def select_dataset(body: SelectBody, request: Request, p: Principal = Depends(require("operator")),
                   db: Session = Depends(get_db)):
    seg.dataset_details(seg.connect(request.app.state, db), body.identifier)  # must exist and be accessible
    put_setting(db, "selected_dataset", body.identifier)
    audit(db, p.username, "segments.select_dataset", body.identifier)
    return {"selected_dataset": body.identifier}


class MappingBody(BaseModel):
    identifier: str
    spec_class_id: str
    category_id: int | None = None  # null removes the mapping


@router.get("/mappings")
def get_mappings(identifier: str, p: Principal = Depends(require("viewer")), db: Session = Depends(get_db)):
    return _mappings(db, identifier)


@router.put("/mappings")
def put_mapping(body: MappingBody, request: Request, p: Principal = Depends(require("operator")),
                db: Session = Depends(get_db)):
    existing = db.scalar(select(CategoryMapping).where(CategoryMapping.dataset == body.identifier,
                                                       CategoryMapping.spec_class_id == body.spec_class_id))
    if body.category_id is None:
        if existing:
            db.delete(existing)
            db.commit()
        audit(db, p.username, "segments.mapping_remove", body.identifier, {"class": body.spec_class_id})
        return _mappings(db, body.identifier)
    details = seg.dataset_details(seg.connect(request.app.state, db), body.identifier)
    row = _spec_for(db)
    report = compat.build_compat_report(row.content, details, row.status == "approved")
    entry = next((c for c in report["classes"] if c["id"] == body.spec_class_id), None)
    cat = next((c for c in details["categories"] if c["id"] == body.category_id), None)
    if not entry:
        raise HTTPException(422, f"'{body.spec_class_id}' is not a class in specification {row.version}.")
    if not cat:
        raise HTTPException(422, "That category does not exist in this dataset.")
    if entry["support"] != "supported":
        raise HTTPException(422, f"This class cannot be mapped: {entry['reason'] or entry['support']}")
    if existing:
        existing.category_id, existing.category_name, existing.updated_by = cat["id"], cat["name"], p.username
    else:
        db.add(CategoryMapping(dataset=body.identifier, spec_class_id=body.spec_class_id, category_id=cat["id"],
                               category_name=cat["name"], updated_by=p.username))
    db.commit()
    audit(db, p.username, "segments.mapping_set", body.identifier, {"class": body.spec_class_id, "category": cat["name"]})
    return _mappings(db, body.identifier)


class ScanBody(BaseModel):
    identifier: str = Field(min_length=3, max_length=160)
    labelset: str = Field(default="ground-truth", min_length=1, max_length=64)


@router.post("/scan")
def scan(body: ScanBody, request: Request, p: Principal = Depends(require("operator")), db: Session = Depends(get_db)):
    job_id = request.app.state.jobs.submit("segments.scan_dataset", body.model_dump(), p.username)
    audit(db, p.username, "job.submit", job_id, {"type": "segments.scan_dataset", "dataset": body.identifier})
    return {"id": job_id}
