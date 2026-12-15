import uuid

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import DocumentUpload, SpecVersion
from ..security import Principal, get_db, require
from ..services import documents, spec_service
from ..services.audit import audit

router = APIRouter(prefix="/api/spec", tags=["specification"])


def _summary(v: SpecVersion) -> dict:
    return {"id": v.id, "version": v.version, "status": v.status, "sha256": v.sha256, "source_note": v.source_note,
            "created_by": v.created_by, "created_at": v.created_at.isoformat() + "Z", "approved_by": v.approved_by,
            "approved_at": v.approved_at and v.approved_at.isoformat() + "Z",
            "class_count": len(v.content.get("classes", [])),
            "ambiguity_count": len(v.content.get("ambiguities", []))}


def _get(db: Session, version_id: int) -> SpecVersion:
    v = db.get(SpecVersion, version_id)
    if not v:
        raise HTTPException(404, "No such specification version.")
    return v


@router.get("/versions")
def versions(p: Principal = Depends(require("viewer")), db: Session = Depends(get_db)):
    return [_summary(v) for v in db.scalars(select(SpecVersion).order_by(SpecVersion.id.desc()))]


@router.get("/versions/{version_id}")
def version(version_id: int, p: Principal = Depends(require("viewer")), db: Session = Depends(get_db)):
    v = _get(db, version_id)
    return {**_summary(v), "content": v.content, "resolutions": v.resolutions,
            "validation_problems": spec_service.validate_spec(v.content)}


class NewVersion(BaseModel):
    content: dict
    note: str | None = None


@router.post("/versions")
def create_version(body: NewVersion, p: Principal = Depends(require("admin")), db: Session = Depends(get_db)):
    v = spec_service.create_version(db, body.content, p.user, body.note)
    audit(db, p.username, "spec.create", v.version, {"sha256": v.sha256})
    return _summary(v)


class Approval(BaseModel):
    resolutions: dict


@router.post("/versions/{version_id}/approve")
def approve(version_id: int, body: Approval, p: Principal = Depends(require("admin")), db: Session = Depends(get_db)):
    v = spec_service.approve(db, _get(db, version_id), body.resolutions, p.user)
    audit(db, p.username, "spec.approve", v.version, {"sha256": v.sha256})
    return _summary(v)


def _doc_summary(d: DocumentUpload) -> dict:
    return {"id": d.id, "original_name": d.original_name, "ext": d.ext, "size_bytes": d.size_bytes, "sha256": d.sha256,
            "uploaded_by": d.uploaded_by, "created_at": d.created_at.isoformat() + "Z", "extraction": d.extraction}


@router.post("/documents")
async def upload_document(request: Request, file: UploadFile = File(...), p: Principal = Depends(require("operator")),
                          db: Session = Depends(get_db)):
    settings = request.app.state.settings
    max_bytes = settings.max_upload_mb * 1024 * 1024
    data = await file.read(max_bytes + 1)
    ext = documents.validate_upload(file.filename or "", data, max_bytes)
    text, info = documents.extract(ext, data)
    import hashlib
    folder = settings.data_dir / "documents" / uuid.uuid4().hex
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"original{ext}").write_bytes(data)
    (folder / "extracted.txt").write_text(text, encoding="utf-8")
    name = (file.filename or "document").replace("\\", "/").split("/")[-1][:255]
    d = DocumentUpload(original_name=name, stored_path=str(folder / f"original{ext}"), ext=ext, size_bytes=len(data),
                       sha256=hashlib.sha256(data).hexdigest(), extraction=info, uploaded_by=p.username)
    db.add(d)
    db.commit()
    audit(db, p.username, "document.upload", name, {"ext": ext, "size": len(data), "sha256": d.sha256})
    return _doc_summary(d)


@router.get("/documents")
def list_documents(p: Principal = Depends(require("viewer")), db: Session = Depends(get_db)):
    return [_doc_summary(d) for d in db.scalars(select(DocumentUpload).order_by(DocumentUpload.id.desc()))]


@router.get("/documents/{doc_id}")
def get_document(doc_id: int, p: Principal = Depends(require("viewer")), db: Session = Depends(get_db)):
    d = db.get(DocumentUpload, doc_id)
    if not d:
        raise HTTPException(404, "No such document.")
    return _doc_summary(d)


@router.get("/documents/{doc_id}/compare")
def compare_document(doc_id: int, spec_version_id: int | None = None, p: Principal = Depends(require("viewer")),
                     db: Session = Depends(get_db)):
    from pathlib import Path
    d = db.get(DocumentUpload, doc_id)
    if not d:
        raise HTTPException(404, "No such document.")
    spec = _get(db, spec_version_id) if spec_version_id else spec_service.latest_spec(db)
    if not spec:
        raise HTTPException(409, "No annotation specification exists yet.")
    text = (Path(d.stored_path).parent / "extracted.txt").read_text(encoding="utf-8")
    return documents.compare_with_spec(text, spec.content)
