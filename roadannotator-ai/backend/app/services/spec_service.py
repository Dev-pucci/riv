"""Versioned annotation specification: seeding, validation, creation and the approval gate."""
import hashlib
import json
from pathlib import Path

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import SpecVersion, User, utcnow

GEOMETRIES = {"polygon", "polyline", "cuboid", "unspecified"}
ATTR_TYPES = {"enum", "enum_multi", "unspecified"}
RESOLUTION_STATUSES = {"resolved", "accepted_open"}


def canonical_sha(content: dict) -> str:
    return hashlib.sha256(json.dumps(content, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def known_class_names(spec: dict) -> set[str]:
    names = set()
    for c in spec.get("classes", []):
        names.add(c.get("id"))
        if c.get("parent_class"):
            names.add(c["parent_class"])
    return names


def validate_spec(spec) -> list[str]:
    if not isinstance(spec, dict):
        return ["The specification must be a JSON object."]
    problems: list[str] = []
    if not isinstance(spec.get("spec_version"), str) or not spec["spec_version"].strip():
        problems.append("spec_version is required.")
    classes = spec.get("classes")
    if not isinstance(classes, list) or not classes:
        return problems + ["classes must be a non-empty list."]
    seen: set[str] = set()
    for i, c in enumerate(classes):
        if not isinstance(c, dict) or not isinstance(c.get("id"), str):
            problems.append(f"classes[{i}] needs a string id.")
            continue
        cid = c["id"]
        if cid in seen:
            problems.append(f"Duplicate class id '{cid}'.")
        seen.add(cid)
        if c.get("geometry") not in GEOMETRIES:
            problems.append(f"{cid}: geometry must be one of {sorted(GEOMETRIES)}.")
        names: set[str] = set()
        for a in c.get("attributes", []):
            if not isinstance(a, dict) or not isinstance(a.get("name"), str):
                problems.append(f"{cid}: every attribute needs a name.")
                continue
            if a["name"] in names:
                problems.append(f"{cid}: duplicate attribute '{a['name']}'.")
            names.add(a["name"])
            if a.get("type") not in ATTR_TYPES:
                problems.append(f"{cid}.{a['name']}: type must be one of {sorted(ATTR_TYPES)}.")
            elif a["type"] in ("enum", "enum_multi") and not (
                    isinstance(a.get("values"), list) and a["values"] and all(isinstance(v, str) for v in a["values"])):
                problems.append(f"{cid}.{a['name']}: enum attributes need a non-empty list of string values.")
    known = known_class_names(spec)
    link_ids: set[str] = set()
    for l in spec.get("link_types", []):
        lid = l.get("id")
        if lid in link_ids:
            problems.append(f"Duplicate link id '{lid}'.")
        link_ids.add(lid)
        for end in ("from", "to"):
            v = l.get(end)
            if v is None:
                continue
            for name in ([v] if isinstance(v, str) else v):
                if name not in known:
                    problems.append(f"Link '{lid}' {end} refers to unknown class '{name}'.")
    for a in spec.get("ambiguities", []):
        if not (isinstance(a, dict) and isinstance(a.get("id"), str) and isinstance(a.get("text"), str)):
            problems.append("Each ambiguity needs a string id and text.")
            break
    return problems


def ensure_seed(db: Session, seed_path: Path) -> None:
    if db.scalar(select(SpecVersion.id).limit(1)) is not None or not seed_path.exists():
        return
    content = json.loads(seed_path.read_text(encoding="utf-8"))
    problems = validate_spec(content)
    if problems:
        raise RuntimeError("Seed specification is invalid: " + "; ".join(problems))
    db.add(SpecVersion(version=content["spec_version"], status="draft", content=content,
                       sha256=canonical_sha(content), source_note="Seeded from spec/ANNOTATION_SCHEMA.json",
                       created_by="system"))
    db.commit()


def create_version(db: Session, content: dict, user: User, note: str | None) -> SpecVersion:
    problems = validate_spec(content)
    if problems:
        raise HTTPException(422, {"message": "The specification is invalid.", "problems": problems})
    if db.scalar(select(SpecVersion.id).where(SpecVersion.version == content["spec_version"])):
        raise HTTPException(409, f"Version '{content['spec_version']}' already exists. Change spec_version.")
    row = SpecVersion(version=content["spec_version"], status="draft", content=content,
                      sha256=canonical_sha(content), source_note=note, created_by=user.username)
    db.add(row)
    db.commit()
    return row


def active_spec(db: Session) -> SpecVersion | None:
    return db.scalar(select(SpecVersion).where(SpecVersion.status == "approved")
                     .order_by(SpecVersion.approved_at.desc()).limit(1))


def latest_spec(db: Session) -> SpecVersion | None:
    return active_spec(db) or db.scalar(select(SpecVersion).order_by(SpecVersion.id.desc()).limit(1))


def approve(db: Session, row: SpecVersion, resolutions: dict, user: User) -> SpecVersion:
    if row.status != "draft":
        raise HTTPException(409, f"Only a draft can be approved (this one is {row.status}).")
    problems = validate_spec(row.content)
    if problems:
        raise HTTPException(422, {"message": "The specification is invalid.", "problems": problems})
    needed = [a["id"] for a in row.content.get("ambiguities", [])]
    errors = []
    for aid in needed:
        r = resolutions.get(aid)
        if not isinstance(r, dict) or r.get("status") not in RESOLUTION_STATUSES:
            errors.append(f"{aid}: choose 'resolved' or 'accepted_open'.")
        elif r["status"] == "resolved" and len((r.get("note") or "").strip()) < 3:
            errors.append(f"{aid}: a resolution needs a note.")
    if errors:
        raise HTTPException(422, {"message": "Every ambiguity needs a decision before approval.", "problems": errors})
    for old in db.scalars(select(SpecVersion).where(SpecVersion.status == "approved")):
        old.status = "superseded"
    row.status = "approved"
    row.approved_by = user.username
    row.approved_at = utcnow()
    row.resolutions = {aid: resolutions[aid] for aid in needed}
    db.commit()
    return row
