"""Audit trail with secret redaction."""
import re

from sqlalchemy.orm import Session

from ..models import AuditEvent

_SENSITIVE = re.compile(r"key|secret|password|token|authorization|cookie", re.I)


def redact(value):
    if isinstance(value, dict):
        return {k: ("[redacted]" if _SENSITIVE.search(str(k)) else redact(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v) for v in value]
    return value


def audit(db: Session, actor: str | None, action: str, target: str | None = None,
          detail: dict | None = None, ok: bool = True) -> None:
    db.add(AuditEvent(actor=actor, action=action, target=target, detail=redact(detail or {}), ok=ok))
    db.commit()
