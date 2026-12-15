"""Encrypted-at-rest secret storage (Fernet). Secrets are never returned by any API."""
import base64
import hashlib
import os
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken
from sqlalchemy.orm import Session

from ..config import Settings
from ..models import SecretRecord

SEGMENTS_KEY = "segments_api_key"


def _load_fernet(settings: Settings) -> Fernet:
    if settings.secret_key:
        key = base64.urlsafe_b64encode(hashlib.sha256(settings.secret_key.encode()).digest())
        return Fernet(key)
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    key_path: Path = settings.data_dir / "secret.key"
    if not key_path.exists():
        fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(Fernet.generate_key())
    return Fernet(key_path.read_bytes().strip())


class SecretStore:
    def __init__(self, settings: Settings):
        self._fernet = _load_fernet(settings)

    def set(self, db: Session, name: str, value: str) -> None:
        token = self._fernet.encrypt(value.encode())
        rec = db.get(SecretRecord, name)
        if rec:
            rec.ciphertext = token
        else:
            db.add(SecretRecord(name=name, ciphertext=token))
        db.commit()

    def get(self, db: Session, name: str) -> str | None:
        rec = db.get(SecretRecord, name)
        if not rec:
            return None
        try:
            return self._fernet.decrypt(rec.ciphertext).decode()
        except InvalidToken:
            return None  # key changed; treat as not configured

    def has(self, db: Session, name: str) -> bool:
        return db.get(SecretRecord, name) is not None

    def delete(self, db: Session, name: str) -> bool:
        rec = db.get(SecretRecord, name)
        if rec:
            db.delete(rec)
            db.commit()
        return rec is not None
