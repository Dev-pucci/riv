"""Password hashing, server-side sessions, CSRF, roles and login throttling."""
import base64
import hashlib
import hmac
import os
import secrets
import time
from datetime import timedelta
from typing import Callable

from fastapi import Depends, HTTPException, Request
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from .models import User, UserSession, utcnow

COOKIE_NAME = "ra_session"
ROLE_RANK = {"viewer": 1, "operator": 2, "admin": 3}
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
MIN_PASSWORD_LENGTH = 10


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    dk = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return "scrypt$" + base64.b64encode(salt).decode() + "$" + base64.b64encode(dk).decode()


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, salt_b64, dk_b64 = stored.split("$")
        if scheme != "scrypt":
            return False
        salt, expected = base64.b64decode(salt_b64), base64.b64decode(dk_b64)
        dk = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)
        return hmac.compare_digest(dk, expected)
    except Exception:
        return False


_DUMMY_HASH = hash_password("not-a-real-password")


def check_password_policy(password: str) -> None:
    if len(password) < MIN_PASSWORD_LENGTH:
        raise HTTPException(422, f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_session(db: Session, user: User, ttl_hours: int) -> tuple[str, UserSession]:
    db.execute(delete(UserSession).where(UserSession.expires_at < utcnow()))  # purge expired sessions
    token = secrets.token_urlsafe(32)
    sess = UserSession(
        user_id=user.id,
        token_hash=_hash_token(token),
        csrf_token=secrets.token_urlsafe(24),
        expires_at=utcnow() + timedelta(hours=ttl_hours),
    )
    db.add(sess)
    db.commit()
    return token, sess


def lookup_session(db: Session, token: str | None) -> tuple[User, UserSession] | None:
    if not token:
        return None
    sess = db.scalar(select(UserSession).where(UserSession.token_hash == _hash_token(token)))
    if not sess or sess.expires_at < utcnow():
        return None
    user = db.get(User, sess.user_id)
    if not user or not user.is_active:
        return None
    return user, sess


def delete_session(db: Session, token: str | None) -> None:
    if token:
        sess = db.scalar(select(UserSession).where(UserSession.token_hash == _hash_token(token)))
        if sess:
            db.delete(sess)
            db.commit()


class LoginThrottle:
    """In-memory limiter: too many failures per (username, client) locks that pair for a while."""

    def __init__(self, max_failures: int, lock_minutes: int):
        self.max_failures = max_failures
        self.window = lock_minutes * 60
        self._fails: dict[tuple[str, str], list[float]] = {}

    def _recent(self, key):
        now = time.monotonic()
        recent = [t for t in self._fails.get(key, []) if now - t < self.window]
        self._fails[key] = recent
        return recent

    def locked(self, username: str, client: str) -> bool:
        return len(self._recent((username.lower(), client))) >= self.max_failures

    def fail(self, username: str, client: str) -> None:
        self._recent((username.lower(), client)).append(time.monotonic())

    def clear(self, username: str, client: str) -> None:
        self._fails.pop((username.lower(), client), None)


def get_db(request: Request):
    db = request.app.state.session_factory()
    try:
        yield db
    finally:
        db.close()


class Principal:
    def __init__(self, user: User, session: UserSession):
        self.user = user
        self.session = session

    @property
    def username(self) -> str:
        return self.user.username


def require(min_role: str = "viewer") -> Callable:
    """Dependency: authenticated, role at least min_role, and CSRF-checked for unsafe methods."""

    def dep(request: Request, db: Session = Depends(get_db)) -> Principal:
        found = lookup_session(db, request.cookies.get(COOKIE_NAME))
        if not found:
            raise HTTPException(401, "Not authenticated.")
        user, sess = found
        if request.method not in SAFE_METHODS:
            sent = request.headers.get("x-csrf-token", "")
            if not hmac.compare_digest(sent, sess.csrf_token):
                raise HTTPException(403, "Missing or invalid CSRF token.")
        if ROLE_RANK[user.role] < ROLE_RANK[min_role]:
            raise HTTPException(403, "Your role does not allow this action.")
        return Principal(user, sess)

    return dep
