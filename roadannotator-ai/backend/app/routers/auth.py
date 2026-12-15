from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..models import User
from ..security import (COOKIE_NAME, ROLE_RANK, Principal, check_password_policy, create_session, delete_session,
                        get_db, hash_password, lookup_session, require, verify_password, _DUMMY_HASH)
from ..services.audit import audit

router = APIRouter(prefix="/api/auth", tags=["auth"])


class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(min_length=1, max_length=256)


class NewUser(Credentials):
    role: str = "operator"


def user_out(u: User) -> dict:
    return {"id": u.id, "username": u.username, "role": u.role, "is_active": u.is_active}


def _client(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _start(request: Request, response: Response, db: Session, user: User) -> dict:
    settings = request.app.state.settings
    token, sess = create_session(db, user, settings.session_ttl_hours)
    response.set_cookie(COOKIE_NAME, token, httponly=True, samesite="lax", secure=settings.cookie_secure,
                        max_age=settings.session_ttl_hours * 3600, path="/")
    return {"user": user_out(user), "csrf_token": sess.csrf_token}


@router.get("/state")
def state(request: Request, db: Session = Depends(get_db)):
    users = db.scalar(select(func.count()).select_from(User))
    found = lookup_session(db, request.cookies.get(COOKIE_NAME))
    out = {"setup_required": users == 0, "authenticated": bool(found)}
    if found:
        out.update(user=user_out(found[0]), csrf_token=found[1].csrf_token)
    return out


@router.post("/setup")
def setup(body: Credentials, request: Request, response: Response, db: Session = Depends(get_db)):
    if db.scalar(select(func.count()).select_from(User)):
        raise HTTPException(409, "Setup is already complete.")
    check_password_policy(body.password)
    user = User(username=body.username, password_hash=hash_password(body.password), role="admin")
    db.add(user)
    db.commit()
    audit(db, user.username, "auth.setup", user.username)
    return _start(request, response, db, user)


@router.post("/login")
def login(body: Credentials, request: Request, response: Response, db: Session = Depends(get_db)):
    throttle, client = request.app.state.throttle, _client(request)
    if throttle.locked(body.username, client):
        raise HTTPException(429, "Too many failed attempts. Try again later.")
    user = db.scalar(select(User).where(User.username == body.username))
    ok = verify_password(body.password, user.password_hash if user else _DUMMY_HASH)
    if not (user and user.is_active and ok):
        throttle.fail(body.username, client)
        audit(db, body.username, "auth.login", ok=False)
        raise HTTPException(401, "Invalid username or password.")
    throttle.clear(body.username, client)
    audit(db, user.username, "auth.login")
    return _start(request, response, db, user)


@router.post("/logout")
def logout(request: Request, response: Response, p: Principal = Depends(require("viewer")), db: Session = Depends(get_db)):
    delete_session(db, request.cookies.get(COOKIE_NAME))
    response.delete_cookie(COOKIE_NAME, path="/")
    audit(db, p.username, "auth.logout")
    return {"ok": True}


@router.get("/users")
def list_users(p: Principal = Depends(require("admin")), db: Session = Depends(get_db)):
    return [user_out(u) for u in db.scalars(select(User).order_by(User.id))]


@router.post("/users")
def create_user(body: NewUser, p: Principal = Depends(require("admin")), db: Session = Depends(get_db)):
    if body.role not in ROLE_RANK:
        raise HTTPException(422, f"Role must be one of {sorted(ROLE_RANK)}.")
    check_password_policy(body.password)
    if db.scalar(select(User).where(User.username == body.username)):
        raise HTTPException(409, "That username is taken.")
    u = User(username=body.username, password_hash=hash_password(body.password), role=body.role)
    db.add(u)
    db.commit()
    audit(db, p.username, "user.create", u.username, {"role": u.role})
    return user_out(u)


@router.post("/users/{user_id}/deactivate")
def deactivate_user(user_id: int, p: Principal = Depends(require("admin")), db: Session = Depends(get_db)):
    u = db.get(User, user_id)
    if not u:
        raise HTTPException(404, "No such user.")
    if u.id == p.user.id:
        raise HTTPException(409, "You cannot deactivate your own account.")
    u.is_active = False
    db.commit()
    audit(db, p.username, "user.deactivate", u.username)
    return user_out(u)
