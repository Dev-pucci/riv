from .conftest import add_user, login_as, make_admin


def test_setup_flow_and_state(env):
    c = env.client
    assert c.get("/api/auth/state").json() == {"setup_required": True, "authenticated": False}
    assert c.get("/api/system/status").status_code == 401
    assert c.post("/api/auth/setup", json={"username": "admin", "password": "short"}).status_code == 422
    h = make_admin(env)
    s = c.get("/api/auth/state").json()
    assert s["authenticated"] and not s["setup_required"] and s["user"]["role"] == "admin" and s["csrf_token"] == h["X-CSRF-Token"]
    assert c.post("/api/auth/setup", json={"username": "other", "password": "long-enough-password"}).status_code == 409


def test_wrong_password_and_lockout(env):
    make_admin(env)
    from fastapi.testclient import TestClient
    c = TestClient(env.app)
    for _ in range(3):
        assert c.post("/api/auth/login", json={"username": "admin", "password": "wrong-password"}).status_code == 401
    assert c.post("/api/auth/login", json={"username": "admin", "password": "correct-horse-battery"}).status_code == 429


def test_unknown_user_gets_same_error(env):
    make_admin(env)
    from fastapi.testclient import TestClient
    r = TestClient(env.app).post("/api/auth/login", json={"username": "ghost", "password": "whatever-password"})
    assert r.status_code == 401 and r.json()["detail"] == "Invalid username or password."


def test_csrf_required_on_unsafe_methods(env):
    h = make_admin(env)
    body = {"values": {"default_labelset": "x"}}
    assert env.client.put("/api/settings", json=body).status_code == 403
    assert env.client.put("/api/settings", json=body, headers={"X-CSRF-Token": "wrong"}).status_code == 403
    assert env.client.put("/api/settings", json=body, headers=h).status_code == 200


def test_cookie_flags(env):
    r = env.client.post("/api/auth/setup", json={"username": "admin", "password": "correct-horse-battery"})
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie


def test_roles(env):
    h = make_admin(env)
    viewer, vh = add_user(env, h, "viewer1", "viewer")
    operator, oh = add_user(env, h, "operator1", "operator")
    assert viewer.get("/api/system/status").status_code == 200
    assert viewer.put("/api/segments/key", json={"api_key": "x" * 12}, headers=vh).status_code == 403
    assert viewer.post("/api/segments/test", headers=vh).status_code == 403
    assert operator.put("/api/segments/key", json={"api_key": "x" * 12}, headers=oh).status_code == 403
    assert operator.get("/api/auth/users").status_code == 403
    assert env.client.get("/api/auth/users").status_code == 200


def test_logout_invalidates_session(env):
    h = make_admin(env)
    assert env.client.post("/api/auth/logout", headers=h).status_code == 200
    assert env.client.get("/api/system/status").status_code == 401


def test_deactivated_user_cannot_login(env):
    h = make_admin(env)
    c, _ = add_user(env, h, "temp", "viewer")
    uid = next(u["id"] for u in env.client.get("/api/auth/users").json() if u["username"] == "temp")
    assert env.client.post(f"/api/auth/users/{uid}/deactivate", headers=h).status_code == 200
    assert c.get("/api/system/status").status_code == 401
    from fastapi.testclient import TestClient
    r = TestClient(env.app).post("/api/auth/login", json={"username": "temp", "password": "another-long-password"})
    assert r.status_code == 401


def test_cannot_deactivate_self(env):
    h = make_admin(env)
    me = env.client.get("/api/auth/state").json()["user"]["id"]
    assert env.client.post(f"/api/auth/users/{me}/deactivate", headers=h).status_code == 409
