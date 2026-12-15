from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

from .conftest import make_admin


def test_security_headers_and_no_store(env):
    r = env.client.get("/api/auth/state")
    assert r.headers["x-content-type-options"] == "nosniff" and r.headers["x-frame-options"] == "DENY"
    assert "frame-ancestors 'none'" in r.headers["content-security-policy"] and r.headers["cache-control"] == "no-store"


def test_api_docs_off_by_default_and_unknown_api_is_json_404(env):
    assert env.client.get("/api/docs").status_code == 404
    assert env.client.get("/api/openapi.json").status_code == 404


def test_dashboard_status_and_empty_registries(env):
    make_admin(env)
    s = env.client.get("/api/system/status").json()
    assert s["model"] == {"active": None, "registered_count": 0} and s["segments"]["api_key_configured"] is False
    assert env.client.get("/api/models").json() == [] and env.client.get("/api/sync-history").json() == []


def test_settings_validation_and_audit(env):
    h = make_admin(env)
    put = lambda v: env.client.put("/api/settings", json={"values": v}, headers=h)
    assert put({"processing_frame_interval": 5}).status_code == 200
    assert put({"processing_frame_interval": 0}).status_code == 422
    assert put({"processing_frame_interval": True}).status_code == 422
    assert put({"secret_thing": "x"}).status_code == 422
    assert env.client.get("/api/settings").json()["editable"]["processing_frame_interval"] == 5
    assert any(e["action"] == "settings.update" for e in env.client.get("/api/audit").json())


def test_spa_served_and_traversal_blocked(tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>app</html>")
    (dist / "assets" / "a.js").write_text("console.log(1)")
    (tmp_path / "secret.txt").write_text("top secret")
    s = Settings(data_dir=tmp_path / "data", frontend_dist=dist, secret_key="x")
    with TestClient(create_app(s)) as c:
        assert c.get("/").text == "<html>app</html>" and c.get("/some/route").text == "<html>app</html>"
        assert c.get("/assets/a.js").status_code == 200
        assert c.get("/api/nope").json() == {"detail": "Not found."}
        assert "top secret" not in c.get("/..%2fsecret.txt").text
        assert "top secret" not in c.get("/%2e%2e/secret.txt").text


def test_database_migrates_from_empty(tmp_path):
    s = Settings(data_dir=tmp_path / "fresh", frontend_dist=tmp_path / "x", secret_key="x")
    with TestClient(create_app(s)) as c:
        assert c.get("/api/auth/state").json()["setup_required"] is True
    with TestClient(create_app(s)) as c:   # second start reuses the existing database
        assert c.get("/api/auth/state").json()["setup_required"] is True
