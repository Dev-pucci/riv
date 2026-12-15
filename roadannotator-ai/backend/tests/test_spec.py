import copy

from app.services.spec_service import canonical_sha

from .conftest import add_user, make_admin


def seed(env):
    return env.client.get("/api/spec/versions").json()[0]


def resolutions(spec_json, status="accepted_open"):
    return {a["id"]: {"status": status, "note": "decided in test"} for a in spec_json["content"]["ambiguities"]}


def test_seeded_draft_is_valid(env):
    make_admin(env)
    v = seed(env)
    assert v["status"] == "draft" and v["version"] == "0.1.0-draft" and v["class_count"] == 26 and v["ambiguity_count"] == 20
    full = env.client.get(f"/api/spec/versions/{v['id']}").json()
    assert full["validation_problems"] == [] and full["content"]["approval"]["approved"] is False
    assert full["sha256"] == canonical_sha(full["content"])


def test_approval_needs_every_ambiguity_decided(env):
    h = make_admin(env)
    v = seed(env)
    full = env.client.get(f"/api/spec/versions/{v['id']}").json()
    r = env.client.post(f"/api/spec/versions/{v['id']}/approve", json={"resolutions": {}}, headers=h)
    assert r.status_code == 422 and len(r.json()["detail"]["problems"]) == 20
    bad = resolutions(full, "resolved")
    bad["A-01"]["note"] = ""
    r = env.client.post(f"/api/spec/versions/{v['id']}/approve", json={"resolutions": bad}, headers=h)
    assert r.status_code == 422 and r.json()["detail"]["problems"] == ["A-01: a resolution needs a note."]
    assert seed(env)["status"] == "draft"


def test_approve_then_immutable_and_active(env):
    h = make_admin(env)
    v = seed(env)
    full = env.client.get(f"/api/spec/versions/{v['id']}").json()
    r = env.client.post(f"/api/spec/versions/{v['id']}/approve", json={"resolutions": resolutions(full)}, headers=h)
    assert r.status_code == 200 and r.json()["status"] == "approved" and r.json()["approved_by"] == "admin"
    assert env.client.post(f"/api/spec/versions/{v['id']}/approve", json={"resolutions": resolutions(full)}, headers=h).status_code == 409
    assert env.client.get("/api/system/status").json()["spec"]["active_version"] == "0.1.0-draft"
    assert env.client.get(f"/api/spec/versions/{v['id']}").json()["sha256"] == v["sha256"]


def test_new_version_validation_and_supersede(env):
    h = make_admin(env)
    v = seed(env)
    full = env.client.get(f"/api/spec/versions/{v['id']}").json()
    env.client.post(f"/api/spec/versions/{v['id']}/approve", json={"resolutions": resolutions(full)}, headers=h)
    new = copy.deepcopy(full["content"])
    new["spec_version"] = "0.2.0-draft"
    created = env.client.post("/api/spec/versions", json={"content": new, "note": "test"}, headers=h)
    assert created.status_code == 200 and created.json()["status"] == "draft"
    assert env.client.post("/api/spec/versions", json={"content": new}, headers=h).status_code == 409   # same version
    n = created.json()
    env.client.post(f"/api/spec/versions/{n['id']}/approve", json={"resolutions": resolutions(full)}, headers=h)
    statuses = {x["version"]: x["status"] for x in env.client.get("/api/spec/versions").json()}
    assert statuses == {"0.1.0-draft": "superseded", "0.2.0-draft": "approved"}


def test_invalid_specs_are_rejected_with_reasons(env):
    h = make_admin(env)
    full = env.client.get(f"/api/spec/versions/{seed(env)['id']}").json()["content"]
    bad = copy.deepcopy(full)
    bad["spec_version"] = "bad"
    bad["classes"].append(copy.deepcopy(bad["classes"][0]))                    # duplicate id
    bad["classes"][1]["geometry"] = "blob"                                       # bad geometry
    bad["classes"][2]["attributes"] = [{"name": "x", "type": "enum", "values": []}]  # empty enum
    bad["link_types"].append({"id": "x", "from": "ghost", "to": "lane_line"})   # unknown class
    r = env.client.post("/api/spec/versions", json={"content": bad}, headers=h)
    assert r.status_code == 422
    text = " ".join(r.json()["detail"]["problems"])
    for needle in ("Duplicate class id", "geometry must be", "non-empty list", "unknown class 'ghost'"):
        assert needle in text
    assert env.client.post("/api/spec/versions", json={"content": {"classes": []}}, headers=h).status_code == 422


def test_only_admin_can_change_spec(env):
    h = make_admin(env)
    op, oh = add_user(env, h, "oper1", "operator")
    v = seed(env)
    assert op.post(f"/api/spec/versions/{v['id']}/approve", json={"resolutions": {}}, headers=oh).status_code == 403
    assert op.post("/api/spec/versions", json={"content": {}}, headers=oh).status_code == 403
    assert op.get("/api/spec/versions").status_code == 200
