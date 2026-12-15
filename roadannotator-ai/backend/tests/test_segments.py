from types import SimpleNamespace

from .conftest import GOOD_KEY, add_user, make_admin, wait_job


def _ready(env):
    h = make_admin(env)
    assert env.client.put("/api/segments/key", json={"api_key": GOOD_KEY}, headers=h).status_code == 200
    return h


def test_secret_never_leaks(env):
    h = _ready(env)
    c = env.client
    bodies = [c.get("/api/segments/status").text, c.post("/api/segments/test", headers=h).text,
              c.get("/api/settings").text, c.get("/api/audit").text, c.get("/api/system/status").text]
    assert all(GOOD_KEY not in b for b in bodies)
    for path in env.settings.data_dir.rglob("*"):
        if path.is_file():
            assert GOOD_KEY.encode() not in path.read_bytes(), f"plaintext key found in {path.name}"


def test_connection_ok_bad_key_and_missing_key(env):
    h = make_admin(env)
    c = env.client
    r = c.post("/api/segments/test", headers=h)
    assert r.status_code == 409 and r.json()["detail"]["code"] == "no_api_key"
    c.put("/api/segments/key", json={"api_key": "bad-key-0000000"}, headers=h)
    r = c.post("/api/segments/test", headers=h)
    assert r.status_code == 401 and r.json()["detail"]["code"] == "invalid_api_key"
    assert "bad-key-0000000" not in r.text
    c.put("/api/segments/key", json={"api_key": GOOD_KEY}, headers=h)
    assert c.post("/api/segments/test", headers=h).json() == {"ok": True, "username": "tester"}
    assert c.delete("/api/segments/key", headers=h).json() == {"api_key_configured": False}
    assert c.post("/api/segments/test", headers=h).status_code == 409


def test_failures_are_mapped_not_crashes(env):
    h = _ready(env)
    env.fake.fail_with = type("NetworkError", (Exception,), {})("down")
    r = env.client.get("/api/segments/datasets")
    assert r.status_code == 503 and r.json()["detail"]["code"] == "network"
    env.fake.fail_with = type("APILimitError", (Exception,), {})("slow down")
    assert env.client.get("/api/segments/datasets").status_code == 429
    env.fake.fail_with = None
    env.fake.construct_error = AttributeError("sdk constructor failed offline")
    r = env.client.get("/api/segments/datasets")
    assert r.status_code == 502 and r.json()["detail"]["code"] == "sdk_error"


def test_list_and_details_with_compatibility(env):
    _ready(env)
    c = env.client
    ds = c.get("/api/segments/datasets").json()
    assert {d["identifier"] for d in ds} == {"acme/tiles", "acme/lights"}
    r = c.get("/api/segments/dataset", params={"identifier": "acme/tiles"}).json()
    assert r["dataset"]["task_type"] == "pointcloud-vector" and len(r["dataset"]["categories"]) == 3
    comp = r["compatibility"]
    by = {x["id"]: x for x in comp["classes"]}
    assert by["lane_line"]["support"] == "supported" and by["lane_line"]["suggested_category"]["id"] == 1
    assert by["curb"]["suggested_category"]["name"] == "Curb"
    assert by["traffic_light"]["support"] == "unsupported"
    assert by["arrow"]["support"] == "unknown"
    assert [u["name"] for u in comp["unmapped_categories"]] == ["mystery"]
    assert comp["upload_ready"] is False and any("not approved" in b for b in comp["blockers"])


def test_unknown_dataset_is_404(env):
    h = _ready(env)
    assert env.client.get("/api/segments/dataset", params={"identifier": "no/such"}).status_code == 404
    r = env.client.put("/api/segments/selected-dataset", json={"identifier": "no/such"}, headers=h)
    assert r.status_code == 404
    assert env.client.get("/api/segments/status").json()["selected_dataset"] is None


def test_select_dataset(env):
    h = _ready(env)
    assert env.client.put("/api/segments/selected-dataset", json={"identifier": "acme/tiles"}, headers=h).status_code == 200
    assert env.client.get("/api/segments/status").json()["selected_dataset"] == "acme/tiles"


def test_mapping_rules(env):
    h = _ready(env)
    c = env.client
    put = lambda cls, cat: c.put("/api/segments/mappings", headers=h,
                                 json={"identifier": "acme/tiles", "spec_class_id": cls, "category_id": cat})
    assert put("lane_line", 1).json()["lane_line"] == {"id": 1, "name": "lane_line"}
    assert put("traffic_light", 1).status_code == 422      # cuboid class on a vector task
    assert put("curb", 99).status_code == 422              # category does not exist
    assert put("not_a_class", 1).status_code == 422
    assert put("lane_line", 3).json()["lane_line"]["id"] == 3   # update in place
    assert "lane_line" not in put("lane_line", None).json()      # removal
    put("lane_line", 1)
    comp = c.get("/api/segments/dataset", params={"identifier": "acme/tiles"}).json()["compatibility"]
    assert next(x for x in comp["classes"] if x["id"] == "lane_line")["confirmed_category"]["id"] == 1


def test_scan_job_counts_only(env):
    h = _ready(env)
    r = env.client.post("/api/segments/scan", json={"identifier": "acme/tiles"}, headers=h)
    job = wait_job(env.client, r.json()["id"])
    assert job["status"] == "succeeded", job
    res = job["result"]
    assert res["samples_scanned"] == 5 and res["label_status_counts"] == {"LABELED": 3, "NO_LABEL": 2}
    assert res["metadata_keys"] == {"batch": 2} and res["sample_name_shapes"] == {"tile_####": 5}
    assert "signed.example" not in str(job) and "u0" not in str(res)


def test_scan_failure_is_recorded(env):
    h = _ready(env)
    env.fake.fail_with = type("NotFoundError", (Exception,), {})("x")
    job = wait_job(env.client, env.client.post("/api/segments/scan", json={"identifier": "acme/tiles"}, headers=h).json()["id"])
    assert job["status"] == "failed" and "could not find" in job["error"]


def test_viewer_cannot_reach_remote(env):
    h = _ready(env)
    viewer, _ = add_user(env, h, "viewer2", "viewer")
    assert viewer.get("/api/segments/datasets").status_code == 403
    assert viewer.get("/api/segments/status").status_code == 200


def test_phase2_never_writes_remotely(env):
    h = _ready(env)
    env.client.get("/api/segments/datasets")
    env.client.get("/api/segments/dataset", params={"identifier": "acme/tiles"})
    job = wait_job(env.client, env.client.post("/api/segments/scan", json={"identifier": "acme/tiles"}, headers=h).json()["id"])
    assert job["status"] == "succeeded"          # the fake raises AssertionError on any add_/update_/delete_/clone_/upload_ call
    assert env.fake.keys_seen and set(env.fake.keys_seen) == {GOOD_KEY}
