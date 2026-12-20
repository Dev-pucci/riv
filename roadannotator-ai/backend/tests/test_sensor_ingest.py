import io
import json
import os
from datetime import datetime, timezone

import httpx
import numpy as np
import pytest
from PIL import Image

from app.sensors import heightmap
from app.sensors.adapters import segments_pointcloud as adapter
from app.sensors.service import ingest, sanitize

from .conftest import GOOD_KEY, add_user, make_admin, wait_job
from .sensor_fixtures import CAMERAS, NAME, UUID, W, H, clone, make_manifest
from .test_sensor_files import make_pcd

NOW_AFTER = datetime(2026, 12, 11, tzinfo=timezone.utc)
NOW_BEFORE = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)


def raw(m):
    return json.dumps(m).encode()


def finding_ids(r):
    return {f["id"] for f in r["findings"]}


# ---- credentials
def test_signatures_are_removed_everywhere_before_anything_is_stored():
    m = make_manifest()
    res = ingest(raw(m), now=NOW_BEFORE)
    blob = json.dumps(res.sanitized) + json.dumps(res.report, default=str)
    for secret in ("X-Amz-Signature", "deadbeefdeadbeef", "FAKECRED", '"signed_url"', "X-Amz-Credential"):
        assert secret not in blob
    c = res.report["credentials"]
    # 42 frames x (1 pcd + 3 cameras) + 2 ortho tiles x (image + height map) signed_url fields
    assert c["signed_url_fields_removed"] == 42 * 4 + 2 * 2 and c["query_strings_stripped"] == 0
    assert c["still_valid_now"] is True and c["latest_expiry"] == "2026-12-10T18:08:00+00:00"
    assert next(f for f in res.report["findings"] if f["id"] == "signed-urls-removed")["severity"] == "attention"
    assert ingest(raw(m), now=NOW_AFTER).report["credentials"]["still_valid_now"] is False
    assert next(f for f in ingest(raw(m), now=NOW_AFTER).report["findings"] if f["id"] == "signed-urls-removed")["severity"] == "info"


def test_signed_query_strings_in_plain_url_fields_are_stripped_too():
    m = make_manifest(sign=False)
    f0 = m["attributes"]["frames"][0]
    f0["pcd"]["url"] += "?X-Amz-Expires=60&X-Amz-Date=20261210T000000Z&X-Amz-Signature=sekrit"
    res = ingest(raw(m), now=NOW_AFTER)
    assert "sekrit" not in json.dumps(res.sanitized) and res.report["credentials"]["query_strings_stripped"] == 1


def test_original_manifest_object_is_not_mutated_and_hash_is_of_the_original():
    m = make_manifest()
    before = json.dumps(m)
    sanitize(m)
    assert json.dumps(m) == before
    import hashlib
    assert ingest(raw(m)).source_sha256 == hashlib.sha256(raw(m)).hexdigest()


# ---- analysis of the synthetic sequence
def test_report_counts_timing_window_and_cameras():
    r = ingest(raw(make_manifest()), now=NOW_AFTER).report
    assert r["counts"] == {"frames": 42, "cameras": 3, "camera_images": 126, "ortho_images": 2, "with_ego_pose": 42}
    t = r["timing"]
    assert t["unit"]["unit"] == "us" and t["unit"]["confidence"] == "high" and t["monotonic"]
    assert [x["delta_ms"] for x in t["regimes"]] == [500.0, 1500.0, 100.0, 600.0, 500.0]
    w = r["labelled_window"]
    assert w["labelled_window_s"] == [40.0, 50.0] and w["median_delta_ms_inside"] == 100.0 and w["median_delta_ms_outside"] == 500.0
    ids = finding_ids(r)
    assert {"timestamp-unit", "timing-regimes", "fps-differs-from-manual", "labelled-window", "night-scene", "image-size-unverified"} <= ids
    cams = {c["name"]: c for c in r["cameras"]}
    hfov = lambda f: 2 * np.degrees(np.arctan((W / 2) / f))
    assert cams["cam_front_narrow"]["hfov_deg"] == pytest.approx(hfov(6000.0), abs=0.06) and cams["cam_front_wide"]["hfov_deg"] == pytest.approx(hfov(1900.0), abs=0.06)
    assert cams["cam_front_narrow"]["image_size_inferred"] == [W, H] and cams["cam_front_narrow"]["calibration_constant"]
    assert np.allclose(cams["cam_front_wide"]["look_direction_ego"], [1, 0, 0], atol=1e-3)
    assert np.allclose(cams["cam_left_back"]["look_direction_ego"], [np.cos(np.radians(144)), np.sin(np.radians(144)), 0], atol=1e-3)
    assert cams["cam_front_narrow"]["distortion_diagnosis"]["suggested_interpretation"] == "opencv_rational"
    assert cams["cam_front_wide"]["distortion_diagnosis"]["status"] == "ambiguous_verify"
    assert "distortion-cam_front_narrow" in ids and r["ego"]["path_length_m"] > 0


def test_ortho_coverage_is_reported():
    r = ingest(raw(make_manifest()), now=NOW_AFTER).report
    assert r["ortho_uncovered_frames"][:2] == [0, 1]
    assert next(f for f in r["findings"] if f["id"] == "ortho-coverage")["title"].startswith("2 frame")
    assert [t["frames_with_ego_inside"] for t in r["ortho"]][0] > 0 and r["ortho"][0]["height_map"]["offset"] == -5.95


def test_timestamp_in_nanoseconds_has_no_unit_warning():
    r = ingest(raw(make_manifest(unit_scale=1e9)), now=NOW_AFTER).report
    assert r["timing"]["unit"]["unit"] == "ns" and "timestamp-unit" not in finding_ids(r)


def test_no_window_hint_without_metadata():
    assert "labelled_window" not in ingest(raw(make_manifest(window=False))).report


def test_report_never_contains_urls():
    s = json.dumps(ingest(raw(make_manifest()), now=NOW_AFTER).report, default=str)
    assert "http" not in s and "amazonaws" not in s and "fake-bucket" not in s


# ---- other accepted shapes
def test_bare_attributes_and_single_frame_shapes_are_accepted():
    m = make_manifest()
    bare = ingest(raw(m["attributes"])).sequence
    assert bare.source_format == "segments:pointcloud-sequence" and len(bare.frames) == 42
    single = ingest(raw(m["attributes"]["frames"][0])).sequence
    assert single.source_format == "segments:pointcloud" and len(single.frames) == 1


# ---- rejection
def problems(m_or_bytes):
    with pytest.raises(adapter.ManifestError) as e:
        ingest(m_or_bytes if isinstance(m_or_bytes, bytes) else raw(m_or_bytes))
    return " | ".join(e.value.problems)


def test_malformed_manifests_report_every_problem():
    assert "valid UTF-8 JSON" in problems(b"{nope")
    assert "no frames" in problems({"attributes": {"frames": []}})
    m = make_manifest()
    m["attributes"]["frames"][0]["pcd"]["type"] = "weird"
    m["attributes"]["frames"][1]["images"][0]["intrinsics"]["intrinsic_matrix"] = [[0, 0, 1], [0, 1, 1], [0, 0, 1]]
    m["attributes"]["frames"][2]["ego_pose"]["heading"] = {"qx": 0, "qy": 0, "qz": 0, "qw": 0}
    m["attributes"]["frames"][3]["images"][0]["distortion"] = {"model": "magic", "coefficients": {"k1": 1}}
    m["attributes"]["frames"][4]["images"][0]["camera_convention"] = "Unity"
    m["attributes"]["ortho_images"][0]["corners"].pop("top_left")
    m["attributes"]["ortho_images"][1]["height_map"]["scale"] = -1
    out = problems(m)
    for needle in ("frames[0].pcd", "intrinsics", "quaternion has zero length", "distortion", "camera_convention", "ortho_images[0]", "height_map"):
        assert needle in out, needle


def test_nan_and_non_numeric_values_are_rejected():
    m = make_manifest()
    m["attributes"]["frames"][0]["ego_pose"]["position"]["x"] = "12"
    m["attributes"]["frames"][1]["images"][0]["extrinsics"]["translation"]["y"] = None
    out = problems(m)
    assert "ego_pose.position" in out and "extrinsics.translation" in out


# ---- camera grid position (row/col) is an optional viewer layout hint
def _all_images(m):
    return [im for f in m["attributes"]["frames"] for im in f["images"]]


def test_unset_row_and_col_are_accepted_as_returned_by_the_api():
    """Samples from get_sample() carry row and col as null, and other sources may omit them entirely."""
    m = make_manifest()
    for i, im in enumerate(_all_images(m)):
        if i % 2:
            im["row"] = im["col"] = None
        else:
            del im["row"], im["col"]
    r = ingest(raw(m))
    assert len(r.sequence.frames) == 42
    cams = r.report["cameras"]
    assert [c["name"] for c in cams] == sorted(c[0] for c in CAMERAS)
    assert all(c["row"] is None and c["col"] is None and c["frames_present"] == 42 for c in cams)


def test_cameras_with_a_grid_position_are_listed_before_those_without():
    m = make_manifest()
    gridded = CAMERAS[-1][0]                      # last by name, so the ordering rule is what puts it first
    for im in _all_images(m):
        if im["name"] != gridded:
            im["row"] = im["col"] = None
    names = [c["name"] for c in ingest(raw(m)).report["cameras"]]
    assert names[0] == gridded and names[1:] == sorted(names[1:])


def test_unnamed_cameras_without_grid_position_get_distinct_names():
    m = make_manifest()
    for im in _all_images(m):
        del im["name"], im["row"], im["col"]
    names = {c["name"] for c in ingest(raw(m)).report["cameras"]}
    assert names == {f"camera_{j}" for j in range(len(CAMERAS))}


@pytest.mark.parametrize("bad", ["0", 1.5, True])
def test_row_and_col_that_are_present_must_be_integers(bad):
    m = make_manifest()
    m["attributes"]["frames"][0]["images"][0]["col"] = bad
    assert "frames[0].images[0]: row and col must be integers when given" in problems(m)


def test_duplicate_frame_names_rejected_and_multisensor_unsupported():
    m = make_manifest()
    m["attributes"]["frames"][1]["name"] = m["attributes"]["frames"][0]["name"]
    assert "not unique" in problems(m)
    with pytest.raises(adapter.UnsupportedFormat) as e:
        ingest(raw({"attributes": {"sensors": [{"name": "Lidar", "task_type": "pointcloud-cuboid-sequence", "attributes": {}}]}}))
    assert "multi-sensor" in e.value.problems[0] and "Lidar" in e.value.problems[0]
    with pytest.raises(adapter.UnsupportedFormat):
        ingest(raw({"image": {"url": "https://x/y.jpg"}}))


def test_uncalibrated_cameras_and_varying_calibration_are_flagged():
    m = make_manifest()
    for f in m["attributes"]["frames"]:
        f["images"][2].pop("intrinsics")
    m["attributes"]["frames"][5]["images"][0]["intrinsics"]["intrinsic_matrix"][0][2] += 3
    ids = finding_ids(ingest(raw(m)).report)
    assert {"uncalibrated-cameras", "calibration-varies"} <= ids


def test_timestamps_going_backwards_are_flagged():
    m = make_manifest()
    m["attributes"]["frames"][10]["timestamp"] = m["attributes"]["frames"][3]["timestamp"]
    assert "timestamps-not-monotonic" in finding_ids(ingest(raw(m)).report)


@pytest.mark.skipif(not os.environ.get("RA_TEST_MANIFEST"), reason="set RA_TEST_MANIFEST to a local real manifest")
def test_real_manifest_if_available():
    """Runs only where the confidential manifest exists. It is never stored in the repository."""
    data = open(os.environ["RA_TEST_MANIFEST"], "rb").read()
    res = ingest(data, now=NOW_AFTER)
    s = json.dumps(res.report, default=str)
    assert res.report["counts"]["cameras"] >= 1 and res.report["counts"]["frames"] >= 1
    assert "http" not in s and "X-Amz" not in json.dumps(res.sanitized) and "signed_url" not in json.dumps(res.sanitized)


# ---- API
def upload(env, h, m, name="manifest.json", client=None):
    data = m if isinstance(m, bytes) else raw(m)
    return (client or env.client).post("/api/sensors/manifests", files={"file": (name, data)}, headers=h)


def test_api_upload_list_report_frames_and_duplicates(env):
    h = make_admin(env)
    r = upload(env, h, make_manifest())
    assert r.status_code == 200, r.text
    s = r.json()
    assert s["frames"] == 42 and s["cameras"] == 3 and s["name"] == NAME and s["sample_uuid"] == UUID and s["duplicate"] is False
    assert s["findings"]["attention"] >= 1 and s["scene"]["scenery"] == "Highway"
    assert upload(env, h, make_manifest()).json() == {**s, "duplicate": True}
    mid = s["id"]
    assert env.client.get("/api/sensors/manifests").json()[0]["id"] == mid
    rep = env.client.get(f"/api/sensors/manifests/{mid}").json()["report"]
    assert rep["counts"]["frames"] == 42
    fr = env.client.get(f"/api/sensors/manifests/{mid}/frames", params={"offset": 5, "limit": 3}).json()
    assert fr["total"] == 42 and [f["index"] for f in fr["frames"]] == [5, 6, 7]
    assert [f["delta_ms"] for f in fr["frames"]] == [500.0, 1500.0, 100.0]       # frames 5, 6, 7 (a 1.5 s gap before the dense core)
    assert fr["frames"][0]["cameras"][0]["asset"]["extension"] == "jpeg"
    everything = env.client.get("/api/sensors/manifests").text + json.dumps(rep) + json.dumps(fr)
    assert "amazonaws" not in everything and "fake-bucket" not in everything and "X-Amz" not in everything


def test_stored_file_and_database_hold_no_credentials(env):
    h = make_admin(env)
    upload(env, h, make_manifest())
    files = list((env.settings.data_dir / "manifests").rglob("*.json"))
    assert len(files) == 1 and "X-Amz-Signature" not in files[0].read_text() and "signed_url" not in files[0].read_text()
    for path in env.settings.data_dir.rglob("*"):
        if path.is_file():
            assert b"deadbeefdeadbeef" not in path.read_bytes(), path.name


def test_api_rejections_and_permissions(env):
    h = make_admin(env)
    r = upload(env, h, b"{bad")
    assert r.status_code == 422 and "valid UTF-8 JSON" in r.json()["detail"]["problems"][0]
    r = upload(env, h, {"attributes": {"sensors": []}})
    assert r.status_code == 415
    env.app.state.settings.max_manifest_mb = 0
    assert upload(env, h, make_manifest()).status_code == 413
    env.app.state.settings.max_manifest_mb = 100
    viewer, vh = add_user(env, h, "viewer1", "viewer")
    assert upload(env, vh, make_manifest(), client=viewer).status_code == 403
    assert viewer.get("/api/sensors/manifests").status_code == 200
    assert env.client.get("/api/sensors/manifests/999").status_code == 404
    assert env.client.get("/api/system/status").json()["sensors"] == {"manifest_count": 0, "latest": None}


def test_dashboard_reports_the_latest_manifest(env):
    h = make_admin(env)
    upload(env, h, make_manifest())
    assert env.client.get("/api/system/status").json()["sensors"]["latest"] == {
        "name": NAME, "frames": 42, "cameras": 3, "format": "segments:pointcloud-sequence"}


# ---- asset inspection job (official SDK refresh + bounded fetches, all mocked)
def jpeg(size):
    b = io.BytesIO()
    Image.new("RGB", size, (90, 90, 90)).save(b, "JPEG", quality=30)
    return b.getvalue()


def fresh_attributes():
    from .sensor_fixtures import make_manifest as mm
    return mm(sign=True)["attributes"]   # as returned by get_sample(include_signed_url=True): carries signed_url


def mock_assets(forbidden: str | None = None):
    pcd_bytes, _ = make_pcd("binary", n=2000)
    hm = heightmap.encode_height(np.full((20, 50), 1.0), -5.95, 0.01)
    hm_png = io.BytesIO()
    Image.fromarray(hm, "RGB").save(hm_png, "PNG")
    ortho = io.BytesIO()
    Image.new("RGB", (100, 40)).save(ortho, "PNG")
    log = []

    def handler(request: httpx.Request):
        path = request.url.path
        log.append((path, request.headers.get("range")))
        assert request.url.scheme == "https" and "X-Amz-Signature" in str(request.url)   # fresh signed link was used
        if forbidden and forbidden in path:
            return httpx.Response(403)
        if path.endswith(".pcd"):
            body = pcd_bytes
        elif "cam_front_narrow" in path:
            body = jpeg((W, H))
        elif path.endswith(".jpeg"):
            body = jpeg((640, 360))
        elif path.endswith("_height.png"):
            body = hm_png.getvalue()
        else:
            body = ortho.getvalue()
        rng = request.headers.get("range")
        if rng:
            return httpx.Response(206, content=body[: int(rng.split("-")[1]) + 1])
        return httpx.Response(200, content=body)
    return httpx.MockTransport(handler), log


def test_asset_inspection_job_end_to_end(env):
    h = make_admin(env)
    mid = upload(env, h, make_manifest()).json()["id"]
    env.client.put("/api/segments/key", json={"api_key": GOOD_KEY}, headers=h)
    env.fake.sample_attributes = fresh_attributes()
    env.app.state.asset_transport, log = mock_assets()
    jid = env.client.post(f"/api/sensors/manifests/{mid}/inspect-assets", json={"frame_indices": [0, 7]}, headers=h).json()["id"]
    job = wait_job(env.client, jid)
    assert job["status"] == "succeeded", job
    assert env.fake.get_sample_calls == [(UUID, True)]                       # official refresh, signed links requested
    res = job["result"]
    assert res["errors"] == [] and res["assets_checked"] == 2 * (1 + 3) + 4
    f0 = res["frames"]["0"]
    assert f0["pcd"]["points"] == 2000 and f0["pcd"]["has_intensity"] and f0["pcd"]["bounds"]["x"][0] < 0
    assert f0["cameras"]["cam_front_narrow"] == {"format": "JPEG", "size": [W, H], "mode": "RGB", "matches_inferred_size_within_1pct": True}
    assert f0["cameras"]["cam_front_wide"]["matches_inferred_size_within_1pct"] is False and f0["cameras"]["cam_front_wide"]["size"] == [640, 360]
    assert res["ortho"][0]["ortho_image"]["size"] == [100, 40]
    assert res["ortho"][0]["height_map"]["shape"] == [20, 50] and res["ortho"][0]["height_map"]["z_max"] == pytest.approx(1.0, abs=0.01)
    assert any(r for _, r in log if r and r.startswith("bytes=0-"))        # header-only requests were used
    blob = json.dumps(job) + env.client.get("/api/audit").text
    assert "amazonaws" not in blob and "X-Amz" not in blob and GOOD_KEY not in blob


def test_asset_inspection_reports_denied_links_without_leaking_them(env):
    h = make_admin(env)
    mid = upload(env, h, make_manifest()).json()["id"]
    env.client.put("/api/segments/key", json={"api_key": GOOD_KEY}, headers=h)
    env.fake.sample_attributes = fresh_attributes()
    env.app.state.asset_transport, _ = mock_assets(forbidden="cam_left_back")
    job = wait_job(env.client, env.client.post(f"/api/sensors/manifests/{mid}/inspect-assets", json={"frame_indices": [0], "include_ortho": False}, headers=h).json()["id"])
    assert job["status"] == "succeeded"
    errs = job["result"]["errors"]
    assert [e["code"] for e in errs] == ["access_denied"] and errs[0]["asset"] == "camera[0:cam_left_back]"
    assert "amazonaws" not in json.dumps(job) and job["result"]["frames"]["0"]["pcd"]["points"] == 2000


def test_asset_inspection_failure_modes(env):
    h = make_admin(env)
    mid = upload(env, h, make_manifest()).json()["id"]
    post = lambda body=None: env.client.post(f"/api/sensors/manifests/{mid}/inspect-assets", json=body or {"frame_indices": [0]}, headers=h)
    assert post({"frame_indices": [99]}).status_code == 422
    assert post({"frame_indices": [0, 1, 2, 3]}).status_code == 422                   # more than 3
    job = wait_job(env.client, post().json()["id"])                                  # no API key stored
    assert job["status"] == "failed" and "No Segments.ai API key" in job["error"]
    env.client.put("/api/segments/key", json={"api_key": GOOD_KEY}, headers=h)
    job = wait_job(env.client, post().json()["id"])                                  # sample not found
    assert job["status"] == "failed" and "could not find" in job["error"]
    env.fake.sample_attributes = make_manifest(sign=False)["attributes"]            # SDK returned no signed links
    job = wait_job(env.client, post().json()["id"])
    assert job["status"] == "failed" and "no signed asset links" in job["error"]


def test_asset_inspection_blocks_unlisted_hosts(env):
    h = make_admin(env)
    mid = upload(env, h, make_manifest()).json()["id"]
    env.client.put("/api/segments/key", json={"api_key": GOOD_KEY}, headers=h)
    attrs = fresh_attributes()
    attrs["frames"][0]["pcd"]["signed_url"] = "https://evil.example.com/a.pcd?X-Amz-Signature=x"
    env.fake.sample_attributes = attrs
    env.app.state.asset_transport, _ = mock_assets()
    job = wait_job(env.client, env.client.post(f"/api/sensors/manifests/{mid}/inspect-assets", json={"frame_indices": [0], "include_ortho": False}, headers=h).json()["id"])
    assert "host_not_allowed" in [e["code"] for e in job["result"]["errors"]]
