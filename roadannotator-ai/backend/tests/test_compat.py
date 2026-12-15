import json

from app.config import REPO_ROOT
from app.services.compat import build_compat_report

SPEC = json.loads((REPO_ROOT / "spec" / "ANNOTATION_SCHEMA.json").read_text(encoding="utf-8"))


def report(task, cats=None, linking=True):
    ds = {"task_type": task, "categories": cats or [], "attribute_names": [], "enable_object_linking": linking}
    return build_compat_report(SPEC, ds, spec_approved=False)


def sup(rep):
    return {c["id"]: c["support"] for c in rep["classes"]}


def test_pointcloud_vector():
    s = sup(report("pointcloud-vector"))
    assert s["lane_line"] == s["road_segment"] == s["ground_return_label_zone"] == "supported"
    assert s["traffic_light"] == s["traffic_sign"] == "unsupported" and s["arrow"] == "unknown"


def test_pointcloud_cuboid():
    s = sup(report("pointcloud-cuboid"))
    assert s["traffic_light"] == "supported" and s["lane_line"] == "unsupported"


def test_image_vector_is_not_equivalent_to_3d():
    s = sup(report("vector"))
    assert s["lane_line"] == "image_space_only" and s["traffic_light"] == "unsupported"


def test_segmentation_supports_nothing():
    r = report("segmentation-bitmap")
    assert r["counts"]["supported"] == 0 and any("Segmentation" in w for w in r["warnings"])
    assert any("No specification class" in b for b in r["blockers"])


def test_unknown_task_type_assumes_nothing():
    r = report("brand-new-type")
    assert set(sup(r).values()) == {"unknown"} and any("not documented" in w for w in r["warnings"])


def test_multisensor_warning_and_linking_warning():
    r = report("multisensor-sequence", linking=None)
    assert any("Multi-sensor" in w for w in r["warnings"]) and any("linking" in w for w in r["warnings"])
    assert sup(r)["lane_line"] == "image_space_only"


def test_name_matching_normalises_case_and_separators():
    r = report("pointcloud-vector", [{"id": 7, "name": "Lane-Line"}, {"id": 8, "name": "Other thing"}])
    lane = next(c for c in r["classes"] if c["id"] == "lane_line")
    assert lane["suggested_category"]["id"] == 7
    assert [c["name"] for c in r["unmapped_categories"]] == ["Other thing"]


def test_ready_only_when_approved_and_mapped():
    ds = {"task_type": "pointcloud-vector", "categories": [], "attribute_names": ["fill"], "enable_object_linking": True}
    approved_no_map = build_compat_report(SPEC, ds, True, {})
    assert not approved_no_map["upload_ready"] and any("mapping" in b for b in approved_no_map["blockers"])
    mapped = {c["id"]: {"id": 1, "name": c["id"]} for c in SPEC["classes"] if c["geometry"] in ("polygon", "polyline")}
    assert build_compat_report(SPEC, ds, True, mapped)["upload_ready"] is True


def test_every_sdk_task_type_is_in_the_capability_table():
    """Guards against SDK drift: a new task type must be classified, never silently assumed."""
    import pytest
    typing = pytest.importorskip("segments.typing")
    from app.services.compat import TASK_CAPABILITIES
    missing = [t.value for t in typing.TaskType if t.value and t.value not in TASK_CAPABILITIES]
    assert missing == [], f"classify these new Segments.ai task types in compat.py: {missing}"
