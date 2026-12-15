import math

import numpy as np
import pytest

from app.sensors import distortion as dist
from app.sensors import timing
from app.sensors.geometry import GL_TO_CV, CameraModel, ego_to_world, matrix_to_quat, quat_to_matrix, world_to_ego

WIDE = dict(k1=-0.35, k2=0.15, p1=1e-4, p2=-3e-5, k3=0.03, k4=0.0, k5=-0.03, k6=0.11)
NARROW = dict(k1=20.0, k2=60.0, p1=1e-4, p2=-1e-4, k3=600.0, k4=20.2, k5=64.0, k6=650.0)


# ---- rotations and poses
def test_quaternion_matrix_roundtrip_and_orthonormality():
    rng = np.random.default_rng(1)
    for _ in range(50):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        R = quat_to_matrix(q)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12) and abs(np.linalg.det(R) - 1) < 1e-12
        assert np.allclose(quat_to_matrix(matrix_to_quat(R)), R, atol=1e-9)


def test_known_rotation_90_degrees_about_z():
    s = math.sqrt(0.5)
    R = quat_to_matrix((0, 0, s, s))
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-12)   # x axis -> y axis


def test_zero_quaternion_rejected_and_non_unit_normalised():
    with pytest.raises(ValueError):
        quat_to_matrix((0, 0, 0, 0))
    assert np.allclose(quat_to_matrix((0, 0, 0, 2.0)), np.eye(3))


def test_ego_world_roundtrip():
    pts = np.random.default_rng(2).normal(size=(10, 3))
    pos, q = (10.0, -3.0, 1.5), (0.1, -0.2, 0.3, 0.9)
    assert np.allclose(world_to_ego(ego_to_world(pts, pos, q), pos, q), pts, atol=1e-10)


# ---- cameras
def cam(yaw_deg=0.0, convention="OpenGL", coeffs=None, model=None, f=1000.0):
    from tests.sensor_fixtures import cam_quat
    q = cam_quat(yaw_deg)
    if convention == "OpenCV":   # same physical camera expressed in the OpenCV convention
        R = quat_to_matrix((q["qx"], q["qy"], q["qz"], q["qw"])) @ GL_TO_CV
        q = dict(zip(("qx", "qy", "qz", "qw"), matrix_to_quat(R)))
    K = [[f, 0, 960], [0, f, 540], [0, 0, 1]]
    return CameraModel(K, (2.0, 0.0, 1.3), (q["qx"], q["qy"], q["qz"], q["qw"]), convention, model, coeffs)


def test_identity_opengl_camera_looks_down_minus_z():
    c = CameraModel(np.eye(3), (0, 0, 0), (0, 0, 0, 1), "OpenGL")
    assert np.allclose(c.look_direction_ego(), [0, 0, -1])


@pytest.mark.parametrize("yaw", [0.0, 45.0, 144.0, -90.0])
def test_look_direction_matches_the_intended_yaw(yaw):
    a = math.radians(yaw)
    assert np.allclose(cam(yaw).look_direction_ego(), [math.cos(a), math.sin(a), 0], atol=1e-9)


def test_projection_directions_follow_the_camera_convention():
    c = cam(0.0)
    origin = np.array([2.0, 0.0, 1.3])
    px, front = c.project_ego_points(np.array([origin + [10, 0, 0], origin + [10, -1, 0], origin + [10, 0, 1], origin + [-10, 0, 0]]))
    assert np.allclose(px[0], [960, 540], atol=1e-6)        # on the optical axis -> principal point
    assert px[1][0] > 960 and np.isclose(px[1][1], 540)      # to the right (ego -y when facing +x) -> right of centre
    assert px[2][1] < 540                                    # above -> smaller v (image y points down)
    assert not front[3] and np.isnan(px[3]).all()            # behind the camera


def test_opengl_and_opencv_declarations_give_identical_pixels():
    pts = np.array([[12.0, -2.0, 0.5], [30.0, 4.0, -1.0], [8.0, 0.5, 2.0]])
    a, _ = cam(30.0, "OpenGL").project_ego_points(pts)
    b, _ = cam(30.0, "OpenCV").project_ego_points(pts)
    assert np.allclose(a, b, atol=1e-6)


@pytest.mark.parametrize("model,coeffs,interp", [
    (None, None, None), ("brown-conrady", WIDE, dist.DOCUMENTED), ("brown-conrady", WIDE, dist.RATIONAL),
    ("brown-conrady", NARROW, dist.RATIONAL), ("fisheye", dict(k1=-0.05, k2=-0.01, k3=-0.002, k4=0.001), None)])
def test_project_then_unproject_hits_the_same_point(model, coeffs, interp):
    c = cam(20.0, coeffs=coeffs, model=model, f=1900.0 if model != "brown-conrady" or coeffs is WIDE else 6000.0)
    org = c.t
    pts = org + np.array([[20, 5, 1.0], [25, -6, -0.5], [15, 1, 0.2], [30, 12, 2.0]]) @ quat_to_matrix((0, 0, math.sin(math.radians(10)), math.cos(math.radians(10)))).T
    px, front = c.project_ego_points(pts, interp)
    assume = front & np.isfinite(px).all(axis=1)
    o, d = c.pixel_rays_ego(px[assume], interp)
    v = pts[assume] - o
    ang = np.arccos(np.clip(np.sum(d * v, 1) / np.linalg.norm(v, axis=1), -1, 1))
    assert assume.any() and ang.max() < 1e-5


# ---- distortion interpretation
def test_candidates_and_explicit_choice():
    assert dist.candidates("brown-conrady", dict(k1=-0.1, k2=0.0, k3=0.0, p1=0, p2=0)) == [dist.DOCUMENTED]
    assert dist.candidates("brown-conrady", WIDE) == [dist.DOCUMENTED, dist.RATIONAL]
    assert dist.candidates("fisheye", {}) == [dist.FISHEYE] and dist.candidates(None, None) == []
    with pytest.raises(ValueError):
        dist.distort(np.array([0.1]), np.array([0.1]), "brown-conrady", WIDE, None)       # ambiguous: must choose
    with pytest.raises(ValueError):
        dist.distort(np.array([0.1]), np.array([0.1]), "brown-conrady", WIDE, "nonsense")


def test_documented_and_rational_differ_only_through_k4_to_k6():
    x = np.array([0.4])
    a = dist.distort(x, x * 0.5, "brown-conrady", WIDE, dist.DOCUMENTED)
    b = dist.distort(x, x * 0.5, "brown-conrady", WIDE, dist.RATIONAL)
    assert not np.allclose(a, b, atol=1e-4)
    no_extra = {**WIDE, "k4": 0.0, "k5": 0.0, "k6": 0.0}
    assert np.allclose(dist.distort(x, x, "brown-conrady", no_extra, dist.DOCUMENTED),
                       dist.distort(x, x, "brown-conrady", no_extra, dist.RATIONAL))


def test_diagnosis_flags_the_implausible_reading_for_a_narrow_lens():
    K = [[6000, 0, 1920], [0, 6000, 1080], [0, 0, 1]]
    d = dist.diagnose("brown-conrady", NARROW, K, (3840, 2160))
    assert d["status"] == "one_reading_plausible" and d["suggested_interpretation"] == dist.RATIONAL
    assert d["readings"][dist.DOCUMENTED]["plausible"] is False
    assert d["interpretation_difference_px"]["corner"] > 1000 and d["verified"] is False


def test_diagnosis_asks_for_verification_when_both_readings_are_plausible():
    K = [[1900, 0, 1920], [0, 1900, 1080], [0, 0, 1]]
    d = dist.diagnose("brown-conrady", WIDE, K, (3840, 2160))
    assert d["status"] == "ambiguous_verify" and d["suggested_interpretation"] is None
    assert 50 < d["interpretation_difference_px"]["corner"] < 1000


def test_diagnosis_single_reading_when_no_extra_coefficients():
    K = [[1900, 0, 1920], [0, 1900, 1080], [0, 0, 1]]
    d = dist.diagnose("brown-conrady", dict(k1=-0.3, k2=0.07, k3=0.0, p1=0.001, p2=-0.002), K, (3840, 2160))
    assert d["status"] == "single_reading" and d["suggested_interpretation"] == dist.DOCUMENTED


# ---- timing
@pytest.mark.parametrize("value,unit", [(1_780_968_553_900_003, "us"), (1_780_968_553_900_003_000, "ns"),
                                        (1_780_968_553_900, "ms"), (1_780_968_553, "s")])
def test_unit_inference_from_calendar_plausibility(value, unit):
    r = timing.infer_unit([value, value + 1])
    assert r["unit"] == unit and r["confidence"] == "high"


def test_unit_unknown_for_relative_or_non_numeric_values():
    assert timing.infer_unit([1, 2, 3])["unit"] is None
    assert timing.infer_unit(["00001", "00002"])["unit"] is None
    assert timing.infer_unit([None, 1])["confidence"] == "unknown"


def test_regimes_monotonic_and_gaps():
    ms = [i * 500 for i in range(5)] + [2000 + 300] + [2300 + 100 * i for i in range(1, 11)]
    r = timing.analyse([m * 1000 + 1_780_000_000_000_000 for m in ms], "us")
    assert r["monotonic"] and [x["delta_ms"] for x in r["regimes"]] == [500.0, 300.0, 100.0]
    assert r["regimes"][0]["count"] == 4 + 0 or r["regimes"][0]["count"] >= 4
    assert r["median_fps"] == 10.0


def test_non_monotonic_timestamps_detected():
    r = timing.analyse([1_780_000_000_000_000 + x for x in (0, 100_000, 100_000, 50_000)], "us")
    assert r["monotonic"] is False and r["duplicate_count"] == 1
