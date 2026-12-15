"""Synthetic Segments.ai 3D point cloud sequence manifest with the same structure as a real export.

All numbers are invented. Signed links carry fake AWS-style parameters so credential stripping can be tested.
"""
import copy
import math
from datetime import datetime, timedelta, timezone

import numpy as np

from app.sensors.geometry import GL_TO_CV, matrix_to_quat

BUCKET = "https://fake-bucket.s3.us-west-2.amazonaws.com"
ACCEL = "https://fake-bucket.s3-accelerate.amazonaws.com"
NAME = "veh000_2026-06-09_01-28-39-3.0-57.0"
UUID = "11111111-2222-3333-4444-555555555555"
EXPIRES = datetime(2026, 12, 10, 18, 8, 0, tzinfo=timezone.utc)

# name, row, col, focal px, look yaw (deg, ego frame, x forward / y left), distortion coefficients
CAMERAS = [
    ("cam_front_narrow", 0, 0, 6000.0, 0.0,
     dict(k1=20.0, k2=60.0, p1=1e-4, p2=-1e-4, k3=600.0, k4=20.2, k5=64.0, k6=650.0)),
    ("cam_front_wide", 0, 1, 1900.0, 0.0,
     dict(k1=-0.35, k2=0.15, p1=1e-4, p2=-3e-5, k3=0.03, k4=0.0, k5=-0.03, k6=0.11)),
    ("cam_left_back", 1, 0, 1900.0, 144.0,
     dict(k1=-0.36, k2=0.16, p1=2e-4, p2=1e-5, k3=0.03, k4=0.0, k5=-0.04, k6=0.11)),
]
W, H = 3840, 2160


def signed(url: str, lifetime: int = 86400, expires: datetime = EXPIRES) -> str:
    start = expires - timedelta(seconds=lifetime)
    host = url.replace(".s3.us-west-2.", ".s3-accelerate.")
    return (f"{host}?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=FAKECRED%2F20261209%2Fus-west-2%2Fs3%2Faws4_request"
            f"&X-Amz-Date={start:%Y%m%dT%H%M%SZ}&X-Amz-Expires={lifetime}&X-Amz-SignedHeaders=host&X-Amz-Signature=deadbeefdeadbeef")


def cam_quat(yaw_deg: float) -> dict:
    a = math.radians(yaw_deg)
    look = np.array([math.cos(a), math.sin(a), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(look, up)
    R = np.column_stack([right, up, -look])  # OpenGL camera axes (right, up, back) expressed in the ego frame
    qx, qy, qz, qw = matrix_to_quat(R)
    return {"qx": qx, "qy": qy, "qz": qz, "qw": qw}


def frame_times() -> list[float]:
    """Seconds after the recording start: 2 Hz context, 10 Hz dense core, 2 Hz context."""
    return [36.0 + 0.5 * i for i in range(6)] + [40.0 + 0.1 * i for i in range(30)] + [43.5 + 0.5 * i for i in range(6)]


def make_manifest(*, sign: bool = True, unit_scale: float = 1e6, window: bool = True, cameras=CAMERAS) -> dict:
    start = datetime(2026, 6, 9, 1, 28, 39, tzinfo=timezone.utc).timestamp()
    frames = []
    for i, t in enumerate(frame_times()):
        pcd_url = f"{BUCKET}/proj/seq/pcd/{i:06d}.pcd"
        pcd = {"url": pcd_url, "type": "pcd"}
        if sign:
            pcd["signed_url"] = signed(pcd_url)
        images = []
        for name, row, col, f, yaw, coeffs in cameras:
            url = f"{BUCKET}/proj/seq/cameras/{name}/{i:06d}.jpeg"
            img = {"name": name, "url": url, "row": row, "col": col,
                   "intrinsics": {"intrinsic_matrix": [[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]]},
                   "extrinsics": {"translation": {"x": 2.0, "y": 0.1 * col, "z": 1.3}, "rotation": cam_quat(yaw)},
                   "distortion": {"model": "brown-conrady", "coefficients": dict(coeffs)}}
            if sign:
                img["signed_url"] = signed(url)
            images.append(img)
        frames.append({"name": f"{NAME}-{i}", "timestamp": int(round((start + t) * unit_scale)), "pcd": pcd, "images": images,
                       "ego_pose": {"position": {"x": -100.0 + 30.0 * (t - 36.0), "y": 0.0, "z": 0.0},
                                    "heading": {"qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0}}, "default_z": 0})
    ortho = []
    for k, (x0, x1) in enumerate([(-80.0, 235.0), (235.0, 550.0)]):
        o = {"url": f"{BUCKET}/proj/seq/ortho/{k}.png",
             "corners": {"top_left": {"x": x0, "y": 48.0}, "top_right": {"x": x1, "y": 48.0},
                         "bottom_right": {"x": x1, "y": -50.0}, "bottom_left": {"x": x0, "y": -50.0}},
             "height_map": {"url": f"{BUCKET}/proj/seq/ortho/{k}_height.png", "encoding": "rgb16", "offset": -5.95, "scale": 0.01}}
        if sign:
            o["signed_url"] = signed(o["url"])
            o["height_map"]["signed_url"] = signed(o["height_map"]["url"])
        ortho.append(o)
    meta = {"scenery": "Highway", "mcap_weather": "Sunny", "project_type": "extended_context", "time_of_the_day": "Night",
            "recording_comments": ["highway_curved_split"], "parent_sequence_name": NAME}
    if window:
        meta["sequence_name"] = "veh000_2026-06-09_01-28-39-40.0-50.0"
    return {"uuid": UUID, "name": NAME, "priority": 0, "created_at": "2026-09-21T15:50:15Z", "created_by": "someone",
            "labeled_by": "someone", "attributes": {"frames": frames, "ortho_images": ortho}, "metadata": meta}


def clone(m: dict) -> dict:
    return copy.deepcopy(m)
