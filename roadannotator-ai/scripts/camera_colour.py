#!/usr/bin/env python3
"""Paint colour of lane lines, read from the camera photos: how much yellower the stripe is than the road beside it.

Uses whatever photos exist in data/training_images/<uuid>/<frame:06d>.jpg (wide front camera). Only places where the
LiDAR also saw paint under the line are measured, 5-22 m ahead of the car. Result per line: (median yellowness, samples),
kept in data/qa/<uuid>/colour.json. On the 4 verified tasks white and black-and-white lines measured below 0.06 and
yellow lines above 0.08, with at least 15 samples.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "backend")]
from app.sensors import distortion  # noqa: E402
from app.sensors.geometry import CameraModel, world_to_ego  # noqa: E402
from build_road_maps import DATA  # noqa: E402

CAMERA = "cam_center_wide_front"
RATIONAL = next(i for i in distortion.INTERPRETATIONS if "rational" in i.lower())   # lines up with visible paint
BESIDE_M = 0.45


def camera(frame):
    c = next(c for c in frame["images"] if c["name"].startswith(CAMERA))
    e, d = c["extrinsics"], c.get("distortion") or {}
    return CameraModel(c["intrinsics"]["intrinsic_matrix"], [e["translation"][a] for a in "xyz"],
                       [e["rotation"][a] for a in ("qx", "qy", "qz", "qw")], c["camera_convention"], d.get("model"), d.get("coefficients"))


def project(frame, cam, P):
    e = frame["ego_pose"]
    E = world_to_ego(np.asarray(P, float), [e["position"][a] for a in "xyz"], [e["heading"][a] for a in ("qx", "qy", "qz", "qw")])
    z = cam.ego_to_camera_cv(E)[:, 2]
    uv = np.array(cam.project_ego_points(E, RATIONAL)[0], float)
    uv[z < 2.5] = np.nan
    return uv, z


def line_key(points):
    return hashlib.sha1(np.asarray(points, float).tobytes()).hexdigest()[:16]


def yellowness(v):
    s = v.sum()
    return ((v[0] + v[1]) / 2 - v[2]) / s * 3


def measure(uuid, lines, ev, zone):
    """{line key: [median yellowness, samples]} for every line (a list of points)."""
    store = DATA / "qa" / uuid / "colour.json"
    photos = sorted((DATA / "training_images" / uuid).glob("*.jpg"))
    known = json.loads(store.read_text(encoding="utf-8")) if store.exists() else {}
    if known.get("photos") != len(photos):
        known = {"photos": len(photos)}
    todo = [p for p in lines if line_key(p) not in known]
    if not todo:
        return known
    frames = json.loads((DATA / "training_labels" / uuid / "sample.json").read_text(encoding="utf-8"))["attributes"]["frames"]
    got = {line_key(p): [] for p in todo}
    for f in photos:
        fr, im = frames[int(f.stem)], None
        cam = camera(fr)
        for p in todo:
            e = ev.line(p, zone)
            k = e["obs"] & e["paint"]
            if k.sum() < 4:
                continue
            S, T = e["S"][k], e["T"][k]
            N = np.stack([-T[:, 1], T[:, 0], 0 * T[:, 0]], 1) * BESIDE_M
            uv, z = project(fr, cam, S)
            ok = np.isfinite(uv).all(1) & (z > 5) & (z < 22) & (uv[:, 0] > 60) & (uv[:, 0] < 3780) & (uv[:, 1] > 60) & (uv[:, 1] < 2100)
            if ok.sum() < 4:
                continue
            if im is None:
                im = np.asarray(Image.open(f).convert("RGB"))
            left, right = project(fr, cam, S + N)[0], project(fr, cam, S - N)[0]
            for j in np.flatnonzero(ok)[::2]:
                if not np.isfinite([*left[j], *right[j]]).all():
                    continue
                t = np.linspace(0, 1, 41)[:, None]
                px = (left[j] * (1 - t) + right[j] * t).round().astype(int)
                if (px < 0).any() or (px[:, 0] >= im.shape[1]).any() or (px[:, 1] >= im.shape[0]).any():
                    continue
                v = im[px[:, 1], px[:, 0]].astype(float)
                road, stripe = np.median(v, 0), v[np.argsort(-v.sum(1))[:4]].mean(0)
                if road.sum() > 90 and stripe.sum() - road.sum() > 60:      # skip the car's own dark edge, and faint paint
                    got[line_key(p)].append(yellowness(stripe) - yellowness(road))
    known.update({k: [round(float(np.median(v)), 3) if v else None, len(v)] for k, v in got.items()})
    store.write_text(json.dumps(known), encoding="utf-8")
    return known
