#!/usr/bin/env python3
"""Build one combined world-frame road map per verified sample, and check what the thinning costs.

Input (from the download step, all git-ignored under data/):
  data/training_labels/<uuid>/sample.json   frames with ego poses (credentials removed)
  data/training_labels/<uuid>/label.json    verified ground-truth label (used by `check` only)
  data/training_pcd/<uuid>/<frame:06d>.npz  every LiDAR frame, all PCD fields

Points in each frame are in the ego frame; world = R(ego heading) p + ego position (verified against the labelled
sign cuboids). Each frame is cut to MIN_RANGE..MAX_RANGE metres from the vehicle, moved to world coordinates and
merged into a voxel grid. Per voxel the map keeps the mean position, mean and max intensity and reflectance, the
mean per-LiDAR reflectance rank, and the number of raw points.

The 8 LiDARs report reflectance on different scales (median road values about 0-3 on LiDARs 0-3 and about 12 on the
others), so a raw mean mostly says which LiDAR saw the spot. reflectance_rank fixes that without a calibration: within
each frame, each point's reflectance becomes its rank among that LiDAR's points (0..1, ties share their mean rank).
On solid lane lines this lifts paint-vs-road separability (AUC) from about 0.61 to 0.83.

Usage:  python scripts/build_road_maps.py build [uuid ...]    (default: every sample with downloaded frames)
        python scripts/build_road_maps.py check <uuid>        lane-paint separability before vs after thinning
Output: data/training_maps/<uuid>/map_<voxel_cm>cm.npz
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))
from app.sensors.geometry import quat_to_matrix  # noqa: E402

DATA = REPO / "data"
VOXEL = 0.03          # metres
MIN_RANGE = 2.5       # metres: closer returns are mostly the vehicle itself
MAX_RANGE = 60.0      # metres: farther returns are sparse; other frames see that road from closer
CHUNK = 8             # frames merged per step (bounds memory)
BITS = 21             # voxel index bits per axis: 2^21 x 3 cm = 63 km of room


def pose(frame):
    e = frame["ego_pose"]
    return (np.array([e["position"][k] for k in "xyz"], float),
            quat_to_matrix([e["heading"][k] for k in ("qx", "qy", "qz", "qw")]))


def rank01(v):
    """Rank of each value among all values, scaled to 0..1; equal values share their mean rank."""
    _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    return ((np.cumsum(cnt) - (cnt - 1) / 2) / len(v))[inv.ravel()]


def per_lidar_rank(values, lidar_id):
    out = np.empty(len(values))
    for lid in np.unique(lidar_id):
        m = lidar_id == lid
        out[m] = rank01(values[m])
    return out


def frame_points(path, t, R, min_range=MIN_RANGE, max_range=MAX_RANGE):
    """World points of one frame in the range band: (xyz, intensity, reflectance, per-LiDAR reflectance rank)."""
    with np.load(path) as z:
        x, y, zz = z["x"], z["y"], z["z"]
        r2 = x.astype(np.float64) ** 2 + y.astype(np.float64) ** 2
        keep = (r2 >= min_range ** 2) & (r2 <= max_range ** 2)
        p = np.stack([x[keep], y[keep], zz[keep]], 1).astype(np.float64)
        rf = z["reflectance"][keep]
        return p @ R.T + t, z["intensity"][keep], rf, per_lidar_rank(rf, z["lidar_id"][keep])


N_SUMS = 6   # x, y, z, intensity, reflectance, reflectance rank (then 2 maxima, then the count)


def aggregate(keys, *cols):
    """Combine rows with equal voxel keys: the first N_SUMS columns and the count are added, the maxima kept."""
    order = np.argsort(keys, kind="stable")
    k = keys[order]
    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    sums = [np.add.reduceat(c[order], starts) for c in cols[:N_SUMS]]
    maxes = [np.maximum.reduceat(c[order], starts) for c in cols[N_SUMS:-1]]
    return (k[starts], *sums, *maxes, np.add.reduceat(cols[-1][order], starts))


def voxel_keys(w, origin, voxel):
    idx = np.floor((w - origin) / voxel).astype(np.int64)
    if idx.min() < 0 or idx.max() >= 2 ** BITS:
        raise ValueError("points fall outside the voxel index range")
    return (idx[:, 0] << (2 * BITS)) | (idx[:, 1] << BITS) | idx[:, 2]


def build(uuid, voxel=VOXEL):
    sample = json.loads((DATA / "training_labels" / uuid / "sample.json").read_text(encoding="utf-8"))
    frames = sample["attributes"]["frames"]
    egos = np.array([pose(f)[0] for f in frames])
    origin = np.floor(egos.min(0)) - [MAX_RANGE + 10, MAX_RANGE + 10, 50]
    acc, raw_in, t0 = None, 0, time.time()
    for start in range(0, len(frames), CHUNK):
        parts = []
        for i in range(start, min(start + CHUNK, len(frames))):
            t, R = pose(frames[i])
            parts.append(frame_points(DATA / "training_pcd" / uuid / f"{i:06d}.npz", t, R))
        w, it, rf, rk = (np.concatenate([p[j] for p in parts]) for j in range(4))
        raw_in += len(w)
        chunk = aggregate(voxel_keys(w, origin, voxel), w[:, 0], w[:, 1], w[:, 2], it.astype(np.float64),
                          rf.astype(np.float64), rk, it.astype(np.uint8), rf.astype(np.uint8),
                          np.ones(len(w), np.int64))
        acc = chunk if acc is None else aggregate(*(np.concatenate([a, b]) for a, b in zip(acc, chunk)))
    keys, sx, sy, sz, si, sr, srk, mi, mr, cnt = acc
    xyz = (np.stack([sx, sy, sz], 1) / cnt[:, None]).astype(np.float32)
    out = DATA / "training_maps" / uuid
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"map_{round(voxel * 100)}cm.npz"
    np.savez_compressed(path, xyz=xyz, intensity_mean=(si / cnt).astype(np.float32),
                        reflectance_mean=(sr / cnt).astype(np.float32),
                        reflectance_rank=(srk / cnt).astype(np.float32), intensity_max=mi, reflectance_max=mr,
                        count=np.minimum(cnt, 65535).astype(np.uint16), origin=origin, voxel=voxel,
                        params=json.dumps({"min_range": MIN_RANGE, "max_range": MAX_RANGE, "frames": len(frames),
                                           "raw_points_used": int(raw_in), "name": sample.get("name"),
                                           "reflectance_rank": "per frame, per lidar_id, 0..1, ties share mean rank"}))
    print(f"{uuid[:8]} {sample.get('name')}: {len(frames)} frames, {raw_in / 1e6:.1f} M points in range -> "
          f"{len(xyz) / 1e6:.2f} M voxels ({raw_in / len(xyz):.1f} raw points each) | "
          f"{path.stat().st_size / 1e6:.0f} MB | {time.time() - t0:.0f} s", flush=True)


# ---- check: does thinning keep the lane-paint signal, and does the map line up with the verified lane lines?

def dist_to_segments(P, A, B):
    """Horizontal distance from each point to the nearest segment, and the point's height above that segment."""
    AB = B - A
    best, dz = np.full(len(P), np.inf), np.zeros(len(P))
    for k in range(len(A)):
        ab = AB[k, :2]
        L = ab @ ab
        t = np.clip(((P[:, :2] - A[k, :2]) @ ab) / L, 0, 1) if L > 0 else np.zeros(len(P))
        c = A[k] + t[:, None] * AB[k]
        d = np.hypot(P[:, 0] - c[:, 0], P[:, 1] - c[:, 1])
        m = d < best
        best[m], dz[m] = d[m], (P[:, 2] - c[:, 2])[m]
    return best, dz


def auc(pos, neg):
    """Probability that a random 'on paint' value exceeds a random 'off paint' value (0.5 = no signal)."""
    v = np.concatenate([pos, neg]).astype(np.float64)
    ranks = np.argsort(np.argsort(v, kind="stable"), kind="stable") + 1.0
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def check(uuid, lane_category_id, voxel=VOXEL, patch_m=60.0):
    sample = json.loads((DATA / "training_labels" / uuid / "sample.json").read_text(encoding="utf-8"))
    frames = sample["attributes"]["frames"]
    lab = json.loads((DATA / "training_labels" / uuid / "label.json").read_text(encoding="utf-8"))
    lines = [a for a in lab["attributes"]["frames"][0]["annotations"]
             if a.get("type") == "polyline" and a["category_id"] == lane_category_id]
    solid_flag = [a.get("attributes", {}).get("lane_line_fill") in ("solid", "double_solid") for a in lines]
    segs = [np.asarray(a["points"], float) for a in lines]
    A = np.concatenate([p[:-1] for p in segs]); B = np.concatenate([p[1:] for p in segs])
    solid = np.concatenate([np.full(len(p) - 1, f) for p, f in zip(segs, solid_flag)])
    mid = len(frames) // 2
    c = pose(frames[mid])[0]
    lo, hi = c[:2] - patch_m / 2, c[:2] + patch_m / 2
    sel = lambda P: (P[:, 0] > lo[0]) & (P[:, 0] < hi[0]) & (P[:, 1] > lo[1]) & (P[:, 1] < hi[1])
    near = (np.minimum(A, B)[:, 0] < hi[0] + 1) & (np.maximum(A, B)[:, 0] > lo[0] - 1) & \
           (np.minimum(A, B)[:, 1] < hi[1] + 1) & (np.maximum(A, B)[:, 1] > lo[1] - 1)
    A, B, solid = A[near], B[near], solid[near]
    # full-resolution points of the same patch, from every frame
    raw_p, raw_r, raw_k = [], [], []
    for i in range(len(frames)):
        t, R = pose(frames[i])
        w, _, rf, rk = frame_points(DATA / "training_pcd" / uuid / f"{i:06d}.npz", t, R)
        m = sel(w)
        raw_p.append(w[m]); raw_r.append(rf[m]); raw_k.append(rk[m])
    raw_p, raw_r, raw_k = np.concatenate(raw_p), np.concatenate(raw_r), np.concatenate(raw_k)
    rng = np.random.default_rng(0)
    if len(raw_p) > 400_000:
        k = rng.choice(len(raw_p), 400_000, replace=False)
        raw_p, raw_r, raw_k = raw_p[k], raw_r[k], raw_k[k]
    with np.load(DATA / "training_maps" / uuid / f"map_{round(voxel * 100)}cm.npz") as z:
        m = sel(z["xyz"].astype(np.float64))
        vox_p, vox_r = z["xyz"][m].astype(np.float64), z["reflectance_mean"][m]
        vox_k = z["reflectance_rank"][m] if "reflectance_rank" in z.files else None
    print(f"patch {patch_m:.0f} m around frame {mid}: {len(A)} lane-line segments ({solid.sum()} solid) | "
          f"raw points sampled {len(raw_p):,} | voxels {len(vox_p):,}")
    print("  paint-vs-road separability (AUC; 0.5 = none, 1 = perfect): on paint = within 8 cm of a lane line, "
          "road = 0.4-1.5 m away, both within 25 cm of its height")
    for name, P, values in (("full resolution", raw_p, (("raw", raw_r), ("rank", raw_k))),
                            (f"{voxel * 100:.0f} cm map", vox_p, (("raw", vox_r), ("rank", vox_k)))):
        for which, (a, b) in (("all lines", (A, B)), ("solid lines", (A[solid], B[solid]))):
            if not len(a):
                continue
            d, dz = dist_to_segments(P, a, b)
            road = np.abs(dz) < 0.25
            on, off = road & (d < 0.08), road & (d > 0.4) & (d < 1.5)
            cells = " | ".join(f"{vn} {auc(v[on], v[off]):.3f}" for vn, v in values if v is not None)
            print(f"  {name:16} {which:11}: {cells}   ({on.sum():,} on paint, {off.sum():,} road)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["build", "check"])
    ap.add_argument("uuids", nargs="*")
    ap.add_argument("--lane-category-id", type=int, default=40, help="category id of lane_line (40 in the LTD taxonomy)")
    a = ap.parse_args()
    uuids = a.uuids or sorted(p.name for p in (DATA / "training_pcd").iterdir() if p.is_dir())
    for u in uuids:
        build(u) if a.command == "build" else check(u, a.lane_category_id)


if __name__ == "__main__":
    main()
