#!/usr/bin/env python3
"""Tag every point of a combined road map as lane paint, not lane paint, or ignore, from the verified lane lines.

Input (git-ignored, under data/):
  data/training_maps/<uuid>/map_3cm.npz      from scripts/build_road_maps.py
  data/training_labels/<uuid>/label.json     verified ground-truth label (all tracks are static, so frame 0 holds them)

Rules (horizontal distance d to the nearest lane-line centreline; dz = height above that line):
  1   lane paint      d < POS_M and |dz| < DZ_M, inside the labelled area, nearest line not estimated
  0   not lane paint  inside the labelled area and d > IGNORE_M
  255 ignore          outside the labelled area (ground_return_label_zone: the labeller's zone, so unlabelled lines
                      beyond it are not negatives); inside a no_label_zone box (whole column); the uncertain
                      POS_M..IGNORE_M band at the paint edge; within IGNORE_M of a line but |dz| >= DZ_M (in
                      01c58e7d some lines sit ~0.5 m above the map surface, so the paint below must not become a
                      negative); within IGNORE_M of a line with lane_line_estimation = yes (the labeller inferred it:
                      such lines have a median of 3 map points per metre against 48-179 for observed ones)

Output, rows aligned with the map: data/training_maps/<uuid>/lane_tags_3cm.npz
  label (uint8), lane_dist (float16, metres, capped at 2), lane_line (int16 index into lines, -1 if none within
  IGNORE_M), lines (JSON: track id, attributes, length, points tagged, mean reflectance rank per line)

Usage: python scripts/tag_lane_points.py [uuid ...]     (default: every sample with a map)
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
POS_M = 0.08        # paint half-width: lane lines are about 10-15 cm wide
IGNORE_M = 0.20     # up to here the edge is uncertain (line width, label accuracy)
DZ_M = 0.25         # points further above/below the line are not on the road surface
CELL_M = 1.0        # bucket size for the neighbour search
PIECE_M = 2.0       # long segments are split so their search boxes stay tight
DIST_CAP = 2.0
CAT = {"lane_line": 40, "no_label_zone": 18, "ground_return_label_zone": 35}   # ids in the LTD taxonomy


def in_polygon(P, poly):
    """Even-odd test of points P (n, >=2) against a polygon (m, >=2), in the horizontal plane."""
    poly = np.asarray(poly, float)[:, :2]
    inside = np.zeros(len(P), bool)
    lo, hi = poly.min(0), poly.max(0)
    cand = np.flatnonzero((P[:, 0] >= lo[0]) & (P[:, 0] <= hi[0]) & (P[:, 1] >= lo[1]) & (P[:, 1] <= hi[1]))
    x, y = P[cand, 0], P[cand, 1]
    hit = np.zeros(len(cand), bool)
    for (x1, y1), (x2, y2) in zip(poly, np.roll(poly, -1, 0)):
        if y1 == y2:
            continue
        crosses = (y1 > y) != (y2 > y)
        hit ^= crosses & (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1)
    inside[cand] = hit
    return inside


def in_box_column(P, ann):
    """Points whose horizontal position lies inside a cuboid's footprint (any height)."""
    pos, dim = ann["position"], ann["dimensions"]
    if "rotation" in ann:
        R = quat_to_matrix([ann["rotation"][k] for k in ("qx", "qy", "qz", "qw")])
        heading = np.arctan2(R[1, 0], R[0, 0])
    else:
        heading = float(ann.get("yaw", 0.0))
    c, s = np.cos(heading), np.sin(heading)
    dx, dy = P[:, 0] - pos["x"], P[:, 1] - pos["y"]
    u, v = c * dx + s * dy, -s * dx + c * dy
    return (np.abs(u) <= dim["x"] / 2) & (np.abs(v) <= dim["y"] / 2)


def nearest_line(P, lines):
    """Horizontal distance, height difference and line index of the nearest lane-line piece within IGNORE_M."""
    A, B, owner = [], [], []
    for j, pts in enumerate(lines):
        for a, b in zip(pts[:-1], pts[1:]):
            n = max(1, int(np.ceil(np.hypot(*(b - a)[:2]) / PIECE_M)))
            t = np.linspace(0, 1, n + 1)[:, None]
            q = a + t * (b - a)
            A.append(q[:-1]); B.append(q[1:]); owner += [j] * n
    A, B, owner = np.concatenate(A), np.concatenate(B), np.asarray(owner)
    base = np.floor(P[:, :2].min(0)) - 1
    cell = np.floor((P[:, :2] - base) / CELL_M).astype(np.int64)
    M = int(cell[:, 1].max()) + 2
    key = cell[:, 0] * M + cell[:, 1]
    order = np.argsort(key, kind="stable")
    skey = key[order]
    best = np.full(len(P), np.inf); dz = np.zeros(len(P)); idx = np.full(len(P), -1, np.int16)
    for a, b, j in zip(A, B, owner):
        lo = np.floor((np.minimum(a, b)[:2] - IGNORE_M - base) / CELL_M).astype(int)
        hi = np.floor((np.maximum(a, b)[:2] + IGNORE_M - base) / CELL_M).astype(int)
        parts = []
        for cx in range(lo[0], hi[0] + 1):
            s = np.searchsorted(skey, cx * M + lo[1], "left")
            e = np.searchsorted(skey, cx * M + hi[1], "right")
            if e > s:
                parts.append(order[s:e])
        if not parts:
            continue
        c = np.concatenate(parts)
        ab = (b - a)[:2]
        L = ab @ ab
        t = np.clip(((P[c, :2] - a[:2]) @ ab) / L, 0, 1) if L > 0 else np.zeros(len(c))
        foot = a + t[:, None] * (b - a)
        d = np.hypot(P[c, 0] - foot[:, 0], P[c, 1] - foot[:, 1])
        m = d < best[c]
        best[c[m]], dz[c[m]], idx[c[m]] = d[m], (P[c, 2] - foot[:, 2])[m], j
    idx[best > IGNORE_M] = -1
    return best, dz, idx


def auc(pos, neg):
    v = np.concatenate([pos, neg]).astype(np.float64)
    ranks = np.argsort(np.argsort(v, kind="stable"), kind="stable") + 1.0
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def tag(uuid, voxel_cm=3):
    t0 = time.time()
    lab = json.loads((DATA / "training_labels" / uuid / "label.json").read_text(encoding="utf-8"))
    anns = lab["attributes"]["frames"][0]["annotations"]
    lane = [a for a in anns if a["category_id"] == CAT["lane_line"] and a.get("type") == "polyline"]
    zones = [a for a in anns if a["category_id"] == CAT["ground_return_label_zone"] and a.get("type") == "polygon"]
    nolabel = [a for a in anns if a["category_id"] == CAT["no_label_zone"] and a.get("type") == "cuboid"]
    if not zones:
        raise SystemExit(f"{uuid}: no ground_return_label_zone polygon, so the labelled area is unknown")
    map_path = DATA / "training_maps" / uuid / f"map_{voxel_cm}cm.npz"
    with np.load(map_path) as z:
        P = z["xyz"].astype(np.float64)
        rank = z["reflectance_rank"]
    in_zone = np.zeros(len(P), bool)
    for zn in zones:
        in_zone |= in_polygon(P, zn["points"])
    blocked = np.zeros(len(P), bool)
    for nb in nolabel:
        blocked |= in_box_column(P, nb)
    pts = [np.asarray(a["points"], float) for a in lane]
    d, dz, idx = nearest_line(P, pts)

    label = np.full(len(P), 255, np.uint8)
    valid = in_zone & ~blocked
    estimated = np.array([a.get("attributes", {}).get("lane_line_estimation") == "yes" for a in lane] + [False])
    observed = ~estimated[idx]                     # idx -1 (no line within IGNORE_M) maps to the trailing False
    label[valid & (d < POS_M) & (np.abs(dz) < DZ_M) & observed] = 1
    label[valid & (d > IGNORE_M)] = 0

    lines = []
    for j, (a, p) in enumerate(zip(lane, pts)):
        m = (idx == j) & (label == 1)
        length = float(np.hypot(*np.diff(p[:, :2], axis=0).T).sum())
        lines.append({"index": j, "track_id": a.get("track_id", a["id"]), "attributes": a.get("attributes", {}),
                      "used_as_paint": not bool(estimated[j]),
                      "length_m": round(length, 2), "paint_points": int(m.sum()),
                      "paint_points_per_m": round(m.sum() / length, 1) if length else None,
                      "mean_reflectance_rank": round(float(rank[m].mean()), 3) if m.any() else None})
    out = DATA / "training_maps" / uuid / f"lane_tags_{voxel_cm}cm.npz"
    np.savez_compressed(out, label=label, lane_dist=np.minimum(d, DIST_CAP).astype(np.float16), lane_line=idx,
                        lines=json.dumps(lines), params=json.dumps(
                            {"pos_m": POS_M, "ignore_m": IGNORE_M, "dz_m": DZ_M, "map": map_path.name,
                             "categories": CAT, "rows": int(len(P))}))

    n1, n0, ni = (label == 1).sum(), (label == 0).sum(), (label == 255).sum()
    near_road = (label == 0) & (d > 0.4) & (d < 1.5) & (np.abs(dz) < DZ_M)
    sep = auc(rank[label == 1], rank[near_road]) if n1 and near_road.any() else float("nan")
    sparse = [ln for ln in lines if (ln["paint_points_per_m"] or 0) < 20
              and ln["attributes"].get("lane_line_estimation") != "yes"]
    print(f"{uuid[:8]}: {len(P) / 1e6:.2f} M map points -> paint {n1:,} ({n1 / len(P):.2%}) | not paint {n0:,} | "
          f"ignored {ni:,} (outside labelled area {(~in_zone).sum():,}, no-label boxes {(in_zone & blocked).sum():,}) | "
          f"{len(lane)} lane lines ({int(estimated.sum())} estimated, not used as paint), {len(nolabel)} no-label boxes | paint-vs-road AUC (reflectance rank) {sep:.3f} | "
          f"{out.stat().st_size / 1e6:.0f} MB | {time.time() - t0:.0f} s")
    if sparse:
        print(f"  observed lines with under 20 paint points per metre (occluded, or label above/below the surface?):")
        for ln in sparse:
            at = ln["attributes"]
            print(f"    track {ln['track_id']}: {ln['length_m']:.1f} m, {ln['paint_points_per_m']} pts/m, "
                  f"fill {at.get('lane_line_fill')}, colour {at.get('lane_line_color')}, estimated {at.get('lane_line_estimation')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("uuids", nargs="*")
    a = ap.parse_args()
    uuids = a.uuids or sorted(p.name for p in (DATA / "training_maps").iterdir() if (p / "map_3cm.npz").exists())
    for u in uuids:
        tag(u)


if __name__ == "__main__":
    main()
