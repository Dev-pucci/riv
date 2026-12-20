#!/usr/bin/env python3
"""QA checks for lane annotations: compare a label with the LiDAR evidence and with its own internal rules.

Every finding carries one of the dataset's issue tags, the track(s) involved, a world position and the evidence.

Evidence checks (need the road map and the held-out paint probabilities of scripts/train_lane_paint.py):
  Geometry Error            lane line at the wrong height above the road, or beside the paint it should sit on
  False Positive Object     observed lane line with (almost) no paint under it where the LiDAR saw the road
  False Negative Object     a predicted lane line (data/prelabels) with no labelled line, other marking or edge nearby
  Incorrect Attribute Value lane_line_fill contradicted by the paint pattern (solid vs dashed); yellow paint
                            labelled another colour, where a photo shows it (scripts/camera_colour.py)
  Geometry Error            also: curbs, edges, barriers, stop lines, crosswalks, arrows, medians, road segments and
                            lane centres at the wrong height; sign or light box with no LiDAR points in it
Rule checks (label only):
  Missing Link              one direction of a link pair missing; lane centre without a left or right boundary; lane
                            line beside a lane centre but not linked to it, or linked to no lane centre at all
  Incorrect Attribute Value attribute missing that every verified object of that kind has; traffic-light bulbs that
                            contradict each other
  False Positive Object     the same line drawn twice
  Extraneous Link           boundary linked to a lane centre it does not run beside
  Incorrect Link Attribute  the two directions disagree; lane_line_side contradicts the geometry; lane_line_passable
                            contradicts the line's fill
Photo checks (need scripts/photo_map.py and scripts/photo_objects.py; thresholds in scripts/photo_lines.py):
  Incorrect Attribute Value solid/dashed, short/ordinary dashes, colour (yellow / white / black-and-white "other") and
                            part of a solid line that is dashed or unpainted, from the top-down photo picture
  False Negative Object     sign or traffic light the detector found in 2+ photos with no labelled box near it
  Incorrect Attribute Value traffic-light bulbs left without a state in a visible frame; a lone labelled frame
  False Positive Object     the same sign or light box drawn twice
Not covered: Incorrect Class, sign type and wording, traffic-light colours against the photos, anything neither the
LiDAR nor the photos could see (for example lanes hidden by traffic).

Usage
  python scripts/qa_checks.py calibrate              measurements on the verified labels (how well each rule holds)
  python scripts/qa_checks.py run [uuid ...]         findings on the verified labels -> data/qa/<uuid>/findings.json
  python scripts/qa_checks.py inject [uuid ...]      plant known errors in copies of the verified labels and report
                                                     the share each check catches -> data/qa/<uuid>/injection.json
  python scripts/qa_checks.py inject-report          add those up -> data/qa/injection_report.json
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_road_maps import DATA  # noqa: E402
from camera_colour import line_key, measure  # noqa: E402
import photo_lines  # noqa: E402
from tag_lane_points import in_polygon  # noqa: E402
from train_lane_paint import ground_height  # noqa: E402

LANE, VLC, ZONE = 40, 44, 35
BOUNDARY = {40: "lane_line", 37: "road_edge", 38: "curb", 39: "barrier"}
OTHER_PAINT = {22: "crosswalk", 24: "painted_median", 29: "arrow_marking", 30: "lane_type_marking", 41: "stop_limit_line"}
SOLID = ("solid", "double_solid")
SAMPLE = 0.25          # metres between line samples
CELL = 0.1             # evidence grid
PAINT_P = 0.5
MIN_RUN = 20           # measurable samples (5 m) for geometry findings
HEIGHT_M = 0.20
OFFSET_M = 0.15
NO_PAINT_SHARE = {"solid": 0.10, "dashed": 0.05}   # verified medians: solid 0.71, dashed 0.28
MIN_OBSERVED = 40      # observable samples (10 m) before judging paint presence or fill
MISSING_MIN = 32       # predicted-line samples (8 m) far from anything labelled
MISSING_CLEAR = 0.6    # metres
# From the review of the first 90 findings (data/qa/review_results_ai.json):
CENTRE_CLEAR = 1.35    # metres; predicted lines on labelled lane lines ran 1.5 m or more from a lane centre, while arrows,
                       # concrete seams and vehicle returns ran down the middle of a lane
OFF_ROAD_M = 1.0       # predicted line this far above/below the nearest lane centre is not on the road surface
SHIFTED_SHARE = 0.5    # an offset counts when most of the measured line has it or the line itself has no paint under it...
SHIFTED_SPREAD = 0.08  # ...and the offset is steady: median deviation in metres (vehicle returns scatter)
EDGE_PAINT_M = 0.25    # paint this close to a labelled curb, edge or barrier belongs to that object
NEAR_PATH_M = 7.0      # this close to the car's path the LiDAR showed paint on every verified line
VISIBLE_SHARE = 0.10   # farther out, the next labelled line outward must show this much paint, else the view is blocked
FAN_M = 0.5            # lane centres sharing an end point within this distance split or merge
# Measured on the verified labels, 2026-12-20:
SURFACE_M = {22: 0.25, 24: 0.25, 29: 0.25, 30: 0.25, 37: 0.25, 38: 0.25, 39: 0.25, 41: 0.25, 44: 0.25, 28: 0.40}
CURB_TOP_M = 0.40      # a curb, edge or barrier labelled at its base can sit this far below the top the LiDAR sees
BESIDE_M = (1.2, 2.6)  # a lane line steadily this far from a lane centre bounds it (verified: linked in every case)
BESIDE_LEN_M = 5.0
# Solid or dashed, by how much of the paint lies in long unbroken stretches (verified: solid lines 0.46 or more in
# stretches of 6 m up, apart from the mislabelled e49bde56 line 85 and three barely seen; dashed mostly 0.4 or less)
DASHED_LOOK = 0.30     # less than this share of the paint in stretches of 6 m or more
SOLID_LOOK = 0.50      # more than this share in stretches of 10 m or more
SOLID_RUN_M = 12.0     # and one stretch at least this long
LOCAL_RUN = 32         # samples (8 m) of steady offset with no paint under the line
LOCAL_SPREAD = 0.03
YELLOW, COLOUR_N = 0.08, 15   # camera yellowness; photo samples needed
BOX_REACH_M = 50.0     # every verified sign or light this close to the car's path held 280 or more map points
BOX_MIN_POINTS = 50
BOXES = {1: "traffic_light", 7: "person_light", 14: "traffic_sign", 15: "reflector_sign", 17: "traffic_sign_other"}
SAME_LINE_M = 0.15
SEEN_IN_PHOTOS = 2     # detector finds of one object in at least this many photos
PHOTO_LABEL_M = 0.2    # a find this close to the edge of a labelled sign or light box is that box: finds on labelled
                       # boxes sat 0-0.04 m from them; a speed-limit plate above a labelled turn sign, 0.33 m
NOT_LABELLED = ("street name",)   # no street-name sign is labelled in the 4 verified tasks
STEADY_SHARE = 0.6     # found again, at the same 3D spot, in this share of the photos that show the spot (billboards
                       # and things seen through traffic scored 0.4 or less on the 4 verified tasks, signs 0.67-1.0)
ONE_SIGN_M = 3.0       # finds this close together (panels of one gantry) make one finding
SAME_BOX_M = 0.30      # sign or light boxes of one kind this close, facing the same way, are one object drawn twice
NEEDED = {22: ["crosswalk_surface", "crosswalk_estimation"], 23: ["intersection_type"],
          24: ["painted_median_color", "painted_median_estimation"], 29: ["arrow_marking_direction", "arrow_marking_color"],
          30: ["lane_marking_type"], 37: ["ped_crossing", "estimation", "driveway"], 38: ["ped_crossing", "estimation"],
          39: ["ped_crossing", "estimation", "barrier_type"],
          40: ["lane_line_fill", "lane_line_color", "lane_line_botts_dot", "lane_line_estimation"],
          41: ["stop_limit_yield", "stop_limit_estimation", "stop_limit_fill"],
          44: ["vlc_dot", "vlc_conditional_type", "temporary", "estimation"], 1: ["num_bulbs", "traffic_light_temporary"],
          7: ["traffic_light_temporary"], 14: ["traffic_sign_temporary", "traffic_sign_type"],
          15: ["traffic_sign_temporary", "traffic_sign_type"], 17: ["traffic_sign_temporary", "traffic_sign_type"]}
OUT = DATA / "qa"


def log(*a):
    print(*a, flush=True)


def sample_line(points):
    p = np.asarray(points, float)
    S, T = [], []
    for a, b in zip(p[:-1], p[1:]):
        L = np.hypot(*(b - a)[:2])
        if L < 1e-6:
            continue
        n = max(1, int(np.ceil(L / SAMPLE)))
        S.append(a + np.linspace(0, 1, n, endpoint=False)[:, None] * (b - a))
        T.append(np.repeat([(b - a)[:2] / L], n, 0))
    if not S:
        return np.empty((0, 3)), np.empty((0, 2))
    return np.vstack(S), np.vstack(T)


def runs(mask, min_len):
    """(start, end) of runs of True at least min_len long."""
    m = np.r_[False, mask, False].astype(np.int8)
    d = np.diff(m)
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return [(a, b) for a, b in zip(st, en) if b - a >= min_len]


class Evidence:
    """What the LiDAR saw, on a 10 cm grid: ground height, paint probability, and the strong paint points."""

    def __init__(self, uuid):
        t0 = time.time()
        sample = json.loads((DATA / "training_labels" / uuid / "sample.json").read_text(encoding="utf-8"))
        ego = [f["ego_pose"]["position"] for f in sample["attributes"]["frames"]]
        self.path_tree = cKDTree([[e["x"], e["y"]] for e in ego])
        pl = json.loads((DATA / "prelabels" / uuid / "lane_lines.json").read_text(encoding="utf-8"))
        self.predicted = [l["points"] for l in pl["lines"]]
        self.cache = {}
        self.uuid, self.memo, self.colours, self._xyz = uuid, {}, None, None
        # the grid takes most of a minute to build, so keep it until the map or the predictions change
        src = [DATA / "training_maps" / uuid / n for n in ("map_3cm.npz", "lane_pred_3cm.npz")]
        stamp = json.dumps([[p.stat().st_size, p.stat().st_mtime_ns] for p in src] + [CELL, PAINT_P])
        store = OUT / uuid / "evidence.npz"
        if store.exists():
            with np.load(store) as z:
                if str(z["stamp"]) == stamp:
                    for k in ("base", "ukeys", "gz", "pmax", "paint"):
                        setattr(self, k, z[k])
                    self.paint_tree = cKDTree(self.paint[:, :2])
                    log(f"  evidence {uuid[:8]}: from cache, {time.time() - t0:.0f} s")
                    return
        with np.load(DATA / "training_maps" / uuid / "map_3cm.npz") as z:
            xyz = z["xyz"].astype(np.float64)
        with np.load(DATA / "training_maps" / uuid / "lane_pred_3cm.npz") as z:
            prob = z["prob"].astype(np.float32)
        g = np.abs(ground_height(xyz)) < 0.15
        P, pr = xyz[g], prob[g]
        del xyz, prob
        self.base = P[:, :2].min(0) - 1
        k = self._keys(P)
        self.ukeys, inv = np.unique(k, return_inverse=True)
        inv = inv.ravel()
        cnt = np.bincount(inv)
        self.gz = np.bincount(inv, P[:, 2]) / cnt
        self.pmax = np.full(len(self.ukeys), 0, np.float32)
        np.maximum.at(self.pmax, inv, pr)
        strong = pr >= PAINT_P
        self.paint = P[strong]
        self.paint_tree = cKDTree(self.paint[:, :2])
        store.parent.mkdir(parents=True, exist_ok=True)
        np.savez(store, stamp=stamp, base=self.base, ukeys=self.ukeys, gz=self.gz, pmax=self.pmax, paint=self.paint)
        log(f"  evidence {uuid[:8]}: {len(P) / 1e6:.1f} M ground points, {strong.sum():,} strong paint, {time.time() - t0:.0f} s")

    def _keys(self, P):
        c = np.floor((P[:, :2] - self.base) / CELL).astype(np.int64)
        return c[:, 0] * (1 << 24) + c[:, 1]

    def lookup(self, S):
        """Per sample: observed (ground seen in the 3x3 cells), ground height, max paint probability."""
        k = self._keys(S)
        gz = np.full((len(S), 9), np.nan); pm = np.zeros((len(S), 9), np.float32)
        for j, (dx, dy) in enumerate([(0, 0)] + [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)]):
            q = k + dx * (1 << 24) + dy
            i = np.clip(np.searchsorted(self.ukeys, q), 0, len(self.ukeys) - 1)
            ok = self.ukeys[i] == q
            gz[ok, j] = self.gz[i[ok]]; pm[ok, j] = self.pmax[i[ok]]
        obs = np.isfinite(gz).any(1)
        z = np.where(np.isfinite(gz[:, 0]), gz[:, 0], np.nanmean(np.where(obs[:, None], gz, 0), 1))
        z[~obs] = np.nan
        return obs, z, pm.max(1)

    def offsets(self, S, T):
        """Signed sideways offset (left positive) of the paint stripe nearest each sample, nan if too little paint.
        Anchored on the paint closest to the line, so a second stripe alongside (double lines) does not pull it."""
        out = np.full(len(S), np.nan)
        nb = self.paint_tree.query_ball_point(S[:, :2], 0.45)
        for i, idx in enumerate(nb):
            if len(idx) < 5:
                continue
            d = self.paint[idx, :2] - S[i, :2]
            side = (d @ np.array([-T[i, 1], T[i, 0]]))[np.abs(d @ T[i]) < 0.3]
            if len(side) < 5:
                continue
            anchor = side[np.argsort(np.abs(side))[max(0, len(side) // 10)]]
            near = side[np.abs(side - anchor) < 0.08]
            if len(near) >= 5:
                out[i] = np.median(near)
        return out

    def presence(self, S):
        """Strong paint within 10 cm of each sample (at least 2 points)."""
        return self.paint_tree.query_ball_point(S[:, :2], 0.10, return_length=True) >= 2

    def surface(self, points, zone):
        """(median height above the road, share of it more than HEIGHT_M off, where, near-worst height), or None if unseen."""
        key = ("surface", np.asarray(points, float).tobytes())
        if key not in self.memo:
            S = sample_line(points)[0]
            r = None
            if len(S):
                obs, gz, _ = self.lookup(S)
                obs &= in_polygon(S, zone)
                if obs.sum() >= 8:
                    dz = S[obs, 2] - gz[obs]
                    r = (float(np.median(dz)), float(np.mean(np.abs(dz) > HEIGHT_M)), S[obs][len(dz) // 2],
                         float(np.sign(np.median(dz)) * np.percentile(np.abs(dz), 95)))
            self.memo[key] = r
        return self.memo[key]

    def box_points(self, a):
        """Map points inside a cuboid."""
        p, d = (np.array([a[k][c] for c in "xyz"], float) for k in ("position", "dimensions"))
        key = (*p, *d, a["yaw"])
        if key not in self.memo:
            if self._xyz is None:
                with np.load(DATA / "training_maps" / self.uuid / "map_3cm.npz") as z:
                    X = z["xyz"].astype(np.float32)
                self._xyz = X[np.argsort(X[:, 0])]
            i, j = np.searchsorted(self._xyz[:, 0], [p[0] - np.hypot(*d[:2]) / 2, p[0] + np.hypot(*d[:2]) / 2])
            q = self._xyz[i:j] - p
            c, s = np.cos(a["yaw"]), np.sin(a["yaw"])
            self.memo[key] = int(((np.abs(c * q[:, 0] + s * q[:, 1]) < d[0] / 2) & (np.abs(c * q[:, 1] - s * q[:, 0]) < d[1] / 2)
                                  & (np.abs(q[:, 2]) < d[2] / 2)).sum())
        return self.memo[key]

    def line(self, points, zone):
        key = np.asarray(points, float).tobytes() + np.asarray(zone, float).tobytes()[:64]
        if key not in self.cache:
            S, T = sample_line(points)
            inz = in_polygon(S, zone) if len(S) else np.zeros(0, bool)
            obs, gz, pm = self.lookup(S) if len(S) else (np.zeros(0, bool),) * 3
            off = self.offsets(S, T) if len(S) else np.zeros(0)
            self.cache[key] = dict(S=S, T=T, inz=inz, obs=obs & inz, dz=S[:, 2] - gz if len(S) else np.zeros(0),
                                   paint=self.presence(S) if len(S) else np.zeros(0, bool), off=off)
        return self.cache[key]


# ---------------------------------------------------------------- label helpers

def load_label(uuid):
    return json.loads((DATA / "training_labels" / uuid / "label.json").read_text(encoding="utf-8"))


def anns_of(label):
    return label["attributes"]["frames"][0]["annotations"]


def tid(a):
    return a.get("track_id", a["id"])


def fill_class(a):
    f = a.get("attributes", {}).get("lane_line_fill")
    return "solid" if f in SOLID else "dashed" if f else None


_SIDES = {}


def side_of(boundary_pts, centre_pts):
    key = np.asarray(boundary_pts, float).tobytes(), np.asarray(centre_pts, float).tobytes()
    if key not in _SIDES:
        _SIDES[key] = _side_of(boundary_pts, centre_pts)
    return _SIDES[key]


def _side_of(boundary_pts, centre_pts):
    """Median signed distance of a boundary from a lane centre (left positive), and the share of the boundary's
    samples that lie beside the centre (projection inside the centre's extent)."""
    B, _ = sample_line(boundary_pts)
    C = np.asarray(centre_pts, float)
    if len(B) == 0 or len(C) < 2:
        return np.nan, 0.0
    best = np.full(len(B), np.inf); sd = np.zeros(len(B)); inside = np.zeros(len(B), bool)
    for a, b in zip(C[:-1, :2], C[1:, :2]):
        ab = b - a; L2 = ab @ ab
        if L2 == 0:
            continue
        t = ((B[:, :2] - a) @ ab) / L2
        tc = np.clip(t, 0, 1)
        foot = a + tc[:, None] * ab
        d = np.hypot(*(B[:, :2] - foot).T)
        m = d < best
        best[m] = d[m]
        sd[m] = (ab[0] * (B[m, 1] - a[1]) - ab[1] * (B[m, 0] - a[0])) / np.sqrt(L2)
        inside[m] = (t[m] >= 0) & (t[m] <= 1)
    ok = inside & (best < 8)
    if not ok.any():
        return np.nan, 0.0
    return float(np.median(sd[ok])), float(ok.mean())


# ---------------------------------------------------------------- checks

def finding(tag, check, tracks, where, evidence, confidence):
    tracks = [int(t) for t in tracks]
    return {"issue_tag": tag, "check": check, "tracks": tracks,
            "position": [round(float(v), 2) for v in where], "evidence": evidence, "confidence": confidence}


def paint_visible(a, e, anns, zone, ev):
    """Could the LiDAR have seen paint here? Near the car's path yes; farther out only if the next labelled lane line
    outward (or inward, when this is the outermost) shows paint over the same stretch; otherwise traffic or the
    shallow angle hides it."""
    S = e["S"][e["obs"]]
    dist = ev.path_tree.query(S[:, :2])[0]
    if np.median(dist) <= NEAR_PATH_M:
        return True
    best = {}
    for b in anns:
        if b is a or b["category_id"] != LANE or b.get("type") != "polyline" or b["attributes"].get("lane_line_estimation") == "yes":
            continue
        o = ev.line(b["points"], zone)
        if o["obs"].sum() < MIN_RUN:
            continue
        Q = o["S"][o["obs"]]
        d, i = cKDTree(S[:, :2]).query(Q[:, :2], distance_upper_bound=6.0)
        m = np.isfinite(d)
        if m.sum() < MIN_RUN:
            continue
        farther = float(np.median(ev.path_tree.query(Q[m][:, :2])[0] - dist[i[m]]))
        if abs(farther) < 1.0:
            continue
        side, gap = "out" if farther > 0 else "in", float(np.median(d[m]))
        if side not in best or gap < best[side][0]:
            best[side] = (gap, float(o["paint"][o["obs"]][m].mean()))
    best = best.get("out") or best.get("in")
    return best is not None and best[1] >= VISIBLE_SHARE


def evidence_checks(label, ev):
    anns = anns_of(label)
    zone = next(a["points"] for a in anns if a["category_id"] == ZONE)
    edges = [sample_line(a["points"])[0] for a in anns if a["category_id"] in (37, 38, 39) and a.get("type") == "polyline"]
    edge_tree = cKDTree(np.vstack(edges)[:, :2]) if edges else None
    out = []
    for a in anns:
        if a["category_id"] != LANE or a.get("type") != "polyline":
            continue
        e = ev.line(a["points"], zone)
        S, obs = e["S"], e["obs"]
        if not obs.any():
            continue
        estimated = a.get("attributes", {}).get("lane_line_estimation") == "yes"
        # height above the road surface (any line, estimated or not: the road is there either way)
        bad = obs & (np.abs(e["dz"]) > HEIGHT_M)
        rr = runs(bad[obs], MIN_RUN)
        if rr:
            idx = np.concatenate([np.flatnonzero(obs)[s:t] for s, t in rr])
            dz = float(np.median(e["dz"][idx]))
            out.append(finding("Geometry Error", "height", [tid(a)], S[idx[len(idx) // 2]],
                               {"line_above_road_m": round(dz, 2), "length_m": round(len(idx) * SAMPLE, 1),
                                "stretches": len(rr)}, "high" if abs(dz) > 0.35 else "medium"))
        if estimated:
            continue
        # sideways offset from the paint
        has = np.isfinite(e["off"]) & obs
        bad = has & (np.abs(np.nan_to_num(e["off"])) > OFFSET_M)
        off_paint = e["paint"][obs].mean() < NO_PAINT_SHARE[fill_class(a) or "dashed"]
        rr = runs(bad[has], MIN_RUN) if off_paint or bad.sum() > SHIFTED_SHARE * has.sum() else []
        if rr:
            idx = np.concatenate([np.flatnonzero(has)[s:t] for s, t in rr])
            off = float(np.median(e["off"][idx]))
            T = e["T"][idx]
            at = S[idx, :2] + e["off"][idx, None] * np.stack([-T[:, 1], T[:, 0]], 1)     # where the paint is
            on_edge = edge_tree is not None and np.median(edge_tree.query(at)[0]) < EDGE_PAINT_M
            steady = np.median(np.abs(e["off"][bad] - np.median(e["off"][bad]))) <= SHIFTED_SPREAD
        if rr and steady and not on_edge:
            out.append(finding("Geometry Error", "offset_from_paint", [tid(a)], S[idx[len(idx) // 2]],
                               {"paint_is_left_of_line_m": round(off, 2), "length_m": round(len(idx) * SAMPLE, 1),
                                "stretches": len(rr)}, "high" if abs(off) > 0.25 else "medium"))
        else:
            # part of the line steadily beside the paint, with none under it
            part = has & (np.abs(np.nan_to_num(e["off"])) > OFFSET_M) & ~e["paint"]
            for s, t in runs(part[has], LOCAL_RUN):
                idx = np.flatnonzero(has)[s:t]
                off, T = float(np.median(e["off"][idx])), e["T"][idx]
                at = S[idx, :2] + e["off"][idx, None] * np.stack([-T[:, 1], T[:, 0]], 1)
                if np.median(np.abs(e["off"][idx] - off)) <= LOCAL_SPREAD and not (
                        edge_tree is not None and np.median(edge_tree.query(at)[0]) < EDGE_PAINT_M):
                    out.append(finding("Geometry Error", "part_offset_from_paint", [tid(a)], S[idx[len(idx) // 2]],
                                       {"paint_is_left_of_line_m": round(off, 2), "length_m": round((t - s) * SAMPLE, 1)}, "low"))
                    break
        # paint presence and pattern
        n_obs = int(obs.sum())
        if n_obs < MIN_OBSERVED:
            continue
        p = e["paint"][obs]
        share = float(p.mean())
        fc = fill_class(a) or "dashed"
        if share < NO_PAINT_SHARE[fc]:
            # paint alongside most of the line is a question of offset, not of a line that does not exist
            if has.sum() <= 0.5 * n_obs and paint_visible(a, e, anns, zone, ev):
                out.append(finding("False Positive Object", "no_paint_under_line", [tid(a)], S[np.flatnonzero(obs)[n_obs // 2]],
                                   {"paint_share": round(share, 3), "observed_length_m": round(n_obs * SAMPLE, 1),
                                    "fill": a.get("attributes", {}).get("lane_line_fill")}, "medium"))
            continue
        gaps = [b - s for s, b in runs(~p, 1)]
        # unbroken paint, ignoring holes of up to 0.5 m
        q = e["paint"].copy()
        for s, t in runs(~q, 1):
            if t - s <= 2 and s > 0 and t < len(q):
                q[s:t] = True
        stretches = [(t - s) * SAMPLE for s, t in runs(q & obs, 4)]
        longest = max(stretches, default=0)
        # solid vs dashed (verified: dashed paint share p90 0.45, solid median 0.71; traffic hiding a solid line looks
        # like dashes, so "looks dashed" is low confidence)
        long = lambda m: sum(x for x in stretches if x >= m) / max(sum(stretches), 1e-9)
        if fc == "solid" and len(stretches) >= 4 and long(6) < DASHED_LOOK and sum(g * SAMPLE >= 2.0 for g in gaps) >= 3:
            out.append(finding("Incorrect Attribute Value", "fill_looks_dashed", [tid(a)], S[np.flatnonzero(obs)[n_obs // 2]],
                               {"fill": a["attributes"].get("lane_line_fill"), "paint_share": round(share, 3),
                                "longest_paint_m": longest, "gaps_2m_or_more": sum(g * SAMPLE >= 2.0 for g in gaps)}, "medium"))
        if fc == "dashed" and long(10) > SOLID_LOOK and longest >= SOLID_RUN_M:
            out.append(finding("Incorrect Attribute Value", "fill_looks_solid", [tid(a)], S[np.flatnonzero(obs)[n_obs // 2]],
                               {"fill": a["attributes"].get("lane_line_fill"), "paint_share": round(share, 3),
                                "longest_paint_m": longest}, "medium"))
    out += missing_lines(anns, zone, ev)
    return out


def object_checks(label, ev):
    """Checks for every other object type, plus attributes and duplicates."""
    anns = anns_of(label)
    zone = next(a["points"] for a in anns if a["category_id"] == ZONE)
    out = []
    where = lambda a: a["points"][0] if a.get("points") else [a["position"][k] for k in "xyz"]
    for a in anns:
        c, at = a["category_id"], a.get("attributes") or {}
        if c in SURFACE_M and a.get("points"):
            ring = a["type"] == "polygon"
            e = ev.surface(list(a["points"]) + ([a["points"][0]] if ring else []), zone)
            if e is not None and e[1] > 0.5 and (
                    e[0] > SURFACE_M[c] or e[0] < -(CURB_TOP_M if c in (37, 38, 39) else SURFACE_M[c])):
                out.append(finding("Geometry Error", "object_height", [tid(a)], e[2],
                                   {"category_id": c, "above_road_m": round(e[0], 2), "worst_m": round(e[3], 2), "share_off": round(e[1], 2)}, "medium"))
        if c in BOXES and ev.path_tree.query([a["position"]["x"], a["position"]["y"]])[0] < BOX_REACH_M:
            n = ev.box_points(a)
            if n < BOX_MIN_POINTS:
                out.append(finding("Geometry Error", "box_without_points", [tid(a)], where(a),
                                   {"category": BOXES[c], "lidar_points_inside": n}, "high"))
        gone = [k for k in NEEDED.get(c, []) if at.get(k) in (None, "", [])]
        if gone:
            out.append(finding("Incorrect Attribute Value", "attribute_missing", [tid(a)], where(a), {"missing": gone}, "high"))
        if c == 1 and str(at.get("num_bulbs") or "").isdigit():
            odd = [f"bulb {i} is described but the light has {at['num_bulbs']}" for i in range(1, 7)
                   if i > int(at["num_bulbs"]) and at.get(f"bulb_{i}_state")]
            odd += [f"bulb {i} is on but has no {k}" for i in range(1, 7) if at.get(f"bulb_{i}_state") == "on"
                    for k in ("color", "type") if not at.get(f"bulb_{i}_{k}")]
            if odd:
                out.append(finding("Incorrect Attribute Value", "bulbs_contradict", [tid(a)], where(a), {"problems": odd}, "high"))
        if c == LANE and ev.colours is not None and at.get("lane_line_color"):
            v, n = ev.colours.get(line_key(a["points"]), [None, 0])
            # only this way round: traffic or thin paint can hide the yellow of a yellow line, but grey road is never yellow
            if n >= COLOUR_N and at["lane_line_color"] != "yellow" and v > YELLOW:
                out.append(finding("Incorrect Attribute Value", "colour_contradicts_photo", [tid(a)], where(a),
                                   {"lane_line_color": at["lane_line_color"], "yellowness": v, "photo_samples": n}, "medium"))
    boxes = [a for a in anns if a["category_id"] in BOXES]
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            if a["category_id"] != b["category_id"]:
                continue
            pa, pb = (np.array([x["position"][k] for k in "xyz"]) for x in (a, b))
            yaw = abs((a["yaw"] - b["yaw"] + np.pi) % (2 * np.pi) - np.pi)
            if np.linalg.norm(pa - pb) < SAME_BOX_M and yaw < 0.35:
                out.append(finding("False Positive Object", "box_drawn_twice", [tid(a), tid(b)], pa,
                                   {"category": BOXES[a["category_id"]], "centres_apart_m": round(float(np.linalg.norm(pa - pb)), 2),
                                    "note": "two plates stacked on one pole can also look like this"}, "medium"))
    lines = [a for a in anns if a["category_id"] in BOUNDARY and a.get("type") == "polyline"]
    for i, a in enumerate(lines):
        A = np.asarray(a["points"], float)[:, :2]
        for b in lines[i + 1:]:
            B = np.asarray(b["points"], float)[:, :2]
            if a["category_id"] != b["category_id"] or (A.min(0) > B.max(0) + 1).any() or (B.min(0) > A.max(0) + 1).any():
                continue
            S = sample_line(a["points"])[0]
            d = cKDTree(sample_line(b["points"])[0][:, :2]).query(S[:, :2])[0]
            if (d < SAME_LINE_M).sum() * SAMPLE > BESIDE_LEN_M:
                out.append(finding("False Positive Object", "drawn_twice", [tid(a), tid(b)], S[int(np.argmin(d))],
                                   {"overlap_m": round(float((d < SAME_LINE_M).sum() * SAMPLE), 1)}, "high"))
    return out


def missing_lines(anns, zone, ev):
    """Depends only on geometry, so the result is kept until a relevant object moves."""
    key = hash(tuple((a["category_id"], np.asarray(a["points"], float).tobytes()) for a in anns
                     if a["category_id"] in (LANE, 37, 38, 39, 41, VLC, 23, *OTHER_PAINT) and a.get("points")))
    if key not in ev.memo:
        ev.memo[key] = _missing_lines(anns, zone, ev)
    return list(ev.memo[key])


def _missing_lines(anns, zone, ev):
    labelled = [sample_line(a["points"])[0] for a in anns
                if a["category_id"] in (LANE, 37, 38, 39, 41) and a.get("type") == "polyline"]
    polys = [a["points"] for a in anns if a["category_id"] in OTHER_PAINT and a.get("type") == "polygon"]
    rings = [sample_line(list(p) + [p[0]])[0] for p in polys]
    pts = np.vstack([x for x in labelled + rings if len(x)])
    tree = cKDTree(pts[:, :2])
    centres = [sample_line(a["points"])[0] for a in anns if a["category_id"] == VLC and a.get("type") == "polyline"]
    centres = np.vstack(centres) if centres else None
    centre_tree = cKDTree(centres[:, :2]) if centres is not None else None
    crossings = [a["points"] for a in anns if a["category_id"] == 23 and a.get("type") == "polygon"]
    out = []
    for line in ev.predicted:
        S, _ = sample_line(line)
        if not len(S):
            continue
        free = in_polygon(S, zone) & (tree.query(S[:, :2], distance_upper_bound=MISSING_CLEAR)[0] == np.inf)
        for p in polys:
            free &= ~in_polygon(S, p)
        for s, t in runs(free, MISSING_MIN):
            if any(in_polygon(S[s:t], p).mean() > 0.5 for p in crossings):
                continue
            if centre_tree is not None:
                d, i = centre_tree.query(S[s:t, :2])
                if np.median(d) < CENTRE_CLEAR or (np.median(d) < 8 and np.median(np.abs(S[s:t, 2] - centres[i, 2])) > OFF_ROAD_M):
                    continue
            out.append(finding("False Negative Object", "paint_line_without_label", [], S[(s + t) // 2],
                               {"length_m": round((t - s) * SAMPLE, 1), "start": S[s].round(2).tolist(),
                                "end": S[t - 1].round(2).tolist()}, "medium"))
    return out


def fans_out(a, side, anns):
    """Another lane centre splits from or merges into this one on that side, so no line is painted between the two."""
    P = np.asarray(a["points"], float)[:, :2]
    for b in anns:
        if b is a or b["category_id"] != VLC:
            continue
        B = np.asarray(b["points"], float)[:, :2]
        if min(np.hypot(*(P[0] - B[0])), np.hypot(*(P[-1] - B[-1]))) > FAN_M:
            continue
        sd, beside = side_of(b["points"], a["points"])
        if np.isfinite(sd) and beside > 0.3 and abs(sd) > 0.3 and (sd > 0) == (side == "left"):
            return True
    return False


def link_checks(label):
    anns = {a["id"]: a for a in anns_of(label)}
    links = label["attributes"].get("links") or []
    out = []
    pairs = {}
    for l in links:
        pairs.setdefault((l["from_id"], l["to_id"]), l)
    for (f, t), l in pairs.items():
        back = pairs.get((t, f))
        A, B = anns.get(f), anns.get(t)
        if A is None or B is None:
            out.append(finding("Extraneous Link", "link_to_missing_object", [f, t], [0, 0, 0], {}, "high"))
            continue
        where = np.asarray(A.get("points", [[A.get("position", {}).get(k, 0) for k in "xyz"]])[0], float)
        if back is None:
            out.append(finding("Missing Link", "one_direction_only", [tid(A), tid(B)], where,
                               {"present": f"{f}->{t}", "missing": f"{t}->{f}"}, "high"))
        elif f < t and (back.get("attributes") or {}) != (l.get("attributes") or {}):
            out.append(finding("Incorrect Link Attribute", "directions_disagree", [tid(A), tid(B)], where,
                               {"forward": l.get("attributes"), "backward": back.get("attributes")}, "high"))
    ends = {}
    for f, t in pairs:
        ends.setdefault(f, set()).add(t)
    # boundary <-> lane centre: side, passable, beside-ness; lane centres need both sides
    sides = {}
    for (f, t), l in pairs.items():
        A, B = anns.get(f), anns.get(t)
        if not A or not B or A["category_id"] != VLC or B["category_id"] not in BOUNDARY:
            continue
        at = l.get("attributes") or {}
        sd, beside = side_of(B["points"], A["points"])
        if beside < 0.2 or not np.isfinite(sd) or abs(sd) > 6:
            out.append(finding("Extraneous Link", "boundary_not_beside_centre", [tid(A), tid(B)], B["points"][0],
                               {"share_beside": round(beside, 2), "distance_m": None if not np.isfinite(sd) else round(abs(sd), 2)},
                               "high" if beside == 0 else "medium"))
            continue
        geo = "left" if sd > 0 else "right"
        sides.setdefault(f, set()).add(at.get("lane_line_side") or geo)
        if at.get("lane_line_side") and at["lane_line_side"] != geo:
            out.append(finding("Incorrect Link Attribute", "side_contradicts_geometry", [tid(A), tid(B)], B["points"][0],
                               {"lane_line_side": at["lane_line_side"], "geometry_says": geo,
                                "distance_m": round(abs(sd), 2)}, "high"))
        if B["category_id"] == LANE and at.get("lane_line_passable") and fill_class(B):
            expect = "no" if fill_class(B) == "solid" else "yes"
            if at["lane_line_passable"] != expect:
                out.append(finding("Incorrect Link Attribute", "passable_contradicts_fill", [tid(A), tid(B)], B["points"][0],
                                   {"lane_line_passable": at["lane_line_passable"],
                                    "fill": B["attributes"].get("lane_line_fill")}, "medium"))
    # a lane line running steadily beside a lane centre bounds it; every lane line belongs to some lane centre
    centres = [a for a in anns.values() if a["category_id"] == VLC]
    zone = next((a["points"] for a in anns.values() if a["category_id"] == ZONE), None)
    linked_vlc = {f for f, t in pairs if anns.get(t, {}).get("category_id") == VLC}
    for b in anns.values():
        if b["category_id"] != LANE or b.get("type") != "polyline":
            continue
        if b["id"] not in linked_vlc:
            out.append(finding("Missing Link", "lane_line_without_centre", [tid(b)], b["points"][0], {}, "high"))
            continue
        n = len(sample_line(b["points"])[0]) * SAMPLE
        for a in centres:
            if (a["id"], b["id"]) in pairs or any(anns.get(t, {}).get("category_id") == 23 for t in ends.get(a["id"], ())):
                continue
            sd, beside = side_of(b["points"], a["points"])
            if not (np.isfinite(sd) and BESIDE_M[0] < abs(sd) < BESIDE_M[1] and beside * n > BESIDE_LEN_M):
                continue
            ds = cKDTree(sample_line(a["points"])[0][:, :2]).query(sample_line(b["points"])[0][:, :2])[0]
            ds = np.sort(ds)[:max(1, int(beside * len(ds)))]
            if np.ptp(np.percentile(ds, [10, 90])) < 1.0 and (zone is None or in_polygon(np.asarray(a["points"], float), zone).mean() > 0.5):
                out.append(finding("Missing Link", "line_beside_centre_not_linked", [tid(a), tid(b)], a["points"][len(a["points"]) // 2],
                                   {"side": "left" if sd > 0 else "right", "distance_m": round(abs(sd), 2)}, "high"))
    # lane centres need a boundary on each side, except connectors linked to an intersection (verified: 20 of 20
    # such connectors have fewer than two; 77 of 93 other centres have both)
    in_intersection = {f for (f, t) in pairs if anns.get(t, {}).get("category_id") == 23}
    for i, a in anns.items():
        if a["category_id"] == VLC and i not in in_intersection and (
                zone is None or in_polygon(np.asarray(a["points"], float), zone).mean() > 0.5):
            s = sides.get(i, set())
            for need in ("left", "right"):
                if need not in s and not fans_out(a, need, anns.values()):
                    out.append(finding("Missing Link", f"centre_without_{need}_boundary", [tid(a)], a["points"][len(a["points"]) // 2],
                                       {"sides_linked": sorted(s)}, "low"))
    return out


def run_checks(label, ev):
    if ev.colours is None and (DATA / "training_images" / ev.uuid).exists():
        zone = next(a["points"] for a in anns_of(label) if a["category_id"] == ZONE)
        ev.colours = measure(ev.uuid, [a["points"] for a in anns_of(label) if a["category_id"] == LANE], ev, zone)
    out = evidence_checks(label, ev) + object_checks(label, ev) + link_checks(label) + frame_checks(label) + photo_object_checks(label, ev) + light_photo_checks(label, ev)
    if getattr(ev, "photo", None) is None and (OUT / ev.uuid / "photo_map.npz").exists():
        ev.photo = photo_lines.PhotoMap(ev.uuid)
    if getattr(ev, "photo", None) is not None:
        zone = next(a["points"] for a in anns_of(label) if a["category_id"] == ZONE)
        have = {finding_key(f): f for f in out}
        for f in photo_lines.photo_findings(anns_of(label), ev.photo, ev, zone, finding, tid, fill_class):
            k = finding_key(f)
            if k in have:                                  # the LiDAR said so too
                have[k]["evidence"]["photos_agree"] = True
                have[k]["confidence"] = "high"
            else:
                f["evidence"]["seen_in"] = "photos"
                have[k] = f
                out.append(f)
    return out


def box_gap(c, anns):
    """Distance from a point to the nearest labelled sign or light box (0 inside it)."""
    best = np.inf
    for a in anns:
        if a["category_id"] not in BOXES:
            continue
        p = np.array([a["position"][k] for k in "xyz"]); d = np.array([a["dimensions"][k] for k in "xyz"]) / 2
        co, s = np.cos(a["yaw"]), np.sin(a["yaw"])
        q = c - p
        local = np.array([co * q[0] + s * q[1], -s * q[0] + co * q[1], q[2]])
        best = min(best, float(np.linalg.norm(np.maximum(np.abs(local) - d, 0))))
    return best


def photo_object_checks(label, ev):
    """Signs and lights the detector found in the photos (scripts/photo_objects.py) with no labelled box near them."""
    store = OUT / ev.uuid / "photo_objects.json"
    if not store.exists():
        return []
    if "photo_objects" not in ev.memo:
        ev.memo["photo_objects"] = json.loads(store.read_text(encoding="utf-8"))["objects"]
    anns = anns_of(label)
    details = {}
    if (OUT / ev.uuid / "photo_details.json").exists():
        details = {tuple(np.round(r["xyz"], 2)): r for r in json.loads((OUT / ev.uuid / "photo_details.json").read_text(encoding="utf-8"))["unlabelled"]}
    out, flagged = [], []
    for o in sorted(ev.memo["photo_objects"], key=lambda o: -o["photos"]):
        c = np.array(o["xyz"])
        should = o.get("photos_that_should_show_it", 0)
        if o["photos"] < SEEN_IN_PHOTOS or should < 2 or o["photos_that_do"] < STEADY_SHARE * should \
                or ev.path_tree.query(c[:2])[0] > BOX_REACH_M:
            continue
        gap = box_gap(c, anns)
        seen = details.get(tuple(np.round(o["xyz"], 2)), {})
        if gap > PHOTO_LABEL_M and all(np.linalg.norm(c - f) > ONE_SIGN_M for f in flagged) and seen.get("kind") not in NOT_LABELLED:
            flagged.append(c)
            b = o["best"]
            out.append(finding("False Negative Object", "sign_or_light_without_label", [], c,
                               {"photo_shows": o["what"], "photos": o["photos"], "detector_score": o["score"],
                                "found_again_in": f"{o['photos_that_do']} of {should} photos that show the spot",
                                "best_photo_frame": b["frame"], "best_photo_box_px": [int(v) for v in b["box"]],
                                "nearest_labelled_box_m": None if not np.isfinite(gap) else round(gap, 1),
                                **({"photo_text": seen.get("text"), "photo_caption": seen.get("caption"), "kind": seen.get("kind")} if seen else {})},
                               "medium" if o["photos"] >= 3 else "low"))
    return out


def light_photo_checks(label, ev):
    """Traffic-light colours read from the photos (scripts/photo_details.py) against the bulbs labelled on in that frame.
    On the 4 verified tasks all 119 readable light-frames agreed, so two disagreements on one light are worth a look."""
    store = OUT / ev.uuid / "photo_details.json"
    if not store.exists():
        return []
    if "photo_details" not in ev.memo:
        ev.memo["photo_details"] = json.loads(store.read_text(encoding="utf-8"))
    frames = label["attributes"]["frames"]
    out = []
    for t, r in ev.memo["photo_details"]["labelled"].items():
        bad = []
        for x in r.get("light_frames", []):
            if not x["photo_lit"] or x["frame"] >= len(frames):
                continue
            a = next((a for a in frames[x["frame"]]["annotations"] if str(tid(a)) == t and a["category_id"] == 1), None)
            if a is None:
                continue
            on = {str(a["attributes"].get(f"bulb_{k}_color")).lower() for k in range(1, 7) if a["attributes"].get(f"bulb_{k}_state") == "on"}
            if x["photo_lit"] not in on:
                bad.append({"frame": x["frame"], "photo_shows": x["photo_lit"], "label_on": sorted(on)})
        if len(bad) >= 2:
            a = next(a for f in frames for a in f["annotations"] if str(tid(a)) == t)
            out.append(finding("Incorrect Attribute Value", "light_colour_contradicts_photo", [int(t)], [a["position"][k] for k in "xyz"],
                               {"frames": bad[:8], "frames_disagreeing": len(bad)}, "medium"))
    return out


def frame_checks(label):
    """Per-frame checks of traffic lights (geometry is the same in every frame, light states are not)."""
    out, seen = [], {}
    frames = label["attributes"]["frames"]
    for i, fr in enumerate(frames):
        for a in fr["annotations"]:
            if a["category_id"] == 1:
                seen.setdefault(tid(a), []).append((i, a))
    for t, rows in seen.items():
        visible = [(i, a) for i, a in rows if (a.get("attributes") or {}).get("face_occlusion") in ("none", "partial")]
        bad = []
        for i, a in visible:
            at = a["attributes"]
            st = [at.get(f"bulb_{k}_state") for k in range(1, 7)]
            n = int(at["num_bulbs"]) if str(at.get("num_bulbs") or "").isdigit() else 0
            if any(s == "on" for s in st) and any(s in (None, "") for s in st[:n]):
                bad.append(i)
        if bad:
            a = rows[0][1]
            out.append(finding("Incorrect Attribute Value", "light_state_incomplete", [t], [a["position"][k] for k in "xyz"],
                               {"frames": bad[:10], "frames_affected": len(bad),
                                "problem": "some bulbs have no state in a frame where the light is labelled visible"}, "medium"))
        idx = [i for i, _ in visible]
        for j, i in enumerate(idx):                         # a lone visible frame far from the others
            if len(idx) > 3 and min(abs(i - k) for k in idx if k != i) >= 8:
                a = dict(rows)[i]
                out.append(finding("Incorrect Attribute Value", "light_lone_labelled_frame", [t], [a["position"][k] for k in "xyz"],
                                   {"frame": i, "nearest_other_labelled_frame": min((k for k in idx if k != i), key=lambda k: abs(k - i))}, "low"))
    return out


# ---------------------------------------------------------------- calibration on the verified labels

def calibrate(uuids):
    for u in uuids:
        label = load_label(u)
        anns = {a["id"]: a for a in anns_of(label)}
        pairs = {(l["from_id"], l["to_id"]): l for l in label["attributes"]["links"]}
        side_ok = side_n = pass_ok = pass_n = 0
        passable = {}
        for (f, t), l in pairs.items():
            A, B = anns.get(f), anns.get(t)
            if not A or not B or A["category_id"] != VLC or B["category_id"] not in BOUNDARY:
                continue
            at = l.get("attributes") or {}
            sd, beside = side_of(B["points"], A["points"])
            if at.get("lane_line_side") and np.isfinite(sd):
                side_n += 1; side_ok += at["lane_line_side"] == ("left" if sd > 0 else "right")
            if B["category_id"] == LANE and at.get("lane_line_passable"):
                key = (B["attributes"].get("lane_line_fill"), at["lane_line_passable"])
                passable[key] = passable.get(key, 0) + 1
        log(f"{u[:8]}: lane_line_side agrees with geometry {side_ok}/{side_n} | passable by fill {passable}")
        ev = Evidence(u)
        zone = next(a["points"] for a in anns.values() if a["category_id"] == ZONE)
        rows = []
        for a in anns.values():
            if a["category_id"] != LANE:
                continue
            e = ev.line(a["points"], zone)
            obs = e["obs"]
            if obs.sum() < MIN_OBSERVED:
                continue
            p = e["paint"][obs]
            gaps = [b - s for s, b in runs(~p, 1)]
            rows.append((tid(a), a["attributes"].get("lane_line_fill"), a["attributes"].get("lane_line_estimation"),
                         round(float(p.mean()), 2), sum(g * SAMPLE >= 2 for g in gaps), round(max(gaps, default=0) * SAMPLE, 1),
                         round(float(np.nanmedian(e["dz"][obs])), 2), round(float(np.nanmedian(e["off"][obs])), 2)
                         if np.isfinite(e["off"][obs]).any() else None, round(obs.sum() * SAMPLE)))
        for r in sorted(rows, key=lambda r: (str(r[1]), r[3])):
            log(f"   track {r[0]:>4} fill {str(r[1]):13} est {str(r[2]):3} paint share {r[3]:.2f}  gaps>=2m {r[4]:3}  "
                f"longest gap {r[5]:5.1f} m  median dz {r[6]:+.2f}  median offset {r[7]}  observed {r[8]} m")


# ---------------------------------------------------------------- planted errors

def _ids(anns):
    return max(a["id"] for a in anns) + 1


def plant(label, kind, rng, ev):
    """Return (corrupted label, what to look for) or None when this label has no suitable target."""
    L = copy.deepcopy(label)
    anns = anns_of(L)
    zone = next(a["points"] for a in anns if a["category_id"] == ZONE)
    byid = {a["id"]: a for a in anns}
    links = L["attributes"]["links"]

    def good_lines():
        res = []
        for a in anns:
            if a["category_id"] == LANE and a["attributes"].get("lane_line_estimation") != "yes":
                e = ev.line(a["points"], zone)
                if e["obs"].sum() >= 60 and e["paint"][e["obs"]].mean() >= 0.3:
                    res.append(a)
        return res

    def boundary_links():
        return [l for l in links if byid.get(l["from_id"], {}).get("category_id") == VLC
                and byid.get(l["to_id"], {}).get("category_id") in BOUNDARY]
    if kind in ("shift_35cm", "lift_40cm", "delete_line", "flip_fill"):
        cands = good_lines()
        if kind == "flip_fill":
            cands = [a for a in cands if fill_class(a)]
        if not cands:
            return None
        a = cands[rng.integers(len(cands))]
        p = np.asarray(a["points"], float)
        if kind == "shift_35cm":
            d = np.gradient(p[:, :2], axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True)
            p[:, :2] += 0.35 * np.stack([-d[:, 1], d[:, 0]], 1)
            a["points"] = p.tolist(); return L, ("Geometry Error", tid(a))
        if kind == "lift_40cm":
            p[:, 2] += 0.4; a["points"] = p.tolist(); return L, ("Geometry Error", tid(a))
        if kind == "flip_fill":
            a["attributes"]["lane_line_fill"] = "dashed" if fill_class(a) == "solid" else "solid"
            return L, ("Incorrect Attribute Value", tid(a))
        anns.remove(a)
        L["attributes"]["links"] = [l for l in links if a["id"] not in (l["from_id"], l["to_id"])]
        S, _ = sample_line(a["points"])
        return L, ("False Negative Object", S)
    if kind == "phantom_line":
        cands = [a for a in anns if a["category_id"] == VLC and in_polygon(np.asarray(a["points"], float), zone).mean() > 0.8]
        if not cands:
            return None
        src = cands[rng.integers(len(cands))]
        new = {"id": _ids(anns), "track_id": _ids(anns), "category_id": LANE, "type": "polyline", "is_keyframe": True,
               "points": src["points"], "attributes": {"lane_line_fill": "solid", "lane_line_color": "white",
                                                       "lane_line_botts_dot": "no", "lane_line_estimation": "no"}}
        anns.append(new)
        return L, ("False Positive Object", new["id"])
    if kind in ("lift_other_50cm", "empty_attribute"):
        cands = [a for a in anns if a["category_id"] in SURFACE_M and (e := ev.surface(list(a["points"]), zone)) and abs(e[0]) < 0.1] \
            if kind == "lift_other_50cm" else [a for a in anns if a["category_id"] in NEEDED]
        a = cands[rng.integers(len(cands))]
        if kind == "lift_other_50cm":
            a["points"] = [[p[0], p[1], p[2] + 0.5] for p in a["points"]]
            return L, ("Geometry Error", tid(a))
        a["attributes"][NEEDED[a["category_id"]][rng.integers(len(NEEDED[a["category_id"]]))]] = None
        return L, ("Incorrect Attribute Value", tid(a))
    if kind == "delete_box":
        cands = [a for a in anns if a["category_id"] in BOXES and ev.path_tree.query([a["position"]["x"], a["position"]["y"]])[0] < BOX_REACH_M]
        if not cands:
            return None
        a = cands[rng.integers(len(cands))]
        anns.remove(a)
        for fr in L["attributes"]["frames"][1:]:
            fr["annotations"] = [b for b in fr["annotations"] if tid(b) != tid(a)]
        return L, ("False Negative Object", np.array([[a["position"][k] for k in "xyz"]]))
    if kind == "move_box_2m":
        cands = [a for a in anns if a["category_id"] in BOXES and ev.path_tree.query([a["position"]["x"], a["position"]["y"]])[0] < BOX_REACH_M]
        if not cands:
            return None
        a = cands[rng.integers(len(cands))]; th = rng.uniform(0, 2 * np.pi)
        a["position"]["x"] += 2 * np.cos(th); a["position"]["y"] += 2 * np.sin(th)
        return L, ("Geometry Error", tid(a))
    if kind in ("flip_black_white", "flip_dash_length"):
        cands = [a for a in good_lines() if fill_class(a) == "dashed" and (
            a["attributes"].get("lane_line_color") in ("white", "other") if kind == "flip_black_white"
            else a["attributes"].get("lane_line_fill") in ("dashed", "short_dashed"))]
        if not cands:
            return None
        a = cands[rng.integers(len(cands))]
        at = a["attributes"]
        if kind == "flip_black_white":
            at["lane_line_color"] = "other" if at["lane_line_color"] == "white" else "white"
        else:
            at["lane_line_fill"] = "short_dashed" if at["lane_line_fill"] == "dashed" else "dashed"
        return L, ("Incorrect Attribute Value", tid(a))
    if kind in ("flip_colour", "shift_part_35cm", "drop_all_line_links"):
        cands = good_lines()
        if kind == "shift_part_35cm":
            cands = [a for a in cands if ev.line(a["points"], zone)["obs"].sum() >= 160]
        if not cands:
            return None
        a = cands[rng.integers(len(cands))]
        if kind == "flip_colour":
            a["attributes"]["lane_line_color"] = "white" if a["attributes"]["lane_line_color"] == "yellow" else "yellow"
            return L, ("Incorrect Attribute Value", tid(a))
        if kind == "drop_all_line_links":
            L["attributes"]["links"] = [l for l in links if a["id"] not in (l["from_id"], l["to_id"])]
            return L, ("Missing Link", tid(a))
        S, T = sample_line(a["points"])                      # 35 cm aside over 20 m somewhere along it
        seen = np.flatnonzero(ev.line(a["points"], zone)["obs"])
        s = int(seen[rng.integers(max(1, len(seen) - 80))])
        S = S.copy(); S[s:s + 80, :2] += 0.35 * np.stack([-T[s:s + 80, 1], T[s:s + 80, 0]], 1)
        a["points"] = S.tolist()
        return L, ("Geometry Error", tid(a))
    bl = boundary_links()
    if not bl:
        return None
    l = bl[rng.integers(len(bl))]
    back = next((m for m in links if m["from_id"] == l["to_id"] and m["to_id"] == l["from_id"]), None)
    pair = [tid(byid[l["from_id"]]), tid(byid[l["to_id"]])]
    if kind == "flip_side" and (l.get("attributes") or {}).get("lane_line_side"):
        for m in (l, back):
            if m:
                m["attributes"]["lane_line_side"] = "right" if m["attributes"]["lane_line_side"] == "left" else "left"
        return L, ("Incorrect Link Attribute", pair)
    if kind == "flip_passable":
        if not (l.get("attributes") or {}).get("lane_line_passable"):
            cand = [m for m in bl if (m.get("attributes") or {}).get("lane_line_passable")]
            if not cand:
                return None
            l = cand[rng.integers(len(cand))]
            back = next((m for m in links if m["from_id"] == l["to_id"] and m["to_id"] == l["from_id"]), None)
            pair = [tid(byid[l["from_id"]]), tid(byid[l["to_id"]])]
        for m in (l, back):
            if m:
                m["attributes"]["lane_line_passable"] = "no" if m["attributes"]["lane_line_passable"] == "yes" else "yes"
        return L, ("Incorrect Link Attribute", pair)
    if kind == "drop_one_direction":
        links.remove(l)
        return L, ("Missing Link", pair)
    if kind == "drop_boundary_link":
        links.remove(l)
        if back:
            links.remove(back)
        return L, ("Missing Link", [pair[0]])
    if kind == "link_far_boundary":
        vlc = byid[l["from_id"]]
        c = np.asarray(vlc["points"], float)[:, :2].mean(0)
        far = [a for a in anns if a["category_id"] == LANE and
               np.min(np.hypot(*(np.asarray(a["points"], float)[:, :2] - c).T)) > 30]
        if not far:
            return None
        b = far[rng.integers(len(far))]
        at = {"lane_line_side": "left", "lane_line_passable": "yes"}
        links += [{"from_id": vlc["id"], "to_id": b["id"], "attributes": dict(at), "frames": None},
                  {"from_id": b["id"], "to_id": vlc["id"], "attributes": dict(at), "frames": None}]
        return L, ("Extraneous Link", [tid(vlc), tid(b)])
    return None


KINDS = ["shift_35cm", "lift_40cm", "delete_line", "phantom_line", "flip_fill", "flip_side", "flip_passable",
         "drop_one_direction", "drop_boundary_link", "link_far_boundary",
         "shift_part_35cm", "lift_other_50cm", "move_box_2m", "flip_colour", "empty_attribute", "drop_all_line_links",
         "flip_black_white", "flip_dash_length", "delete_box"]


def caught(findings, target):
    tag, what = target
    for f in findings:
        if f["issue_tag"] != tag:
            continue
        if isinstance(what, np.ndarray):                      # deleted line: a missing-line finding on top of it
            d = np.min(np.hypot(*(what[:, :2] - np.asarray(f["position"][:2])).T))
            if d < (PHOTO_LABEL_M if len(what) == 1 else 1.0):
                return True
        elif isinstance(what, list):
            if set(what) <= set(f["tracks"]):
                return True
        elif what in f["tracks"]:
            return True
    return False


def finding_key(f):
    """Identity of a finding across runs; findings without tracks are told apart by position."""
    return (f["issue_tag"], f["check"], tuple(f["tracks"]) or tuple(f["position"]))


def why_missed(kind, label, bad, target, ev):
    """Measured reason a planted error was not flagged."""
    anns = {a["id"]: a for a in anns_of(label)}
    zone = next(a["points"] for a in anns.values() if a["category_id"] == ZONE)
    if kind == "delete_line":
        S = target[1][in_polygon(target[1], zone)]
        pred = [sample_line(l)[0] for l in ev.predicted]
        near = cKDTree(np.vstack(pred)[:, :2]).query(S[:, :2])[0] < MISSING_CLEAR if pred and len(S) else np.zeros(1, bool)
        return "pre-labels do not cover 8 m of it" if near.sum() < MISSING_MIN else "covered by pre-labels but not flagged"
    if kind == "drop_boundary_link":
        vid = next(i for i, a in anns.items() if tid(a) == target[1][0])
        links = bad["attributes"]["links"]
        if any(l["from_id"] == vid and anns.get(l["to_id"], {}).get("category_id") == 23 for l in links):
            return "intersection connector (exempt)"
        if in_polygon(np.asarray(anns[vid]["points"], float), zone).mean() <= 0.5:
            return "outside labelled area (exempt)"
        return "another boundary still linked on that side"
    return "not flagged"


def inject(uuids, trials=15):
    """A planted error counts as caught only if it raises a NEW finding with the right tag on the right target. When
    the untouched label already had that tag on that target the trial says nothing, so it is left out."""
    for u in uuids:
        report = {k: {"planted": 0, "caught": 0, "left_out_already_flagged": 0, "missed_because": {}} for k in KINDS}
        extra = {"baseline_findings": {}, "other_new_findings_per_plant": []}
        label = load_label(u)
        label["attributes"]["frames"] = label["attributes"]["frames"][:1]   # all the checks read; keeps copies cheap
        ev = Evidence(u)
        base = run_checks(label, ev)
        base_keys = {finding_key(f) for f in base}
        extra["baseline_findings"][u] = len(base)
        rng = np.random.default_rng(0)
        for kind in KINDS:
            r = report[kind]
            for _ in range(trials):
                planted = plant(label, kind, rng, ev)
                if planted is None:
                    continue
                bad, target = planted
                if caught(base, target):
                    r["left_out_already_flagged"] += 1
                    continue
                new = [f for f in run_checks(bad, ev) if finding_key(f) not in base_keys]
                r["planted"] += 1
                hit = caught(new, target)
                r["caught"] += hit
                if not hit:
                    w = why_missed(kind, label, bad, target, ev)
                    r["missed_because"][w] = r["missed_because"].get(w, 0) + 1
                extra["other_new_findings_per_plant"].append(sum(not caught([f], target) for f in new))
        report["_notes"] = extra
        (OUT / u).mkdir(parents=True, exist_ok=True)
        (OUT / u / "injection.json").write_text(json.dumps(report, indent=1, default=lambda o: o.item()), encoding="utf-8")
        log(f"  {u[:8]} done")


def inject_report(uuids):
    """Add up data/qa/<uuid>/injection.json (written by `inject`, which can run one process per sample)."""
    total = {k: {"planted": 0, "caught": 0, "left_out_already_flagged": 0, "missed_because": {}} for k in KINDS}
    extra = {"baseline_findings": {}, "other_new_findings_per_plant": []}
    for u in uuids:
        r = json.loads((OUT / u / "injection.json").read_text(encoding="utf-8"))
        extra["baseline_findings"].update(r["_notes"]["baseline_findings"])
        extra["other_new_findings_per_plant"] += r["_notes"]["other_new_findings_per_plant"]
        for k in KINDS:
            for f in ("planted", "caught", "left_out_already_flagged"):
                total[k][f] += r[k][f]
            for w, n in r[k]["missed_because"].items():
                total[k]["missed_because"][w] = total[k]["missed_because"].get(w, 0) + n
    for k, v in total.items():
        v["share_caught"] = round(v["caught"] / v["planted"], 2) if v["planted"] else None
        log(f"{k:20} {v['caught']}/{v['planted']} = {v['share_caught']} | left out {v['left_out_already_flagged']} | {v['missed_because']}")
    x = extra["other_new_findings_per_plant"]
    log(f"other new findings per plant: mean {np.mean(x):.2f}, max {max(x)}")
    total["_notes"] = extra
    (OUT / "injection_report.json").write_text(json.dumps(total, indent=2), encoding="utf-8")


def run(uuids):
    for u in uuids:
        f = run_checks(load_label(u), Evidence(u))
        (OUT / u).mkdir(parents=True, exist_ok=True)
        (OUT / u / "findings.json").write_text(json.dumps(f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
        counts = {}
        for x in f:
            counts[f"{x['issue_tag']} / {x['check']}"] = counts.get(f"{x['issue_tag']} / {x['check']}", 0) + 1
        log(f"{u[:8]}: {len(f)} findings " + json.dumps(counts))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["calibrate", "run", "inject", "inject-report"])
    ap.add_argument("uuids", nargs="*")
    a = ap.parse_args()
    uuids = a.uuids or sorted(p.name for p in (DATA / "prelabels").iterdir() if (p / "lane_lines.json").exists())
    {"calibrate": calibrate, "run": run, "inject": inject, "inject-report": inject_report}[a.command](uuids)


if __name__ == "__main__":
    main()
