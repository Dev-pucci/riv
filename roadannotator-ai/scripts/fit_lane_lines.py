#!/usr/bin/env python3
"""Turn predicted lane-paint points into lane-line polylines (pre-labels) and score them against the verified lines.

Inputs (git-ignored, under data/):
  training_maps/<uuid>/map_3cm.npz, lane_pred_3cm.npz   map and held-out paint probability (scripts/train_lane_paint.py)
  training_labels/<uuid>/sample.json, label.json         ego path; verified lines and labelled area (scoring only)

Method
  1. Straighten the road: each paint point gets s (metres along the vehicle's smoothed path) and l (metres to the left
     of it).
  2. Every STEP metres, a WINDOW-metre slice gives a histogram of l weighted by paint probability; its peaks are line
     candidates.
  3. Candidates are linked slice to slice when l moves by at most LINK_M; a track may go unseen for up to GAP_M (gaps
     between dashes). Tracks with too little support are dropped.
  4. Tracks go back to world coordinates (height from the paint points), and fill is guessed from how much of the
     track has paint under it (>= SOLID_SHARE: solid, else dashed).
  Lines that do not run along the direction of travel (stop lines, crosswalk bars) are not produced by design.

Scoring, inside the labelled area (ground_return_label_zone) only, both line sets sampled every 0.25 m:
  recall     share of verified line length with a predicted line within the tolerance (observed lines; also reported
             only where the LiDAR saw the ground)
  precision  share of predicted line length with a verified line (any, estimated included) within the tolerance

Outputs
  data/prelabels/<uuid>/lane_lines.json       predicted polylines: points [x, y, z] in the label's world frame, fill
                                              guess, confidence (mean paint probability), support
  data/prelabels/<uuid>/overview.png          straightened top-down view: paint probability, verified (green) and
                                              predicted (magenta) lines
  data/models/lane_paint/polyline_report.json

Usage: python scripts/fit_lane_lines.py [uuid ...]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_road_maps import DATA, pose  # noqa: E402
from tag_lane_points import CAT, in_polygon  # noqa: E402

MIN_PROB = 0.3        # paint points used at all
STRONG_PROB = 0.5     # paint points that count as support for fill
MAX_L = 20.0          # metres either side of the path
BIN = 0.05            # lateral histogram bin, metres
WINDOW, STEP = 4.0, 1.0
PEAK_MIN = 4.0        # smoothed probability-weighted points per metre per bin
PEAK_SEP = 0.5        # metres between distinct lines (double lines merge, as in the verified labels)
LINK_M = 0.3
GAP_M = 15.0
MIN_SUPPORT = 4       # slices with a peak
MIN_SPAN = 6.0        # metres
SOLID_SHARE = 0.75
NODE_STEP = 1.0       # metres between output polyline points
TOLERANCES = (0.2, 0.5)
SAMPLE = 0.25


def log(*a):
    print(*a, flush=True)


class Path2D:
    """Smoothed vehicle path with arc length, for (s, l) <-> world conversion."""

    def __init__(self, ego):
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(ego[:, :2], axis=0).T))]
        keep = np.r_[True, np.diff(d) > 1e-3]
        d, ego = d[keep], ego[keep]
        self.s = np.arange(0, d[-1], 0.5)
        xy = np.stack([np.interp(self.s, d, ego[:, k]) for k in (0, 1)], 1)
        self.xy = ndimage.gaussian_filter1d(xy, 4, axis=0, mode="nearest")
        t = np.gradient(self.xy, axis=0)
        self.t = t / np.linalg.norm(t, axis=1, keepdims=True)
        self.n = np.stack([-self.t[:, 1], self.t[:, 0]], 1)
        self.tree = cKDTree(self.xy)

    def to_sl(self, P):
        _, i = self.tree.query(P[:, :2])
        d = P[:, :2] - self.xy[i]
        return self.s[i] + (d * self.t[i]).sum(1), (d * self.n[i]).sum(1)

    def to_xy(self, s, l):
        x = np.interp(s, self.s, self.xy[:, 0]) + l * np.interp(s, self.s, self.n[:, 0])
        y = np.interp(s, self.s, self.xy[:, 1]) + l * np.interp(s, self.s, self.n[:, 1])
        return np.stack([x, y], 1)


def track_lines(s, l, z, w):
    order = np.argsort(s)
    s, l, z, w = s[order], l[order], z[order], w[order]
    edges = np.arange(-MAX_L, MAX_L + BIN, BIN)
    centres = (edges[:-1] + edges[1:]) / 2
    active, done = [], []
    for s0 in np.arange(s.min(), s.max() - WINDOW + STEP, STEP):
        a, b = np.searchsorted(s, [s0, s0 + WINDOW])
        peaks = []
        if b - a > 10:
            h = ndimage.gaussian_filter1d(np.histogram(l[a:b], edges, weights=w[a:b])[0] / WINDOW, 1.5)
            idx, _ = find_peaks(h, height=PEAK_MIN, distance=int(PEAK_SEP / BIN))
            for i in idx:
                m = np.abs(l[a:b] - centres[i]) < 0.1
                peaks.append((float(np.average(l[a:b][m], weights=w[a:b][m])), float(np.median(z[a:b][m])), float(h[i])))
        sc = s0 + WINDOW / 2
        pairs = sorted(((abs(p[0] - t["l"][-1]), pi, ti) for pi, p in enumerate(peaks) for ti, t in enumerate(active)
                        if abs(p[0] - t["l"][-1]) <= LINK_M), key=lambda x: x[0])
        used_p, used_t = set(), set()
        for _, pi, ti in pairs:
            if pi in used_p or ti in used_t:
                continue
            used_p.add(pi); used_t.add(ti)
            t = active[ti]
            t["s"].append(sc); t["l"].append(peaks[pi][0]); t["z"].append(peaks[pi][1]); t["h"].append(peaks[pi][2])
        for pi, p in enumerate(peaks):
            if pi not in used_p:
                active.append({"s": [sc], "l": [p[0]], "z": [p[1]], "h": [p[2]]})
        still = []
        for t in active:
            (still if sc - t["s"][-1] <= GAP_M else done).append(t)
        active = still
    done += active
    return [t for t in done if len(t["s"]) >= MIN_SUPPORT and t["s"][-1] - t["s"][0] >= MIN_SPAN]


def build_polylines(tracks, path, s, l, z, w):
    strong = w >= STRONG_PROB
    order = np.argsort(s[strong])
    ss, ll = s[strong][order], l[strong][order]
    out = []
    for t in tracks:
        ts, tl, tz = map(np.asarray, (t["s"], t["l"], t["z"]))
        tl = ndimage.gaussian_filter1d(tl, 1.0, mode="nearest") if len(tl) > 3 else tl
        nodes = np.arange(ts[0], ts[-1] + 1e-6, NODE_STEP)
        nl, nz = np.interp(nodes, ts, tl), np.interp(nodes, ts, tz)
        # fill: share of 1 m steps with strong paint within 10 cm of the line
        covered = 0
        for s0 in nodes[:-1]:
            a, b = np.searchsorted(ss, [s0, s0 + NODE_STEP])
            covered += bool(np.any(np.abs(ll[a:b] - np.interp(s0 + NODE_STEP / 2, nodes, nl)) < 0.1))
        share = covered / max(len(nodes) - 1, 1)
        xy = path.to_xy(nodes, nl)
        out.append({"points": np.c_[xy, nz].round(3).tolist(), "fill_guess": "solid" if share >= SOLID_SHARE else "dashed",
                    "paint_share": round(share, 2), "confidence": round(float(np.mean(t["h"])), 1),
                    "length_m": round(float(nodes[-1] - nodes[0]), 1), "support_slices": len(ts)})
    return out


def sample_line(p):
    p = np.asarray(p, float)
    seg = [np.linspace(a, b, max(2, int(np.ceil(np.hypot(*(b - a)[:2]) / SAMPLE)) + 1))[:-1] for a, b in zip(p[:-1], p[1:])]
    return np.vstack(seg + [p[-1:]])


def score(pred, gt_lines, zone, seen_tree):
    gt_obs = [g for g in gt_lines if g.get("attributes", {}).get("lane_line_estimation") != "yes"]
    G = [sample_line(g["points"]) for g in gt_obs]
    G_all = np.vstack([sample_line(g["points"]) for g in gt_lines])
    P = np.vstack([sample_line(p["points"]) for p in pred]) if pred else np.empty((0, 3))
    Pz, Gz = P[in_polygon(P, zone)] if len(P) else P, None
    gt_samples = np.vstack(G)
    in_z = in_polygon(gt_samples, zone)
    gs = gt_samples[in_z]
    observed = seen_tree.query(gs[:, :2], distance_upper_bound=0.1)[0] < np.inf
    res = {"verified_length_m": round(len(gs) * SAMPLE, 1), "predicted_length_m": round(len(Pz) * SAMPLE, 1),
           "predicted_lines": len(pred)}
    ptree = cKDTree(P[:, :2]) if len(P) else None
    gtree = cKDTree(G_all[:, :2])
    for tol in TOLERANCES:
        hit = ptree.query(gs[:, :2], distance_upper_bound=tol)[0] < np.inf if ptree else np.zeros(len(gs), bool)
        prec = (gtree.query(Pz[:, :2], distance_upper_bound=tol)[0] < np.inf).mean() if len(Pz) else 0.0
        # per verified line: found if at least half its in-zone length is matched
        found, n_lines, k = 0, 0, 0
        for g in G:
            m = in_polygon(g, zone)
            if m.sum() >= 8:
                n_lines += 1
                found += hit[k:k + m.sum()].mean() >= 0.5
            k += m.sum()
        res[f"within_{int(tol * 100)}cm"] = {"recall": round(float(hit.mean()), 3),
                                              "recall_where_lidar_saw_ground": round(float(hit[observed].mean()), 3),
                                              "precision": round(float(prec), 3),
                                              "lines_found_half_or_more": f"{found}/{n_lines}"}
    if ptree is not None:
        d, _ = ptree.query(gs[:, :2], distance_upper_bound=0.5)
        res["median_lateral_error_cm"] = round(float(np.median(d[d < np.inf])) * 100, 1) if np.isfinite(d).any() else None
    # fill guess vs verified fill, for verified lines whose middle is matched
    conf = {}
    for g in gt_obs:
        pts = sample_line(g["points"])
        if not ptree or not in_polygon(pts, zone).any():
            continue
        d, j = ptree.query(pts[:, :2], distance_upper_bound=0.3)
        if (d < np.inf).mean() < 0.5:
            continue
        owner = np.searchsorted(np.cumsum([len(sample_line(p["points"])) for p in pred]), j[d < np.inf], "right")
        guess = pred[np.bincount(owner).argmax()]["fill_guess"]
        truth = "solid" if g["attributes"].get("lane_line_fill") in ("solid", "double_solid") else "dashed"
        conf[f"{truth}->{guess}"] = conf.get(f"{truth}->{guess}", 0) + 1
    res["fill_verified_to_guess"] = conf
    return res


def overview(uuid, path, s, l, w, pred, gt_lines, zone, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    zs, zl = path.to_sl(np.asarray(zone, float))
    lo, hi = max(0, zs.min() - 10), min(path.s[-1], zs.max() + 10)
    rows = int(np.ceil((hi - lo) / 100))
    fig, axes = plt.subplots(rows, 1, figsize=(16, 2.2 * rows), squeeze=False)
    for r, ax in enumerate(axes[:, 0]):
        a, b = lo + r * 100, lo + (r + 1) * 100
        m = (s >= a) & (s < b) & (w >= STRONG_PROB)
        ax.scatter(s[m], l[m], s=0.2, c="0.55", lw=0, rasterized=True)
        for g in gt_lines:
            gs, gl = path.to_sl(sample_line(g["points"]))
            est = g.get("attributes", {}).get("lane_line_estimation") == "yes"
            ax.plot(np.where((gs >= a) & (gs < b), gs, np.nan), gl, color="tab:green", lw=1.2, ls=":" if est else "-")
        for p in pred:
            ps, pl = path.to_sl(np.asarray(p["points"]))
            ax.plot(np.where((ps >= a) & (ps < b), ps, np.nan), pl, color="m", lw=0.9, alpha=0.9,
                    ls="-" if p["fill_guess"] == "solid" else "--")
        ax.set_xlim(a, b); ax.set_ylim(-MAX_L, MAX_L); ax.set_ylabel("left of path (m)")
        ax.axhline(0, color="0.85", lw=0.5, zorder=0)
    axes[-1, 0].set_xlabel("metres along the drive")
    axes[0, 0].set_title(f"{uuid[:8]}: paint (grey), verified lane lines (green, dotted = estimated), "
                         f"predicted (magenta, dashed = dashed guess)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def run(uuid):
    t0 = time.time()
    with np.load(DATA / "training_maps" / uuid / "map_3cm.npz") as zm, np.load(DATA / "training_maps" / uuid / "lane_pred_3cm.npz") as zp:
        prob = zp["prob"].astype(np.float32)
        xyz = zm["xyz"]
        keep = prob >= MIN_PROB
        P, w = xyz[keep].astype(np.float64), prob[keep]
        seen = xyz[::7, :2].astype(np.float64)      # a 1-in-7 subsample is plenty to know where the LiDAR saw anything
    sample = json.loads((DATA / "training_labels" / uuid / "sample.json").read_text(encoding="utf-8"))
    lab = json.loads((DATA / "training_labels" / uuid / "label.json").read_text(encoding="utf-8"))
    anns = lab["attributes"]["frames"][0]["annotations"]
    gt = [a for a in anns if a["category_id"] == CAT["lane_line"] and a.get("type") == "polyline"]
    zone = [a for a in anns if a["category_id"] == CAT["ground_return_label_zone"]][0]["points"]
    path = Path2D(np.array([pose(f)[0] for f in sample["attributes"]["frames"]]))
    s, l = path.to_sl(P)
    m = np.abs(l) <= MAX_L
    s, l, z, w = s[m], l[m], P[m, 2], w[m]
    tracks = track_lines(s, l, z, w)
    pred = build_polylines(tracks, path, s, l, z, w)
    out = DATA / "prelabels" / uuid
    out.mkdir(parents=True, exist_ok=True)
    (out / "lane_lines.json").write_text(json.dumps({
        "sample_uuid": uuid, "category": "lane_line", "frame": "world (same as the verified label)",
        "source": "scripts/fit_lane_lines.py on held-out paint probabilities", "lines": pred}, indent=1), encoding="utf-8")
    res = score(pred, gt, zone, cKDTree(seen))
    overview(uuid, path, s, l, w, pred, gt, zone, out / "overview.png")
    log(f"{uuid[:8]} ({time.time() - t0:.0f} s): {json.dumps(res)}")
    return res


def main():
    uuids = sys.argv[1:] or sorted(p.name for p in (DATA / "training_maps").iterdir() if (p / "lane_pred_3cm.npz").exists())
    report = {"params": {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, tuple))},
              "samples": {u: run(u) for u in uuids}}
    (DATA / "models" / "lane_paint" / "polyline_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
