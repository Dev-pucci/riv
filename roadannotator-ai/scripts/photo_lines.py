#!/usr/bin/env python3
"""What the photos show under a lane line: where it is painted, white or yellow, and whether black follows the white.

Reads the top-down photo picture of scripts/photo_map.py. Every 10 cm along a line it compares the stripe with the road
beside it. Places hidden by vehicles are left out: there the strip beside the line does not look like plain road.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_road_maps import DATA, pose  # noqa: E402
from fit_lane_lines import Path2D  # noqa: E402

STEP = 0.1
Q = np.arange(-0.90, 0.901, 0.03)       # metres either side of the line
PULL = 0.45                             # the photo picture can sit this far sideways of the label (slope of the road)
HALF_STRIPE = 0.06


def resample(points):
    p = np.asarray(points, float)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))]
    keep = np.r_[True, np.diff(d) > 1e-6]
    p, d = p[keep], d[keep]
    if len(p) < 2:
        return None
    t = np.arange(0, d[-1], STEP)
    X = np.stack([np.interp(t, d, p[:, k]) for k in (0, 1)], 1)
    T = np.gradient(X, axis=0) if len(X) > 2 else np.repeat([(p[1] - p[0])[:2]], len(X), 0)
    T = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    return X, np.stack([-T[:, 1], T[:, 0]], 1)


class PhotoMap:
    def __init__(self, uuid):
        frames = json.loads((DATA / "training_labels" / uuid / "sample.json").read_text(encoding="utf-8"))["attributes"]["frames"]
        self.path = Path2D(np.array([pose(f)[0] for f in frames]))
        with np.load(DATA / "qa" / uuid / "photo_map.npz") as z:
            self.rgb, self.seen = z["rgb"].astype(np.float32), z["dist"] < 99
            self.lmax, self.ds, self.dl = float(z["lmax"]), float(z["ds"]), float(z["dl"])
        self.memo = {}

    def line(self, points):
        """dict of arrays per 10 cm: xy, ok (road visible), light (stripe minus road, 0-255), yellow (0 = as grey as the road)."""
        key = np.asarray(points, float).tobytes()
        if key not in self.memo:
            self.memo[key] = self._line(points)
        return self.memo[key]

    def _line(self, points):
        r = resample(points)
        if r is None or len(r[0]) < 30:
            return None
        X, N = r
        W = (X[:, None] + N[:, None] * Q[None, :, None]).reshape(-1, 2)
        s, l = self.path.to_sl(W)
        i, j = np.round((self.lmax - l) / self.dl).astype(int), np.round(s / self.ds).astype(int)
        # beyond the ends of the drive every spot falls on the first or last metre: not seen
        back = np.hypot(*(self.path.to_xy(s, l) - W).T) < 0.5
        ok = back & (i >= 0) & (i < self.rgb.shape[0]) & (j >= 0) & (j < self.rgb.shape[1])
        C = np.zeros((len(W), 3), np.float32); seen = np.zeros(len(W), bool)
        C[ok], seen[ok] = self.rgb[i[ok], j[ok]], self.seen[i[ok], j[ok]]
        C, seen = C.reshape(len(X), len(Q), 3), seen.reshape(len(X), len(Q))
        L = C.mean(2)
        road = np.median(L, 1, keepdims=True)
        D = L - road
        G = ndimage.uniform_filter1d(D, 5, axis=0)
        ok = seen.mean(1) > 0.97
        # one sideways pull per 10 m, moving slowly along the line: where the strongest light or dark stripe runs
        can = np.flatnonzero(np.abs(Q) <= PULL)
        k = int(round(HALF_STRIPE / 0.03))
        band = ndimage.uniform_filter1d(G, 2 * k + 1, axis=1)
        weight = np.where(ok[:, None], np.clip(np.abs(band), 0, 60), 0)
        power = ndimage.uniform_filter1d(weight, 101, axis=0)[:, can] - 4.0 * np.abs(Q[can])
        at = ndimage.median_filter(can[np.argmax(power, 1)], 51, mode="nearest")
        n = np.arange(len(X))
        light = band[n, at]
        # plain road beside the stripe: grey, smooth and as bright as the rest of the road along this line
        away = np.abs(Q[None] - Q[at][:, None]) > 0.2
        spread = np.array([np.percentile(np.abs(d[a]), 80) for d, a in zip(D, away)])
        sat = (C.max(2) - C.min(2)).mean(1)
        usual = np.median(road[ok]) if ok.any() else 0
        ok &= (spread < 12) & (np.abs(road[:, 0] - usual) < 0.35 * max(usual, 1)) & (sat < 30)
        ok = ndimage.binary_opening(ok, np.ones(5))
        tot = np.maximum(C.sum(2), 1)
        Y = ((C[..., 0] + C[..., 1]) / 2 - C[..., 2]) / tot * 3
        Yb = ndimage.uniform_filter1d(ndimage.uniform_filter1d(Y, 5, axis=0), 2 * k + 1, axis=1)
        yellow = Yb[n, at] - np.median(Y, 1)
        return dict(xy=X, ok=ok, light=light, yellow=yellow, pull=Q[at])


def runs(m):
    d = np.diff(np.r_[False, m, False].astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def painted(e):
    """Per 10 cm: painted or not, worn spots up to 0.6 m filled, and short unseen places between paint taken as paint."""
    ok, b = e["ok"], e["light"]
    top = float(np.percentile(b[ok], 95)) if ok.any() else 0.0
    paint = ok & (b > max(8.0, 0.4 * top))
    fixed = ndimage.binary_closing(np.pad(paint, 8), np.ones(7))[8:-8] & ok
    for s, t in runs(~ok):
        if s > 5 and t < len(ok) - 5 and t - s <= 20 and fixed[s - 5:s].mean() > 0.5 and fixed[t:t + 5].mean() > 0.5:
            fixed[s:t] = True
    return paint, fixed, top


def black_after_white(e, fixed):
    """Black paint follows each white dash on concrete: light after the dash minus light before it (0 = no difference)."""
    ok, b, d = e["ok"], e["light"], []
    for s, t in runs(fixed):
        if not 8 <= t - s <= 50 or s < 25 or t + 25 > len(b):
            continue
        x, y = slice(t + 5, t + 25), slice(s - 25, s - 5)
        if ok[x].mean() > 0.8 and ok[y].mean() > 0.8:
            d.append(np.median(b[x]) - np.median(b[y]))
    return (round(float(np.median(d)), 1), len(d)) if d else (None, 0)


def thin_part(e, fixed, length=12.0, share=0.45):
    """(start, end) in samples of the longest stretch that is mostly unpainted although the road there was seen."""
    n = int(length / STEP)
    if len(fixed) < n:
        return None
    k = np.ones(n)
    seen, p = np.convolve(e["ok"], k, "valid"), np.convolve(fixed & e["ok"], k, "valid")
    bad = (seen > 0.8 * n) & (p < share * seen)
    r = runs(bad)
    if not r:
        return None
    s, t = max(r, key=lambda x: x[1] - x[0])
    return s, t - 1 + n


def summary(e):
    """Numbers the checks use, or None when less than 15 m of the line was visible."""
    if e is None or e["ok"].sum() * STEP < 15:
        return None
    ok = e["ok"]
    paint, fixed, top = painted(e)
    L = [(t - s) * STEP for s, t in runs(fixed)]
    gaps = [(t - s) * STEP for s, t in runs(ok & ~fixed)]
    black, n = black_after_white(e, fixed)
    return dict(seen_m=round(float(ok.sum() * STEP), 1), contrast=round(top, 1), paint=round(float(fixed[ok].mean()), 2),
                longest_m=round(float(max(L, default=0)), 1), gaps_2m=int(sum(g >= 2 for g in gaps)), black=black, dashes=n,
                yellow=round(float(np.median(e["yellow"][paint])), 3) if paint.sum() >= 15 else None)


# ---------------------------------------------------------------- checks (thresholds measured on the 4 verified tasks)
CONTRAST = 25          # stripe at least this much lighter than the road (0-255) before the pattern is trusted
YELLOW_ABOVE = 0.08    # verified white and black-and-white lines measured 0.052 or less, yellow ones 0.105 or more
WHITE_BELOW = 0.055
BLACK_BELOW = -3.0     # black-and-white ("other") lines: -5 to -26 where 3 or more dashes were readable; white -0.6 to 1.7
PLAIN_ABOVE = -1.5
SHORT_DASH_M, LONG_DASH_M = 1.8, 2.4   # verified short dashes 1.0-1.4 m long, ordinary dashes 2.7-3.5 m


def dash_lengths(e, fixed):
    ok = e["ok"]
    return [(t - s) * STEP for s, t in runs(fixed) if 5 <= t - s <= 50 and s >= 5 and t <= len(ok) - 5
            and ok[s - 5:s].all() and ok[t:t + 5].all()]


def photo_findings(anns, pm, ev, zone, finding, tid, fill_class):
    """Findings from the photo picture for every lane line. `finding`, `tid`, `fill_class` come from qa_checks."""
    out = []
    for a in anns:
        if a["category_id"] != 40 or a.get("type") != "polyline":
            continue
        at = a.get("attributes") or {}
        if at.get("lane_line_estimation") == "yes":
            continue
        e = pm.line(a["points"])
        s = summary(e)
        if s is None:
            continue
        paint, fixed, top = painted(e)
        mid = e["xy"][len(e["xy"]) // 2]
        where = [*mid, float(np.median(np.asarray(a["points"], float)[:, 2]))]
        fill, colour, fc = at.get("lane_line_fill"), at.get("lane_line_color"), fill_class(a)
        base = {"seen_in_photos_m": s["seen_m"], "photo_paint_share": s["paint"], "photo_longest_paint_m": s["longest_m"]}
        if fc == "solid" and top >= CONTRAST and 0.12 <= s["paint"] <= 0.42 and s["longest_m"] < 5 and s["gaps_2m"] >= 4:
            out.append(finding("Incorrect Attribute Value", "fill_looks_dashed", [tid(a)], where,
                               {"fill": fill, **base, "photo_gaps_2m_or_more": s["gaps_2m"]}, "medium"))
        if fc == "dashed" and top >= 20 and s["paint"] >= 0.6 and s["longest_m"] >= 6:
            out.append(finding("Incorrect Attribute Value", "fill_looks_solid", [tid(a)], where, {"fill": fill, **base}, "medium"))
        if fc == "dashed":
            d = dash_lengths(e, fixed)
            if len(d) >= 4:
                m = float(np.median(d))
                if (fill == "short_dashed" and m >= LONG_DASH_M) or (fill == "dashed" and m <= SHORT_DASH_M):
                    out.append(finding("Incorrect Attribute Value", "dash_length_contradicts_photo", [tid(a)], where,
                                       {"fill": fill, "photo_dash_length_m": round(m, 1), "dashes_measured": len(d)}, "medium"))
        y = s["yellow"]
        if y is not None and colour and colour != "yellow" and y > YELLOW_ABOVE and top >= 15:
            out.append(finding("Incorrect Attribute Value", "colour_contradicts_photo", [tid(a)], where,
                               {"lane_line_color": colour, "photo_yellowness": y, "photo_says": "yellow"}, "medium"))
        if y is not None and colour == "yellow" and y < WHITE_BELOW and top >= CONTRAST and s["paint"] >= 0.15:
            out.append(finding("Incorrect Attribute Value", "colour_contradicts_photo", [tid(a)], where,
                               {"lane_line_color": colour, "photo_yellowness": y, "photo_says": "not yellow"}, "medium"))
        if s["black"] is not None and s["dashes"] >= 3 and fc == "dashed":
            if colour == "white" and s["black"] < BLACK_BELOW:
                out.append(finding("Incorrect Attribute Value", "colour_contradicts_photo", [tid(a)], where,
                                   {"lane_line_color": colour, "photo_says": "black paint after each white dash (other)",
                                    "photo_black_after_white": s["black"], "dashes_measured": s["dashes"]}, "medium"))
            if colour == "other" and s["black"] > PLAIN_ABOVE:
                out.append(finding("Incorrect Attribute Value", "colour_contradicts_photo", [tid(a)], where,
                                   {"lane_line_color": colour, "photo_says": "plain white dashes, no black after them",
                                    "photo_black_after_white": s["black"], "dashes_measured": s["dashes"]}, "low"))
        # part of a solid line: 12 m or more mostly unpainted in the photos, and the LiDAR agrees
        if fc == "solid" and top >= CONTRAST:
            tp = thin_part(e, fixed)
            if tp and ev is not None:
                x = e["xy"]
                obs = ev.lookup(np.c_[x, np.zeros(len(x))])[0]
                lid = ev.paint_tree.query_ball_point(x, 0.35, return_length=True) >= 2
                m = np.zeros(len(x), bool); m[tp[0]:tp[1]] = True
                if (m & obs).sum() > 50 and (~m & obs).sum() > 50:
                    there, rest = float(lid[m & obs].mean()), float(lid[~m & obs].mean())
                    dashes = sum(8 <= t - s_ <= 45 for s_, t in runs(fixed[tp[0]:tp[1]]))
                    if rest - there >= 0.2 and there <= 0.75 and (dashes >= 3 or there <= 0.35):
                        out.append(finding("Incorrect Attribute Value", "part_of_solid_line_not_solid", [tid(a)],
                                           [*x[(tp[0] + tp[1]) // 2], where[2]],
                                           {"fill": fill, "from_m": round(tp[0] * STEP, 1), "to_m": round(tp[1] * STEP, 1),
                                            "line_length_m": round(len(x) * STEP, 1), "photo_dashes_there": dashes,
                                            "lidar_paint_there": round(there, 2), "lidar_paint_elsewhere": round(rest, 2)}, "low"))
    return out
