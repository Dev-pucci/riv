#!/usr/bin/env python3
"""Turn the predicted lane lines into a draft label a person can correct: lane lines with fill and colour, lane centres
between them, and the links. Nothing is uploaded; the file has the same layout as a real label.

Steps
  1. Drop stray lines: of two lines closer than MIN_GAP_M the better supported one stays (lanes are wider than that;
     double lines are one object in the verified labels).
  2. Fill from how much of the paint lies in long unbroken stretches, splitting a line where that changes. Then the
     top-down photo picture (scripts/photo_lines.py), where it shows the line clearly, overrides solid/dashed, tells
     short dashes from ordinary ones, and sets the colour: yellow, white, or other (black paint after each white dash).
     Where the photos are unclear the colour stays blank, because a wrong value is worse than none.
  3. A lane centre is drawn midway wherever two neighbouring lines are LANE_M apart, in the direction the car drove.
     Lanes on the far side of a yellow line are left out because their direction is not known.
  4. Links both ways, by the rules every verified label follows: side relative to the centre's direction, passable "no"
     for solid lines and "yes" for dashed.

Outputs: data/prelabels/<uuid>/draft_label.json, draft_report.json (scores against the verified label, labelled area only)
Usage: python scripts/make_draft_label.py [uuid ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_road_maps import DATA, pose  # noqa: E402
from camera_colour import line_key, measure  # noqa: E402
from fit_lane_lines import Path2D  # noqa: E402
import photo_lines  # noqa: E402
from qa_checks import COLOUR_N, LANE, SAMPLE, VLC, YELLOW, ZONE, Evidence, anns_of, fill_class, load_label, runs, sample_line  # noqa: E402
from tag_lane_points import in_polygon  # noqa: E402

MIN_GAP_M = 1.5
LANE_M = (2.7, 4.6)
MIN_CENTRE_M = 15.0
STEP = 1.0
SOLID_LONG = 0.45      # share of the paint in stretches of 6 m or more
HALF_M = 20.0          # judged over this far either side
MIN_PIECE_M = 25.0     # shorter changes are taken as worn or hidden paint


def pattern(points, ev, everywhere):
    """[(start share, end share, "solid" or "dashed")] along the line, split where the paint changes for good."""
    e = ev.line(points, everywhere)
    q, obs = e["paint"].copy(), e["obs"]
    for s, t in runs(~q, 1):
        if t - s <= 2 and s > 0 and t < len(q):
            q[s:t] = True
    paint, long = np.zeros(len(q)), np.zeros(len(q))
    for s, t in runs(q & obs, 4):
        paint[s:t] = 1
        long[s:t] = (t - s) * SAMPLE >= 6
    w = np.ones(int(2 * HALF_M / SAMPLE))
    seen, lng = (np.convolve(np.pad(x, len(w)), w, "same")[len(w):-len(w)] for x in (paint, long))
    solid = lng > SOLID_LONG * np.maximum(seen, 1e-9)
    while True:                                                  # absorb the shortest short piece into its neighbours
        cut = np.r_[0, np.flatnonzero(np.diff(solid)) + 1, len(solid)]
        size = np.diff(cut)
        if len(size) == 1 or size.min() * SAMPLE >= MIN_PIECE_M:
            break
        k = int(np.argmin(size))
        solid[cut[k]:cut[k + 1]] ^= True
    return [(x / len(solid), y / len(solid), "solid" if solid[x] else "dashed") for x, y in zip(cut[:-1], cut[1:])]


def photo_says(pm, points, colour, fill):
    """Colour and dash type from the top-down photo picture, only where it is clear (thresholds of photo_lines)."""
    e = pm.line(points) if pm is not None else None
    s = photo_lines.summary(e)
    if s is None:
        return colour, fill
    _, fixed, top = photo_lines.painted(e)
    if s["yellow"] is not None and s["yellow"] > photo_lines.YELLOW_ABOVE and top >= 15:
        return "yellow", fill
    if top >= photo_lines.CONTRAST and 0.12 <= s["paint"] <= 0.42 and s["longest_m"] < 5 and s["gaps_2m"] >= 3:
        fill = "dashed"
    elif top >= 20 and s["paint"] >= 0.6 and s["longest_m"] >= 6:
        fill = "solid"
    if fill == "dashed":
        d = photo_lines.dash_lengths(e, fixed)
        if len(d) >= 4 and np.median(d) <= photo_lines.SHORT_DASH_M:
            fill = "short_dashed"
    if colour is None and top >= photo_lines.CONTRAST and s["yellow"] is not None and s["yellow"] < photo_lines.WHITE_BELOW:
        if fill != "solid" and s["black"] is not None and (
                (s["dashes"] >= 3 and s["black"] < photo_lines.BLACK_BELOW) or (s["dashes"] >= 2 and s["black"] < -15)):
            colour = "other"
        elif fill == "solid" or (s["black"] is not None and s["dashes"] >= 3 and s["black"] > photo_lines.PLAIN_ABOVE):
            colour = "white"
    return colour, fill


def draft(uuid):
    sample = json.loads((DATA / "training_labels" / uuid / "sample.json").read_text(encoding="utf-8"))
    frames = sample["attributes"]["frames"]
    path, ev = Path2D(np.array([pose(f)[0] for f in frames])), Evidence(uuid)
    raw = json.loads((DATA / "prelabels" / uuid / "lane_lines.json").read_text(encoding="utf-8"))["lines"]
    # positions on a common grid along the car's path
    lines = []
    for r in raw:
        P = np.asarray(r["points"], float)
        s, l = path.to_sl(P)
        o = np.argsort(s)
        lines.append({"P": P, "s": s[o], "l": l[o], "z": P[o, 2], "weight": r["confidence"] * r["support_slices"]})
    s0, s1 = min(x["s"][0] for x in lines), max(x["s"][-1] for x in lines)
    grid = np.arange(np.floor(s0), np.ceil(s1) + STEP, STEP)
    for x in lines:
        x["g"] = np.where((grid >= x["s"][0]) & (grid <= x["s"][-1]), np.interp(grid, x["s"], x["l"]), np.nan)
        x["gz"] = np.interp(grid, x["s"], x["z"])
    kept = []
    for x in sorted(lines, key=lambda x: -x["weight"]):
        clash = np.zeros(len(grid), bool)
        for k in kept:
            clash |= np.nan_to_num(np.abs(x["g"] - k["g"]), nan=9) < MIN_GAP_M
        x["g"] = np.where(clash, np.nan, x["g"])
        ok = runs(np.isfinite(x["g"]), 8)
        for a, b in ok:
            g = np.full(len(grid), np.nan); g[a:b] = x["g"][a:b]
            kept.append({**x, "g": g})
    lo, hi = ev.base - 10, ev.base + 2000
    everywhere = [[lo[0], lo[1], 0], [hi[0], lo[1], 0], [hi[0], hi[1], 0], [lo[0], hi[1], 0]]
    anns, links = [], []

    def add(cat, pts, attributes):
        i = len(anns) + 1
        anns.append({"id": i, "track_id": i, "category_id": cat, "type": "polyline", "is_keyframe": True,
                     "points": np.round(pts, 3).tolist(), "attributes": attributes})
        return i
    pieces = []
    for x in kept:
        m = np.flatnonzero(np.isfinite(x["g"]))
        world = lambda i: np.c_[path.to_xy(grid[i], x["g"][i]), x["gz"][i]].round(3).tolist()
        for a, b, fill in pattern(world(m), ev, everywhere):
            i = m[int(round(a * (len(m) - 1))):int(round(b * (len(m) - 1))) + 1]
            g = np.full(len(grid), np.nan); g[i] = x["g"][i]
            pieces.append({**x, "g": g, "points": world(i), "fill": fill})
    kept = pieces
    colours = measure(uuid, [x["points"] for x in kept], ev, everywhere)
    pm = photo_lines.PhotoMap(uuid) if (DATA / "qa" / uuid / "photo_map.npz").exists() else None
    for x in kept:
        v, n = colours.get(line_key(x["points"]), [None, 0])
        x["colour"] = "yellow" if n >= COLOUR_N and v > YELLOW else None
        x["colour"], x["fill"] = photo_says(pm, x["points"], x["colour"], x["fill"])
        x["id"] = add(LANE, x["points"], {"external_uuid": None, "lane_line_fill": x["fill"], "lane_line_color": x["colour"],
                                         "lane_line_botts_dot": "no", "lane_line_estimation": "no"})
    # lane centres between neighbours
    G = np.array([x["g"] for x in kept])
    lanes = {}
    for j in range(len(grid)):
        here = sorted((G[i, j], i) for i in np.flatnonzero(np.isfinite(G[:, j])))
        yl = [l for l, i in here if kept[i]["colour"] == "yellow"]
        left = min((l for l in yl if l > 0), default=np.inf)
        right = max((l for l in yl if l < 0), default=-np.inf)
        for (a, ia), (b, ib) in zip(here, here[1:]):        # a lies to the right of b
            if LANE_M[0] <= b - a <= LANE_M[1] and right <= (a + b) / 2 <= left:
                lanes.setdefault((ia, ib), np.full(len(grid), np.nan))[j] = (a + b) / 2
    for (ia, ib), c in lanes.items():
        for a, b in runs(np.isfinite(c), int(MIN_CENTRE_M / STEP)):
            pts = np.c_[path.to_xy(grid[a:b], c[a:b]), (kept[ia]["gz"][a:b] + kept[ib]["gz"][a:b]) / 2]
            i = add(VLC, pts, {"external_uuid": None, "vlc_dot": "uni-directional", "vlc_conditional_type": ["none"],
                               "temporary": "no", "estimation": "no"})
            for side, k in (("right", ia), ("left", ib)):
                at = {"lane_line_passable": "no" if kept[k]["fill"] == "solid" else "yes", "lane_line_side": side}
                links += [{"from_id": f, "to_id": t, "attributes": dict(at), "frames": None}
                          for f, t in ((i, kept[k]["id"]), (kept[k]["id"], i))]
    label = {"draft": "made by scripts/make_draft_label.py; not checked by a person",
             "attributes": {"format_version": load_label(uuid)["attributes"].get("format_version"),
                            "frames": [{"format_version": None, "annotations": anns, "timestamp": f.get("timestamp")} for f in frames],
                            "links": links}}
    (DATA / "prelabels" / uuid / "draft_label.json").write_text(json.dumps(label), encoding="utf-8")
    return anns, links


def near(A, B, tol):
    if not len(A) or not len(B):
        return np.zeros(len(A), bool)
    return cKDTree(B[:, :2]).query(A[:, :2])[0] < tol


def score(uuid, anns):
    truth = anns_of(load_label(uuid))
    zone = next(a["points"] for a in truth if a["category_id"] == ZONE)

    def pts(objs):
        S = [sample_line(a["points"])[0] for a in objs]
        S = np.vstack([s for s in S if len(s)]) if S else np.empty((0, 3))
        return S[in_polygon(S, zone)] if len(S) else S
    out = {}
    for name, cat, tol in (("lane_line", LANE, 0.2), ("lane_centre", VLC, 0.3)):
        T, D = pts([a for a in truth if a["category_id"] == cat]), pts([a for a in anns if a["category_id"] == cat])
        out[name] = {"found": round(float(near(T, D, tol).mean()), 2), "correct": round(float(near(D, T, tol).mean()), 2) if len(D) else None,
                     "tolerance_m": tol, "drafted": sum(a["category_id"] == cat for a in anns), "verified": sum(a["category_id"] == cat for a in truth)}
    # attributes, by length, where a drafted line lies on a verified one
    lines = [a for a in truth if a["category_id"] == LANE]
    S = [sample_line(a["points"])[0] for a in lines]
    tree, owner = cKDTree(np.vstack(S)[:, :2]), np.repeat(np.arange(len(S)), [len(s) for s in S])
    tally = {"fill": [0, 0], "fill_exact": [0, 0], "colour": [0, 0], "colour_left_blank": 0}
    for a in anns:
        if a["category_id"] != LANE:
            continue
        d, i = tree.query(sample_line(a["points"])[0][:, :2])
        hit = owner[i[d < 0.2]]
        if len(hit) < 20:
            continue
        for t in np.unique(hit):
            n, v = int((hit == t).sum()), lines[t]["attributes"]
            tally["fill"][0] += n * (fill_class(lines[t]) == fill_class(a)); tally["fill"][1] += n
            tally["fill_exact"][0] += n * (v.get("lane_line_fill") == a["attributes"]["lane_line_fill"]); tally["fill_exact"][1] += n
            if a["attributes"]["lane_line_color"] is None:
                tally["colour_left_blank"] += n
            elif v["lane_line_color"] in ("yellow", "white", "other"):
                tally["colour"][0] += n * (v["lane_line_color"] == a["attributes"]["lane_line_color"]); tally["colour"][1] += n
    out["fill_correct"] = round(tally["fill"][0] / max(tally["fill"][1], 1), 2)
    out["fill_exact_correct"] = round(tally["fill_exact"][0] / max(tally["fill_exact"][1], 1), 2)
    out["colour_correct"] = round(tally["colour"][0] / max(tally["colour"][1], 1), 2)
    out["colour_left_blank"] = round(tally["colour_left_blank"] / max(tally["fill"][1], 1), 2)
    return out


def main():
    for u in sys.argv[1:] or sorted(p.name for p in (DATA / "prelabels").iterdir() if (p / "lane_lines.json").exists()):
        anns, links = draft(u)
        raw = [{"category_id": LANE, "points": l["points"], "attributes": {"lane_line_fill": l["fill_guess"], "lane_line_color": None}}
               for l in json.loads((DATA / "prelabels" / u / "lane_lines.json").read_text(encoding="utf-8"))["lines"]]
        rep = {"before": score(u, raw), "draft": score(u, anns), "links": len(links)}
        (DATA / "prelabels" / u / "draft_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        print(u[:8], "BEFORE", json.dumps(rep["before"]["lane_line"]), "fill", rep["before"]["fill_correct"])
        print(u[:8], "DRAFT ", json.dumps(rep["draft"]), "links", len(links), flush=True)


if __name__ == "__main__":
    main()
