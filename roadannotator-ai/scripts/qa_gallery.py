#!/usr/bin/env python3
"""Draw a top-down crop around every QA finding so a reviewer can judge it in seconds.

Per crop (20 m x 20 m, north up, world coordinates of the label): LiDAR paint points (grey, darker = more likely
paint), road surface seen by the LiDAR (light dots), labelled lane lines (green), other boundaries (blue), the
flagged tracks (red), predicted lane lines (magenta, dashed).

Input: data/qa/<uuid>/findings.json (scripts/qa_checks.py run) plus the map, paint probabilities and prelabels.
Output: data/qa/<uuid>/findings_<page>.png, 12 crops per page, numbered as in findings.json (0-based).
Usage: python scripts/qa_gallery.py [uuid ...]            pages of 12 crops
       python scripts/qa_gallery.py --single [uuid ...]   one image per finding (crops/NNN.png) for the review page
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_road_maps import DATA  # noqa: E402

HALF = 10.0
PER_PAGE = 12


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    uuids = sys.argv[1:] or sorted(p.parent.name for p in (DATA / "qa").glob("*/findings.json"))
    for u in uuids:
        F = json.loads((DATA / "qa" / u / "findings.json").read_text(encoding="utf-8"))
        if not F:
            continue
        with np.load(DATA / "training_maps" / u / "map_3cm.npz") as z:
            xyz = z["xyz"]
        with np.load(DATA / "training_maps" / u / "lane_pred_3cm.npz") as z:
            prob = z["prob"].astype(np.float32)
        paint = prob >= 0.5
        P, pp = xyz[paint, :2], prob[paint]
        R = xyz[::25, :2]
        anns = json.loads((DATA / "training_labels" / u / "label.json").read_text(encoding="utf-8"))["attributes"]["frames"][0]["annotations"]
        pred = json.loads((DATA / "prelabels" / u / "lane_lines.json").read_text(encoding="utf-8"))["lines"]
        for page in range(0, len(F), PER_PAGE):
            chunk = F[page:page + PER_PAGE]
            cols = 4
            rows = int(np.ceil(len(chunk) / cols))
            fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.4 * rows), squeeze=False)
            for ax in axes.ravel():
                ax.axis("off")
            for k, f in enumerate(chunk):
                ax = axes.ravel()[k]
                ax.axis("on")
                cx, cy = f["position"][:2]
                box = lambda Q: (np.abs(Q[:, 0] - cx) < HALF) & (np.abs(Q[:, 1] - cy) < HALF)
                m = box(R)
                ax.scatter(R[m, 0], R[m, 1], s=0.3, c="0.88", lw=0, rasterized=True)
                m = box(P)
                ax.scatter(P[m, 0], P[m, 1], s=0.6, c=pp[m], cmap="Greys", vmin=0.2, vmax=1, lw=0, rasterized=True)
                for a in anns:
                    if a.get("type") != "polyline":
                        continue
                    pts = np.asarray(a["points"], float)
                    flagged = a.get("track_id", a["id"]) in f["tracks"]
                    color = "red" if flagged else "tab:green" if a["category_id"] == 40 else "tab:blue" if a["category_id"] in (37, 38, 39) else None
                    if color is None and not flagged:
                        if a["category_id"] == 44:
                            ax.plot(pts[:, 0], pts[:, 1], color="0.6", lw=0.6, ls=":")
                        continue
                    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=2.0 if flagged else 1.0, alpha=0.9)
                for p in pred:
                    pts = np.asarray(p["points"], float)
                    ax.plot(pts[:, 0], pts[:, 1], color="m", lw=0.8, ls="--", alpha=0.8)
                ax.plot(cx, cy, marker="x", color="red", ms=8)
                ax.set_xlim(cx - HALF, cx + HALF); ax.set_ylim(cy - HALF, cy + HALF); ax.set_aspect("equal")
                ax.tick_params(labelsize=6)
                ev = ", ".join(f"{k2}={v}" for k2, v in f["evidence"].items() if k2 not in ("start", "end"))
                ax.set_title(f"#{page + k} {f['issue_tag']}\n{f['check']} {f['tracks']} [{f['confidence']}]\n{ev}", fontsize=6.5)
            fig.suptitle(f"{u[:8]} QA findings {page}-{page + len(chunk) - 1}: grey = paint, green = lane lines, blue = "
                         f"curbs/edges/barriers, red = flagged, magenta dashed = predicted, dotted = lane centres", fontsize=9)
            fig.tight_layout()
            out = DATA / "qa" / u / f"findings_{page // PER_PAGE:02d}.png"
            fig.savefig(out, dpi=100)
            plt.close(fig)
        print(f"{u[:8]}: {len(F)} findings -> {int(np.ceil(len(F) / PER_PAGE))} pages", flush=True)




# ---- one image per finding, for the review page (scripts/qa_review_page.py)

def single_crops(u):
    """data/qa/<uuid>/crops/NNN.png: top-down crop plus, for findings on a track, the height of the flagged line and
    of the road under it along the line."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.spatial import cKDTree
    F = json.loads((DATA / "qa" / u / "findings.json").read_text(encoding="utf-8"))
    out = DATA / "qa" / u / "crops"
    out.mkdir(parents=True, exist_ok=True)
    with np.load(DATA / "training_maps" / u / "map_3cm.npz") as z:
        xyz = z["xyz"]
    with np.load(DATA / "training_maps" / u / "lane_pred_3cm.npz") as z:
        prob = z["prob"].astype(np.float32)
    anns = json.loads((DATA / "training_labels" / u / "label.json").read_text(encoding="utf-8"))["attributes"]["frames"][0]["annotations"]
    byt = {a.get("track_id", a["id"]): a for a in anns}
    pred = json.loads((DATA / "prelabels" / u / "lane_lines.json").read_text(encoding="utf-8"))["lines"]
    for i, f in enumerate(F):
        cx, cy = f["position"][:2]
        near = np.flatnonzero((np.abs(xyz[:, 0] - cx) < HALF + 15) & (np.abs(xyz[:, 1] - cy) < HALF + 15))
        Q, pq = xyz[near].astype(np.float64), prob[near]
        # outlines (road segments, crosswalks) are drawn closed, and only when they are the flagged object
        closed = lambda a: {**a, "points": list(a["points"]) + [a["points"][0]]} if a.get("type") == "polygon" else a
        flagged = [closed(byt[t]) for t in f["tracks"] if t in byt and byt[t].get("points")]
        fig = plt.figure(figsize=(9.6, 5.2))
        ax = fig.add_axes([0.05, 0.08, 0.5, 0.86])
        inb = (np.abs(Q[:, 0] - cx) < HALF) & (np.abs(Q[:, 1] - cy) < HALF)
        ax.scatter(Q[inb][::6, 0], Q[inb][::6, 1], s=0.3, c="0.86", lw=0, rasterized=True)
        m = inb & (pq >= 0.5)
        ax.scatter(Q[m, 0], Q[m, 1], s=0.8, c=pq[m], cmap="Greys", vmin=0.2, vmax=1, lw=0, rasterized=True)
        for a in anns:
            if a.get("type") != "polyline" and not (a.get("points") and a.get("track_id", a["id"]) in f["tracks"]):
                continue
            pts = np.asarray(closed(a)["points"], float)
            fl = a.get("track_id", a["id"]) in f["tracks"]
            c = "red" if fl else {40: "tab:green", 37: "tab:blue", 38: "tab:blue", 39: "tab:blue", 44: "0.6"}.get(a["category_id"])
            if c:
                ax.plot(pts[:, 0], pts[:, 1], color=c, lw=2.2 if fl else 1.0, ls=":" if a["category_id"] == 44 and not fl else "-")
        for p in pred:
            pts = np.asarray(p["points"], float)
            ax.plot(pts[:, 0], pts[:, 1], color="m", lw=0.8, ls="--", alpha=0.8)
        ax.plot(cx, cy, marker="x", color="red", ms=9, mew=2)
        ax.set_xlim(cx - HALF, cx + HALF); ax.set_ylim(cy - HALF, cy + HALF); ax.set_aspect("equal")
        ax.tick_params(labelsize=7); ax.set_title("top-down, 20 m (world x/y, metres)", fontsize=8)
        ax2 = fig.add_axes([0.62, 0.12, 0.36, 0.78])
        if flagged:
            allp = np.vstack([np.asarray(a["points"], float) for a in flagged])
            lo, hi = allp[:, :2].min(0) - 1, allp[:, :2].max(0) + 1
            sel = np.flatnonzero((xyz[:, 0] > lo[0]) & (xyz[:, 0] < hi[0]) & (xyz[:, 1] > lo[1]) & (xyz[:, 1] < hi[1]))
            ground = xyz[sel].astype(np.float64)
            ground = ground[np.abs(ground[:, 2] - np.median(allp[:, 2])) < 3]
            tree = cKDTree(ground[:, :2]) if len(ground) else cKDTree(np.zeros((1, 2)) + 1e9)
            for a in flagged:
                p = np.asarray(a["points"], float)
                seg = [np.linspace(s, e, max(2, int(np.hypot(*(e - s)[:2]) / 0.25))) for s, e in zip(p[:-1], p[1:])]
                S = np.vstack(seg)
                d = np.r_[0, np.cumsum(np.hypot(*np.diff(S[:, :2], axis=0).T))]
                gz = np.full(len(S), np.nan)
                for k, idx in enumerate(tree.query_ball_point(S[:, :2], 0.15)):
                    if len(idx) >= 3 and len(ground):
                        gz[k] = np.percentile(ground[idx, 2], 20)
                ax2.plot(d, S[:, 2], color="red", lw=1.6, label=f"track {a.get('track_id', a['id'])} (label)")
                ax2.plot(d, gz, ".", color="0.35", ms=2, label="road under it (LiDAR)")
            ax2.set_xlabel("metres along the flagged line", fontsize=8); ax2.set_ylabel("height (m)", fontsize=8)
            ax2.legend(fontsize=7, loc="best"); ax2.tick_params(labelsize=7)
            ax2.set_title("height along the flagged line", fontsize=8)
        else:
            ax2.axis("off")
            ax2.text(0.0, 0.5, "The flagged object is a box." if f["tracks"] else "No labelled track: the magenta dashed line\nnear the red x is the unlabelled paint.",
                     fontsize=9, va="center")
        fig.savefig(out / f"{i:03d}.png", dpi=90)
        plt.close(fig)
    print(f"{u[:8]}: {len(F)} crops", flush=True)


if __name__ == "__main__":
    if "--single" in sys.argv:
        sys.argv.remove("--single")
        for uu in sys.argv[1:] or sorted(p.parent.name for p in (DATA / "qa").glob("*/findings.json")):
            single_crops(uu)
    else:
        main()
