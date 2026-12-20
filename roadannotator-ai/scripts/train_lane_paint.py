#!/usr/bin/env python3
"""Leave-one-out training and evaluation of a lane-paint detector on the combined road maps.

For each map point (3 cm voxel) it computes ~15 features, trains gradient-boosted trees on three samples and tests on
the fourth, for every choice of held-out sample. It answers: how well would this pre-label lane paint on a sequence it
has never seen, and what does it add over reflectance alone?

Inputs (git-ignored, under data/):
  training_maps/<uuid>/map_3cm.npz, lane_tags_3cm.npz     scripts/build_road_maps.py, scripts/tag_lane_points.py
  training_labels/<uuid>/sample.json, label.json           ego poses; verified label (other markings, labelled area)

Features per map point
  reflectance rank (per LiDAR, see build_road_maps.py), raw reflectance and intensity (mean, max), log point count,
  height above local ground (10th percentile height of its 0.5 m cell), and from a 5 cm top-down image of
  near-ground points: smoothed rank, contrast against the surrounding road at 0.5 m and 1.5 m, a thin-bright-stripe
  (ridge) response at 10 cm and 20 cm scale, ground point density, and distance from the vehicle's path.

Training rows per sample: up to 250k paint, 250k not-paint within 2 m of a lane line (hard), 250k other not-paint,
weighted back to their true frequencies so probabilities match the real paint share.

Outputs
  data/models/lane_paint/fold_<held-out uuid>.joblib     model trained without that sample
  data/training_maps/<uuid>/lane_pred_3cm.npz           paint probability for every map point, from the model that
                                                        never saw that sample
  data/models/lane_paint/report.json                    metrics per held-out sample

Usage: python scripts/train_lane_paint.py            (needs scikit-learn, scipy, joblib: scripts/requirements-ml.txt)
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from scipy import ndimage
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_road_maps import DATA, pose  # noqa: E402
from tag_lane_points import CAT, in_polygon, nearest_line  # noqa: E402

OUT = DATA / "models" / "lane_paint"
GROUND_CELL = 0.5      # metres
GROUND_BAND = 0.15     # points within this of the local ground make the top-down image
BEV = 0.05             # metres per top-down pixel
TILE, MARGIN = 1024, 64
EGO_CELL = 0.5
PER_STRATUM = 250_000
THRESHOLD = 0.5
OTHER_PAINT = {22: "crosswalk", 24: "painted_median", 29: "arrow_marking", 30: "lane_type_marking",
               41: "stop_limit_line"}
EDGES = {37: "road_edge", 38: "curb"}
FEATURES = ["refl_rank", "refl_mean", "refl_max", "int_mean", "int_max", "log_count", "height_above_ground",
            "bev_rank", "contrast_0.5m", "contrast_1.5m", "ridge_10cm", "cross_10cm", "ridge_20cm", "ground_density",
            "dist_to_path"]


def log(*a):
    print(*a, flush=True)


def ground_height(xyz):
    cell = np.floor(xyz[:, :2] / GROUND_CELL).astype(np.int64)
    cell -= cell.min(0)
    key = cell[:, 0] * (int(cell[:, 1].max()) + 1) + cell[:, 1]
    order = np.lexsort((xyz[:, 2], key))
    k = key[order]
    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    counts = np.diff(np.r_[starts, len(k)])
    gz = xyz[order[starts + (0.1 * (counts - 1)).astype(np.int64)], 2]
    cell_of = np.empty(len(k), np.int64)
    cell_of[order] = np.repeat(np.arange(len(starts)), counts)
    return xyz[:, 2] - gz[cell_of]


def nconv(S, C, sigma):
    """Normalised convolution: smoothed mean of a sparse image (sum S, count C)."""
    t = min(4.0, (MARGIN - 2) / sigma)
    return ndimage.gaussian_filter(S, sigma, truncate=t) / np.maximum(ndimage.gaussian_filter(C, sigma, truncate=t), 1e-6)


def hessian_eigs(I, sigma):
    hxx = ndimage.gaussian_filter(I, sigma, order=(2, 0))
    hyy = ndimage.gaussian_filter(I, sigma, order=(0, 2))
    hxy = ndimage.gaussian_filter(I, sigma, order=(1, 1))
    half_tr, root = (hxx + hyy) / 2, np.sqrt(((hxx - hyy) / 2) ** 2 + hxy ** 2)
    return (half_tr - root) * sigma ** 2, (half_tr + root) * sigma ** 2      # lambda_min, lambda_max (scale-normalised)


def bev_features(xyz, rank, hag):
    """Top-down image features, computed tile by tile; returns (n, 7) float32 in FEATURES[7:14] order."""
    out = np.zeros((len(xyz), 7), np.float32)
    pix = np.floor(xyz[:, :2] / BEV).astype(np.int64)
    pix -= pix.min(0) - MARGIN
    tile = pix // TILE
    ground = np.abs(hag) < GROUND_BAND
    ntx = int(tile[:, 1].max()) + 1
    tkey = tile[:, 0] * ntx + tile[:, 1]
    order = np.argsort(tkey, kind="stable")
    sk = tkey[order]
    uniq, starts = np.unique(sk, return_index=True)
    ends = np.r_[starts[1:], len(sk)]
    members = {int(u): order[s:e] for u, s, e in zip(uniq, starts, ends)}
    W = TILE + 2 * MARGIN
    for n, (u, idx) in enumerate(members.items()):
        tx, ty = divmod(u, ntx)
        x0, y0 = tx * TILE - MARGIN, ty * TILE - MARGIN
        near = np.concatenate([members.get((tx + dx) * ntx + ty + dy, np.empty(0, np.int64))
                               for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                               if 0 <= ty + dy < ntx])
        g = near[ground[near]]
        gx, gy = pix[g, 0] - x0, pix[g, 1] - y0
        inside = (gx >= 0) & (gx < W) & (gy >= 0) & (gy < W)
        flat = gx[inside] * W + gy[inside]
        S = np.bincount(flat, rank[g][inside], W * W).reshape(W, W)
        C = np.bincount(flat, None, W * W).reshape(W, W).astype(np.float64)
        r1, r10, r30 = nconv(S, C, 1), nconv(S, C, 10), nconv(S, C, 30)
        covered = ndimage.gaussian_filter(C, 1) > 0.05
        I = np.where(covered, r1, r10)
        lmin2, lmax2 = hessian_eigs(I, 2)
        lmin4, _ = hessian_eigs(I, 4)
        dens = ndimage.gaussian_filter(C, 5)
        px, py = pix[idx, 0] - x0, pix[idx, 1] - y0
        out[idx] = np.stack([r1[px, py], r1[px, py] - r10[px, py], r1[px, py] - r30[px, py],
                             np.maximum(-lmin2[px, py], 0), lmax2[px, py], np.maximum(-lmin4[px, py], 0),
                             dens[px, py]], 1)
    return out


def path_distance(xyz, ego):
    """Horizontal distance from each point to the vehicle's path (0.5 m grid distance transform)."""
    seg = [a + (b - a) * t for a, b in zip(ego[:-1], ego[1:]) for t in np.linspace(0, 1, 20, endpoint=False)]
    track = np.asarray(seg + [ego[-1]])[:, :2]
    lo = np.minimum(xyz[:, :2].min(0), track.min(0)) - 1
    cp = np.floor((xyz[:, :2] - lo) / EGO_CELL).astype(np.int64)
    ct = np.floor((track - lo) / EGO_CELL).astype(np.int64)
    shape = np.maximum(cp.max(0), ct.max(0)) + 1
    grid = np.ones(shape, bool)
    grid[ct[:, 0], ct[:, 1]] = False
    d = ndimage.distance_transform_edt(grid, sampling=EGO_CELL).astype(np.float32)
    return d[cp[:, 0], cp[:, 1]]


def features(uuid):
    t0 = time.time()
    with np.load(DATA / "training_maps" / uuid / "map_3cm.npz") as z:
        xyz = z["xyz"].astype(np.float64)
        cols = [z["reflectance_rank"], z["reflectance_mean"], z["reflectance_max"], z["intensity_mean"],
                z["intensity_max"], np.log1p(z["count"].astype(np.float32))]
    sample = json.loads((DATA / "training_labels" / uuid / "sample.json").read_text(encoding="utf-8"))
    ego = np.array([pose(f)[0] for f in sample["attributes"]["frames"]])
    hag = ground_height(xyz)
    X = np.empty((len(xyz), len(FEATURES)), np.float32)
    for j, c in enumerate(cols):
        X[:, j] = c
    X[:, 6] = hag
    X[:, 7:14] = bev_features(xyz, cols[0].astype(np.float64), hag)
    X[:, 14] = path_distance(xyz, ego)
    log(f"  features {uuid[:8]}: {len(X) / 1e6:.1f} M points x {X.shape[1]} in {time.time() - t0:.0f} s")
    return xyz, hag, X


def training_rows(uuid, X, rng):
    with np.load(DATA / "training_maps" / uuid / "lane_tags_3cm.npz") as z:
        label, dist = z["label"], z["lane_dist"].astype(np.float32)
    strata = [label == 1, (label == 0) & (dist < 1.99), (label == 0) & (dist >= 1.99)]
    rows, y, w = [], [], []
    for k, m in enumerate(strata):
        idx = np.flatnonzero(m)
        pick = rng.choice(idx, min(PER_STRATUM, len(idx)), replace=False) if len(idx) else idx
        rows.append(pick); y.append(np.full(len(pick), k == 0)); w.append(np.full(len(pick), len(idx) / max(len(pick), 1)))
    rows = np.concatenate(rows)
    return X[rows], np.concatenate(y), np.concatenate(w).astype(np.float32)


def line_coverage(uuid, xyz, hag, prob, lane, zone):
    """Share of observed lane-line length (inside the labelled area, where the LiDAR saw ground) with predicted paint
    within ~10 cm, overall and per fill type."""
    q = 0.1
    base = xyz[:, :2].min(0) - 1

    def keys(P):
        c = np.floor((P[:, :2] - base) / q).astype(np.int64)
        return c[:, 0] * (1 << 24) + c[:, 1]
    seen = np.unique(keys(xyz[np.abs(hag) < GROUND_BAND]))
    hit = np.unique(keys(xyz[prob >= THRESHOLD]))
    res = {}
    for a in lane:
        if a.get("attributes", {}).get("lane_line_estimation") == "yes":
            continue
        p = np.asarray(a["points"], float)
        s = np.concatenate([np.linspace(u, v, max(2, int(np.hypot(*(v - u)[:2]) / 0.25) + 1)) for u, v in zip(p[:-1], p[1:])])
        s = s[in_polygon(s, zone)]
        if not len(s):
            continue
        k = keys(s)
        nb = np.stack([k + dx * (1 << 24) + dy for dx in (-1, 0, 1) for dy in (-1, 0, 1)], 1)
        member = lambda arr: np.isin(nb, arr).any(1)
        obs, det = member(seen), member(hit)
        fill = a.get("attributes", {}).get("lane_line_fill", "unknown")
        r = res.setdefault(fill, [0, 0])
        r[0] += int(obs.sum()); r[1] += int((obs & det).sum())
    tot = [sum(v[0] for v in res.values()), sum(v[1] for v in res.values())]
    return {"all": round(tot[1] / tot[0], 3) if tot[0] else None,
            **{f: round(v[1] / v[0], 3) if v[0] else None for f, v in sorted(res.items())}}


def false_positive_sources(xyz, fp, anns):
    """Of the predicted-paint points labelled not-paint, how many sit on other markings or on curbs/road edges."""
    P = xyz[fp]
    if not len(P):
        return {}
    out, claimed = {}, np.zeros(len(P), bool)
    for groups in (OTHER_PAINT, EDGES):
        for cid, name in groups.items():
            m = np.zeros(len(P), bool)
            for a in (x for x in anns if x["category_id"] == cid):
                pts = np.asarray(a["points"], float)
                if a.get("type") == "polygon":
                    m |= in_polygon(P, pts)
                    pts = np.vstack([pts, pts[:1]])
                d, _, _ = nearest_line(P, [pts])
                m |= d < 0.2
            m &= ~claimed
            claimed |= m
            out[name] = int(m.sum())
    out["elsewhere"] = int((~claimed).sum())
    return out


def evaluate(uuid, model, xyz, hag, X):
    with np.load(DATA / "training_maps" / uuid / "lane_tags_3cm.npz") as z:
        label = z["label"]
    prob = np.concatenate([model.predict_proba(X[i:i + 4_000_000])[:, 1] for i in range(0, len(X), 4_000_000)])
    np.savez_compressed(DATA / "training_maps" / uuid / "lane_pred_3cm.npz", prob=prob.astype(np.float16),
                        params=json.dumps({"model": f"fold_{uuid}.joblib", "features": FEATURES}))
    lab = json.loads((DATA / "training_labels" / uuid / "label.json").read_text(encoding="utf-8"))
    anns = lab["attributes"]["frames"][0]["annotations"]
    lane = [a for a in anns if a["category_id"] == CAT["lane_line"] and a.get("type") == "polyline"]
    zone = np.vstack([np.asarray(a["points"], float) for a in anns if a["category_id"] == CAT["ground_return_label_zone"]][:1])

    m = label != 255
    y, p = label[m] == 1, prob[m]
    r = {"points_scored": int(m.sum()), "paint_share": round(float(y.mean()), 4)}
    for name, s in (("model", p), ("reflectance_rank_only", X[m, 0]), ("contrast_1.5m_only", X[m, 9])):
        r[name] = {"auc": round(roc_auc_score(y, s), 3), "average_precision": round(average_precision_score(y, s), 3)}
    pred = p >= THRESHOLD
    tp, fp_n, fn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum())
    prec, rec = tp / max(tp + fp_n, 1), tp / max(tp + fn, 1)
    r["at_threshold"] = {"threshold": THRESHOLD, "precision": round(prec, 3), "recall": round(rec, 3),
                         "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 3)}
    order = np.argsort(-p, kind="stable")
    ctp = np.cumsum(y[order]); k = np.arange(1, len(order) + 1)
    f1 = 2 * ctp / (k + y.sum())
    b = int(f1.argmax())
    r["best_f1_oracle"] = {"threshold": round(float(p[order[b]]), 3), "f1": round(float(f1[b]), 3)}
    r["lane_line_length_found"] = line_coverage(uuid, xyz, hag, prob, lane, zone)
    fp_idx = np.flatnonzero(m)[pred & ~y]
    r["false_paint_points_by_place"] = false_positive_sources(xyz, fp_idx, anns)
    return r


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    uuids = sorted(p.name for p in (DATA / "training_maps").iterdir() if (p / "lane_tags_3cm.npz").exists())
    rng = np.random.default_rng(0)
    log("1/3 features and training rows")
    rows = {}
    for u in uuids:
        _, _, X = features(u)
        rows[u] = training_rows(u, X, rng)
        del X
    log("2/3 leave-one-out training")
    for held in uuids:
        t0 = time.time()
        Xt = np.concatenate([rows[u][0] for u in uuids if u != held])
        yt = np.concatenate([rows[u][1] for u in uuids if u != held])
        wt = np.concatenate([rows[u][2] for u in uuids if u != held])
        model = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=200,
                                               l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                                               n_iter_no_change=20, random_state=0)
        model.fit(Xt, yt, sample_weight=wt)
        joblib.dump(model, OUT / f"fold_{held}.joblib")
        log(f"  without {held[:8]}: {len(yt):,} rows, {model.n_iter_} trees, {time.time() - t0:.0f} s")
    log("3/3 evaluation on each held-out sample")
    report = {"features": FEATURES, "threshold": THRESHOLD, "samples": {}}
    for u in uuids:
        t0 = time.time()
        xyz, hag, X = features(u)
        r = evaluate(u, joblib.load(OUT / f"fold_{u}.joblib"), xyz, hag, X)
        report["samples"][u] = r
        log(f"  {u[:8]} ({time.time() - t0:.0f} s): " + json.dumps(r))
        del xyz, hag, X
        (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log("done")


if __name__ == "__main__":
    main()
