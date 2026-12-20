#!/usr/bin/env python3
"""Signs and traffic lights in the camera photos, found by an open-vocabulary detector and placed in 3D with the LiDAR.

Runs on this computer only (no photo leaves it). Model: Grounding DINO tiny (IDEA-Research, Apache-2.0), pinned to one
revision, weights in the Hugging Face cache. Steps:
  1. detect "traffic sign" and "traffic light" in every downloaded wide-front photo
  2. place each detection: every solid group of points, in the LiDAR scan taken with that photo, that lies inside
     its box more than 0.3 m above the car's own height (signs and lights stand above the road)
  3. objects are the positions that detections from many photos agree on (within GROUP_M); traffic or a truck in
     front of a sign changes from photo to photo, the sign does not (`locate`; `--locate` reruns it on saved finds)
The label is not used here, so the result can be compared with any version of a label (qa_checks.py does that).

Output: data/qa/<uuid>/photo_objects.json   Usage: python scripts/photo_objects.py [uuid ...]
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_road_maps import DATA, frame_points, pose  # noqa: E402
from camera_colour import camera, project  # noqa: E402

MODEL, REVISION = "IDEA-Research/grounding-dino-tiny", "a2bb814dd3"   # start of the pinned commit
PROMPT = "traffic sign. traffic light."
BOX_T, TEXT_T = 0.30, 0.25
SHORT_SIDE = 800       # photos are shrunk by the factor that brings their full height to this
ROWS = (0.07, 0.72)    # share of the photo height searched; below it is the car's own bonnet
RANGE_M = 70.0
GROUP_M = 1.5
SAME_SPOT_M = 2.5
VIEW_M = (8.0, 60.0)   # distances at which the detector reliably finds a sign again
MIN_POINTS = 8         # in one scan
LIGHT_ABOVE_M = 1.5   # traffic lights hang at least this far above the car's own height; tail lights do not


def load_model():
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    torch.set_num_threads(os.cpu_count() or 4)      # every core
    path = local_snapshot(MODEL, REVISION)
    proc = AutoProcessor.from_pretrained(path)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(path, use_safetensors=True).eval()
    return proc, model


def local_snapshot(repo, prefix):
    """The pinned commit of a model: the copy in the Hugging Face cache, downloaded first if it is not there."""
    from huggingface_hub import model_info, snapshot_download
    from huggingface_hub.constants import HF_HUB_CACHE
    base = Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--")) / "snapshots"
    found = [p for p in base.glob(prefix + "*")] if base.exists() else []
    if found:
        return str(found[0])
    sha = model_info(repo).sha
    if not sha.startswith(prefix):
        raise SystemExit(f"{repo} has moved on from the pinned commit {prefix}; check the new one before using it")
    return snapshot_download(repo, revision=sha, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])


def detect(proc, model, im):
    import torch
    k = SHORT_SIDE / im.height
    top, bottom = round(ROWS[0] * im.height), round(ROWS[1] * im.height)
    small = im.crop((0, top, im.width, bottom)).resize((round(im.width * k), round((bottom - top) * k)), Image.BILINEAR)
    inp = proc(images=small, text=PROMPT, return_tensors="pt")
    with torch.no_grad():
        out = model(**inp)
    r = proc.post_process_grounded_object_detection(out, inp.input_ids, threshold=BOX_T, text_threshold=TEXT_T,
                                                    target_sizes=[(bottom - top, im.width)])[0]
    labels = r.get("text_labels", r.get("labels"))
    return [{"box": [round(float(v) + (top if n % 2 else 0), 1) for n, v in enumerate(b)], "score": round(float(s), 3), "what": str(t)}
            for b, s, t in zip(r["boxes"], r["scores"], labels)]


def candidates(uv, z, P, box, most=6):
    """Every solid group of LiDAR points along the line of sight inside the box, nearest first: [(centre, depth, n)].
    The nearest is not always the object: from a car, traffic often stands between the camera and a sign."""
    x0, y0, x1, y1 = box
    m = 0.15 * max(x1 - x0, y1 - y0)
    ok = (uv[:, 0] > x0 + m) & (uv[:, 0] < x1 - m) & (uv[:, 1] > y0 + m) & (uv[:, 1] < y1 - m)
    if ok.sum() < MIN_POINTS:
        return []
    d, Q = z[ok], P[ok]
    o = np.argsort(d)
    d, Q = d[o], Q[o]
    dense = np.flatnonzero(d[MIN_POINTS - 1:] - d[:len(d) - MIN_POINTS + 1] < 1.0)   # MIN_POINTS within 1 m from here
    out, edge = [], -np.inf
    for k in dense:
        if d[k] < edge:
            continue
        g = (d >= d[k]) & (d < d[k] + 1.0)
        out.append((np.median(Q[g], 0), float(d[k]), int(g.sum())))
        edge = d[k] + 1.0
        if len(out) == most:
            break
    return out


def locate(uuid, res):
    """Place the detections in 3D. Each detection offers several positions along its line of sight; a position that
    detections from many photos agree on is an object that stays put. Greedy: take the best-supported position, give
    it its detections, drop their other offers, repeat."""
    frames = json.loads((DATA / "training_labels" / uuid / "sample.json").read_text(encoding="utf-8"))["attributes"]["frames"]
    dets = res["detections"]
    offers = []                                                      # (detection index, frame, what, xyz)
    for i in sorted({d["frame"] for d in dets}):
        fr = frames[i]
        ego, R = pose(fr)
        # the LiDAR scan taken with this photo, not the merged map: in the merged map every passing vehicle leaves a
        # long smear of points that lines of sight to a sign keep crossing
        P = frame_points(DATA / "training_pcd" / uuid / f"{i:06d}.npz", ego, R, max_range=RANGE_M)[0]
        P = P[P[:, 2] > ego[2] + 0.3]
        uv, z = project(fr, camera(fr), P)
        keep = np.isfinite(uv).all(1) & (z > 3)
        uv, z, P = uv[keep], z[keep], P[keep]
        for n, d in enumerate(dets):
            if d["frame"] != i:
                continue
            for c, depth, cnt in candidates(uv, z, P, d["box"]):
                if d["what"] == "traffic light" and c[2] - ego[2] < LIGHT_ABOVE_M:
                    continue
                offers.append((n, i, d["what"], c))
    from scipy.spatial import cKDTree
    objects, alive = [], np.ones(len(offers), bool)
    X = np.array([o[3] for o in offers]).reshape(-1, 3)
    tree = cKDTree(X) if len(X) else None
    while alive.any():
        best, members = 0, None
        for j in np.flatnonzero(alive):
            near = [k for k in tree.query_ball_point(X[j], GROUP_M) if alive[k] and offers[k][2] == offers[j][2]]
            score = len({offers[k][1] for k in near})
            if score > best:
                best, members = score, near
        one = {}                                                    # one offer per detection: the closest to the centre
        c = np.median(X[members], 0)
        for k in members:
            n = offers[k][0]
            if n not in one or np.linalg.norm(X[k] - c) < np.linalg.norm(X[one[n]] - c):
                one[n] = k
        took = set(one)
        alive &= np.array([o[0] not in took for o in offers])
        objects.append({"what": offers[members[0]][2], "xyz": np.median(X[list(one.values())], 0).round(2).tolist(),
                        "detections": sorted(took)})
    for d in dets:
        d["xyz"] = None
    for o in objects:
        for n in o["detections"]:
            dets[n]["xyz"] = o["xyz"]
        mem = [dets[n] for n in o["detections"]]
        o["photos"] = len({m["frame"] for m in mem})
        o["best"] = {k: v for k, v in max(mem, key=lambda m: m["score"] * (m["box"][2] - m["box"][0])).items() if k != "xyz"}
        o["score"] = round(max(m["score"] for m in mem), 3)
    res["objects"] = objects
    return steadiness(uuid, res)


def run(uuid, proc, model):
    t0 = time.time()
    frames = json.loads((DATA / "training_labels" / uuid / "sample.json").read_text(encoding="utf-8"))["attributes"]["frames"]
    out = []
    photos = sorted((DATA / "training_images" / uuid).glob("*.jpg"))
    for f in photos:
        i = int(f.stem)
        fr, im = frames[i], Image.open(f).convert("RGB")
        found = detect(proc, model, im)
        for d in found:
            d["frame"] = i
        out += found
        print(f"  {uuid[:8]} photo {i}: {len(found)} found, {time.time() - t0:.0f} s", flush=True)
    res = locate(uuid, {"model": MODEL, "revision": REVISION, "prompt": PROMPT, "photos": len(photos), "detections": out})
    (DATA / "qa" / uuid / "photo_objects.json").write_text(json.dumps(res), encoding="utf-8")
    print(f"{uuid[:8]}: {len(photos)} photos, {len(out)} detections, {len(res['objects'])} objects, {time.time() - t0:.0f} s", flush=True)


def steadiness(uuid, res):
    """For each grouped object: in how many photos that should show it (in view, VIEW_M away) the detector found
    something there that the LiDAR also places at the same spot. Signs stay put, so they are found again in the same
    place; lettering on a truck driving alongside shows up near the spot in the picture but lands elsewhere in 3D."""
    frames = json.loads((DATA / "training_labels" / uuid / "sample.json").read_text(encoding="utf-8"))["attributes"]["frames"]
    by = {}
    for d in res["detections"]:
        by.setdefault(d["frame"], []).append((d["box"], None if d["xyz"] is None else np.array(d["xyz"])))
    shots = sorted(int(f.stem) for f in (DATA / "training_images" / uuid).glob("*.jpg"))
    for o in res["objects"]:
        should = hit = 0
        for i in shots:
            fr = frames[i]
            uv, z = project(fr, camera(fr), np.array([o["xyz"]]))
            if not np.isfinite(uv).all() or not VIEW_M[0] < z[0] < VIEW_M[1]:
                continue
            u, v = uv[0]
            if not (100 < u < 3740 and ROWS[0] * 2160 < v < ROWS[1] * 2160):
                continue
            should += 1
            pad = max(25.0, 1500.0 / z[0])                       # about half a metre of slack around the spot
            c = np.array(o["xyz"])
            hit += any(b[0] - pad < u < b[2] + pad and b[1] - pad < v < b[3] + pad and x is not None and np.linalg.norm(x - c) < SAME_SPOT_M
                       for b, x in by.get(i, []))
        o["photos_that_should_show_it"], o["photos_that_do"] = should, hit
    return res


def main():
    args = sys.argv[1:]
    if args[:1] == ["--locate"]:                     # place saved detections again, without running the detector
        for u in args[1:]:
            f = DATA / "qa" / u / "photo_objects.json"
            res = locate(u, json.loads(f.read_text(encoding="utf-8")))
            f.write_text(json.dumps(res), encoding="utf-8")
            print(f"{u[:8]}: {len(res['objects'])} objects", flush=True)
        return
    proc, model = load_model()
    for u in args or sorted(p.name for p in (DATA / "training_images").iterdir()):
        run(u, proc, model)


if __name__ == "__main__":
    main()
