#!/usr/bin/env python3
"""What the photos show about each sign and traffic light: sign wording (Florence-2), the lit colour of each traffic
light in every photo where it faces the camera, and the same for signs and lights found by scripts/photo_objects.py
that have no label. Made by models on this computer, not checked by a person.

Model: Florence-2 base (florence-community port, MIT licence), pinned commit, loaded from the local Hugging Face cache.
Output: data/qa/<uuid>/photo_details.json      Usage: python scripts/photo_details.py [uuid ...]
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_road_maps import DATA  # noqa: E402
from camera_colour import camera, project  # noqa: E402
from photo_objects import local_snapshot  # noqa: E402
import re  # noqa: E402
from qa_checks import BOX_REACH_M, BOXES, PHOTO_LABEL_M, STEADY_SHARE, anns_of, box_gap, load_label, tid  # noqa: E402

MODEL, REVISION = "florence-community/Florence-2-base", "00921df66d"
LIGHT_RANGE_M = 45.0


def load_reader():
    import torch
    from transformers import AutoProcessor, Florence2ForConditionalGeneration
    torch.set_num_threads(os.cpu_count() or 4)      # every core
    path = local_snapshot(MODEL, REVISION)
    # float32: the weights are stored as float16, which a CPU without a graphics card runs about 30 times slower
    model = Florence2ForConditionalGeneration.from_pretrained(path, use_safetensors=True, dtype=torch.float32).eval()
    return AutoProcessor.from_pretrained(path), model


def read(reader, crop, task):
    import torch
    proc, model = reader
    inp = proc(text=task, images=crop, return_tensors="pt")
    with torch.no_grad():
        ids = model.generate(**inp, max_new_tokens=48, num_beams=1, do_sample=False)
    txt = proc.batch_decode(ids, skip_special_tokens=False)[0]
    return str(proc.post_process_generation(txt, task=task, image_size=crop.size)[task]).strip()


def corners(a):
    c = np.array([a["position"][k] for k in "xyz"]); d = np.array([a["dimensions"][k] for k in "xyz"])
    co, s = np.cos(a["yaw"]), np.sin(a["yaw"])
    g = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * d
    return np.stack([co * g[:, 0] - s * g[:, 1], s * g[:, 0] + co * g[:, 1], g[:, 2]], 1) + c


def box_in_photo(frame, cam, a, size):
    """(pixel box, distance, how face-on) of a labelled cuboid in a photo, or None when it is not fully in view."""
    uv, z = project(frame, cam, corners(a))
    if not np.isfinite(uv).all() or z.min() < 3:
        return None
    lo, hi = uv.min(0), uv.max(0)
    if lo[0] < 5 or lo[1] < 5 or hi[0] > size[0] - 5 or hi[1] > size[1] - 5 or hi[1] - lo[1] < 10:
        return None
    if not 0.2 < (hi[0] - lo[0]) / (hi[1] - lo[1]) < 5:          # a thin strip: the box is seen edge-on or badly placed
        return None
    e = np.array([frame["ego_pose"]["position"][k] for k in "xy"])
    to = e - np.array([a["position"][k] for k in "xy"])
    face = abs(to @ np.array([np.cos(a["yaw"]), np.sin(a["yaw"])])) / max(np.linalg.norm(to), 1e-6)
    return [*lo, *hi], float(z.min()), float(face)


def crop(im, box, grow=0.35, side=384):
    x0, y0, x1, y1 = box
    m = max(x1 - x0, y1 - y0) * grow + 6
    c = im.crop((int(max(0, x0 - m)), int(max(0, y0 - m)), int(min(im.width, x1 + m)), int(min(im.height, y1 + m))))
    k = side / max(c.size)
    return c.resize((max(1, round(c.width * k)), max(1, round(c.height * k))), Image.LANCZOS) if k > 1 else c


def lit_colour(im, box):
    """Colour of the lit lamp inside a light's box: red, yellow, green, or None if nothing clearly lit."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    a = np.asarray(im.crop((x0, y0, x1, y1)).convert("HSV"), float)
    if a.size == 0:
        return None, 0
    h, s, v = a[..., 0] * 360 / 255, a[..., 1] / 255, a[..., 2] / 255
    lit = (v > 0.6) & (s > 0.6)          # saturated: the washed-out centre of a bright red arrow reads yellow-white
    n = int(lit.sum())
    if n < max(4, 0.01 * lit.size):
        return None, n
    hh = h[lit]
    votes = {"red": int(((hh < 25) | (hh > 330)).sum()), "yellow": int(((hh >= 25) & (hh < 65)).sum()),
             "green": int(((hh >= 100) & (hh < 200)).sum())}
    best = max(votes, key=votes.get)
    return (best, n) if votes[best] >= 0.6 * n else (None, n)


STREET = re.compile(r"\b(ave|avenue|st|street|pl|place|blvd|boulevard|way|dr|drive|ln|ct)\b", re.I)
TRAFFIC = re.compile(r"exit|only|mph|speed|limit|lane|stop|yield|turn|keep|merge|end|ahead|bus|hov|transit|arrow", re.I)


def kind_of(text, caption):
    """'street name' when Florence-2 both calls it a street sign and reads a street name off it; otherwise None.
    Tested on 10 known finds: sorting other kinds (business logo, billboard, traffic sign) by caption or by the
    detector was right only 3-4 times in 10, so those are left to the person reviewing."""
    if "street sign" in (caption or "").lower() and STREET.search(text or "") and not TRAFFIC.search(text or ""):
        return "street name"
    return None


def run(uuid, reader):
    t0 = time.time()
    frames = json.loads((DATA / "training_labels" / uuid / "sample.json").read_text(encoding="utf-8"))["attributes"]["frames"]
    label = load_label(uuid)["attributes"]["frames"]
    photos = {int(f.stem): f for f in sorted((DATA / "training_images" / uuid).glob("*.jpg"))}
    views, lights = {}, {}
    for i, f in photos.items():
        fr = frames[i]
        cam, im = camera(fr), None
        for a in label[i]["annotations"]:
            if a["category_id"] not in BOXES:
                continue
            if im is None:
                im = Image.open(f).convert("RGB")
            v = box_in_photo(fr, cam, a, im.size)
            if v is None:
                continue
            box, dist, face = v
            views.setdefault(tid(a), []).append({"frame": i, "box": box, "dist": dist, "face": face, "category_id": a["category_id"],
                                                 "quality": (box[3] - box[1]) * face})
            if a["category_id"] == 1 and dist < LIGHT_RANGE_M and (a["attributes"].get("face_occlusion") in ("none", "partial")):
                col, n = lit_colour(im, box)
                on = sorted({str(a["attributes"].get(f"bulb_{k}_color")).lower() for k in range(1, 7) if a["attributes"].get(f"bulb_{k}_state") == "on"})
                lights.setdefault(tid(a), []).append({"frame": i, "photo_lit": col, "lit_pixels": n, "label_on": on, "dist_m": round(dist, 1)})
    out = {"made_by": f"{MODEL} (wording) and pixel colour (lights); AI, not checked by a person", "labelled": {}, "unlabelled": []}
    for t, vs in views.items():
        best = max(vs, key=lambda v: v["quality"])
        im = Image.open(photos[best["frame"]]).convert("RGB")
        c = crop(im, best["box"])
        rec = {"category": BOXES[best["category_id"]], "best_frame": best["frame"], "dist_m": round(best["dist"], 1),
               "face_on": round(best["face"], 2), "box_px_high": round(best["box"][3] - best["box"][1])}
        if best["category_id"] != 1 and rec["box_px_high"] >= 24 and best["face"] > 0.5:
            rec["text"] = read(reader, c, "<OCR>")
            rec["caption"] = read(reader, c, "<CAPTION>")
        if t in lights:
            rec["light_frames"] = lights[t]
        out["labelled"][str(t)] = rec
    po = DATA / "qa" / uuid / "photo_objects.json"
    if po.exists():
        path = np.array([[f["ego_pose"]["position"][k] for k in "xy"] for f in frames])
        for o in json.loads(po.read_text(encoding="utf-8"))["objects"]:
            c3 = np.array(o["xyz"])
            should = o.get("photos_that_should_show_it", 0)
            if (o["photos"] < 2 or should < 2 or o["photos_that_do"] < STEADY_SHARE * should
                    or np.min(np.hypot(*(path - c3[:2]).T)) > BOX_REACH_M or box_gap(c3, label[0]["annotations"]) <= PHOTO_LABEL_M):
                continue
            b = o["best"]
            im = Image.open(photos[b["frame"]]).convert("RGB")
            c = crop(im, b["box"])
            rec = {"what": o["what"], "xyz": o["xyz"], "photos": o["photos"], "best_frame": b["frame"], "box_px": b["box"]}
            if o["what"] == "traffic sign" and b["box"][3] - b["box"][1] >= 24:
                rec["text"] = read(reader, c, "<OCR>")
                rec["caption"] = read(reader, c, "<CAPTION>")
                rec["kind"] = kind_of(rec["text"], rec["caption"])
            elif o["what"] == "traffic light":
                rec["photo_lit"] = lit_colour(im, b["box"])[0]
            out["unlabelled"].append(rec)
    (DATA / "qa" / uuid / "photo_details.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{uuid[:8]}: {len(out['labelled'])} labelled objects seen, {sum('text' in r for r in out['labelled'].values())} read, "
          f"{len(lights)} lights compared, {len(out['unlabelled'])} unlabelled finds, {time.time() - t0:.0f} s", flush=True)


def relight(uuid):
    """Read the traffic-light colours again (no text reading), keeping the rest of photo_details.json."""
    f = DATA / "qa" / uuid / "photo_details.json"
    out = json.loads(f.read_text(encoding="utf-8"))
    frames = json.loads((DATA / "training_labels" / uuid / "sample.json").read_text(encoding="utf-8"))["attributes"]["frames"]
    label = load_label(uuid)["attributes"]["frames"]
    for r in out["labelled"].values():
        r.pop("light_frames", None)
    for p in sorted((DATA / "training_images" / uuid).glob("*.jpg")):
        i, im = int(p.stem), None
        for a in label[i]["annotations"]:
            if a["category_id"] != 1 or a["attributes"].get("face_occlusion") not in ("none", "partial"):
                continue
            im = im or Image.open(p).convert("RGB")
            v = box_in_photo(frames[i], camera(frames[i]), a, im.size)
            if v is None or v[1] >= LIGHT_RANGE_M:
                continue
            col, n = lit_colour(im, v[0])
            on = sorted({str(a["attributes"].get(f"bulb_{k}_color")).lower() for k in range(1, 7) if a["attributes"].get(f"bulb_{k}_state") == "on"})
            out["labelled"].setdefault(str(tid(a)), {"category": BOXES[1]}).setdefault("light_frames", []).append(
                {"frame": i, "photo_lit": col, "lit_pixels": n, "label_on": on, "dist_m": round(v[1], 1)})
    f.write_text(json.dumps(out, indent=1), encoding="utf-8")
    L = [x for r in out["labelled"].values() for x in r.get("light_frames", []) if x["photo_lit"] and x["label_on"]]
    print(f"{uuid[:8]}: lights read in {len(L)} frames, {sum(x['photo_lit'] in x['label_on'] for x in L)} agree with the label")


def main():
    if sys.argv[1:2] == ["--lights"]:
        for u in sys.argv[2:] or sorted(p.name for p in (DATA / "training_images").iterdir()):
            relight(u)
        return
    reader = load_reader()
    for u in sys.argv[1:] or sorted(p.name for p in (DATA / "training_images").iterdir()):
        run(u, reader)


if __name__ == "__main__":
    main()
