"""Manifest ingestion: sanitise (remove credentials), parse into the normalised model, analyse, report."""
import hashlib
import json
import math
import re
import statistics
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from . import distortion as dist
from . import timing
from .adapters import segments_pointcloud as adapter
from .adapters.segments_pointcloud import ManifestError
from .geometry import CameraModel, quat_norm
from .heightmap import HeightMapError, OrthoGeometry
from .models import NormalizedSequence
from .urls import describe, has_signature, is_url, signature_expiry, without_query

MAX_MANIFEST_BYTES = 100 * 1024 * 1024
MANUAL_LIDAR_FPS = 5.0   # stated in the annotation manual (section 1.2)
_NAME_WINDOW = re.compile(r"^(?P<base>.+?)_(?P<date>\d{4}-\d{2}-\d{2})_(?P<time>\d{2}-\d{2}-\d{2})-(?P<a>\d+(?:\.\d+)?)-(?P<b>\d+(?:\.\d+)?)$")


@dataclass
class IngestResult:
    sanitized: dict
    sequence: NormalizedSequence
    report: dict
    source_sha256: str
    size_bytes: int


def sanitize(manifest) -> tuple[object, dict]:
    """Deep copy with every credential removed: `signed_url` fields dropped, signed query strings stripped."""
    expiries: list[datetime] = []
    stats = {"signed_url_fields_removed": 0, "query_strings_stripped": 0}

    def walk(node):
        if isinstance(node, dict):
            out = {}
            for k, v in node.items():
                if k == "signed_url" and is_url(v):
                    stats["signed_url_fields_removed"] += 1
                    if (e := signature_expiry(v)):
                        expiries.append(e)
                    continue
                out[k] = walk(v)
            return out
        if isinstance(node, list):
            return [walk(v) for v in node]
        if is_url(node) and has_signature(node):
            stats["query_strings_stripped"] += 1
            if (e := signature_expiry(node)):
                expiries.append(e)
            return without_query(node)
        return node

    clean = walk(manifest)
    stats["earliest_expiry"] = min(expiries).isoformat() if expiries else None
    stats["latest_expiry"] = max(expiries).isoformat() if expiries else None
    stats["_latest_expiry_dt"] = max(expiries) if expiries else None
    return clean, stats


def ingest(raw: bytes, now: datetime | None = None) -> IngestResult:
    if len(raw) > MAX_MANIFEST_BYTES:
        raise ManifestError([f"The manifest is larger than {MAX_MANIFEST_BYTES // (1024 * 1024)} MB."])
    try:
        manifest = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManifestError([f"The file is not valid UTF-8 JSON ({type(exc).__name__})."]) from None
    clean, sstats = sanitize(manifest)          # sanitise first: nothing downstream ever sees a signature
    seq, warnings = adapter.parse(clean)
    report = analyse(seq, sstats, warnings, now or datetime.now(timezone.utc))
    return IngestResult(clean, seq, report, hashlib.sha256(raw).hexdigest(), len(raw))


def _camera_summaries(seq: NormalizedSequence, findings: list) -> list[dict]:
    by_name: dict[str, list] = {}
    for f in seq.frames:
        for c in f.cameras:
            by_name.setdefault(c.cal.name, []).append(c.cal)
    out = []
    for name, cals in by_name.items():
        c = cals[0]
        item = {"name": name, "row": c.row, "col": c.col, "frames_present": len(cals), "frames_total": len(seq.frames),
                "calibration_constant": len({x.signature() for x in cals}) == 1,
                "convention": c.convention, "convention_declared": c.convention_declared,
                "has_intrinsics": c.K is not None, "has_extrinsics": c.t_cam_in_ego is not None and c.q_cam_in_ego is not None,
                "distortion_model": c.distortion_model, "distortion_coefficients": c.distortion}
        if c.K:
            fx, fy, cx, cy = c.K[0][0], c.K[1][1], c.K[0][2], c.K[1][2]
            size = (int(round(2 * cx)), int(round(2 * cy)))
            item.update(fx=round(fx, 2), fy=round(fy, 2), cx=round(cx, 2), cy=round(cy, 2),
                        image_size_inferred=list(size), hfov_deg=round(2 * math.degrees(math.atan(cx / fx)), 1),
                        vfov_deg=round(2 * math.degrees(math.atan(cy / fy)), 1))
        if item["has_extrinsics"]:
            cam = CameraModel(c.K or np.eye(3), c.t_cam_in_ego, c.q_cam_in_ego, c.convention)
            item["position_in_ego_m"] = [round(float(v), 3) for v in c.t_cam_in_ego]
            item["look_direction_ego"] = [round(float(v), 3) for v in cam.look_direction_ego()]
            if abs(quat_norm(c.q_cam_in_ego) - 1) > 1e-3:
                item["quaternion_norm"] = round(quat_norm(c.q_cam_in_ego), 5)
        if c.distortion_model and c.K:
            diag = dist.diagnose(c.distortion_model, c.distortion, c.K, tuple(item["image_size_inferred"]))
            item["distortion_diagnosis"] = diag
            if len(diag["candidates"]) == 2:
                d = diag["interpretation_difference_px"]
                findings.append({
                    "id": f"distortion-{name}", "severity": "attention",
                    "title": f"{name}: distortion coefficients k4-k6 are present",
                    "detail": (f"The Segments.ai documentation lists k1, k2, k3, p1, p2 for brown-conrady and says k4 and k5 are not used. "
                               f"This camera also supplies k4-k6, which matches the OpenCV rational model. The two readings differ by about "
                               f"{d['corner']} px at the image corner and {d['edge_mid']} px at the edge midpoint (image size inferred from the "
                               f"principal point). {'Only one reading is physically plausible: ' + str(diag['suggested_interpretation']) + '.' if diag['suggested_interpretation'] else 'Both readings are plausible.'} "
                               "Unverified: check by projecting LiDAR points into the image before using projections.")})
        out.append(item)
    # cameras with a grid position first, in grid order; cameras without one (row/col unset) by name
    out.sort(key=lambda x: (x["row"] is None or x["col"] is None, x["row"] or 0, x["col"] or 0, x["name"]))
    return out


def _window_hint(seq: NormalizedSequence, tinfo: dict, ts_s: list[float] | None) -> dict | None:
    meta = seq.sample.get("metadata", {})
    nm, sq = seq.sample.get("name") or "", meta.get("sequence_name") or ""
    a, b = _NAME_WINDOW.match(nm), _NAME_WINDOW.match(sq) if isinstance(sq, str) else None
    if not (a and b and ts_s and (a["base"], a["date"], a["time"]) == (b["base"], b["date"], b["time"])):
        return None
    start = datetime.strptime(f"{a['date']} {a['time'].replace('-', ':')}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
    lo, hi = float(b["a"]), float(b["b"])
    rel = [t - start for t in ts_s]
    inside = [i for i, r in enumerate(rel) if lo <= r <= hi]
    out = {"parent_window_s": [float(a["a"]), float(a["b"])], "labelled_window_s": [lo, hi],
           "frames_relative_span_s": [round(rel[0], 2), round(rel[-1], 2)], "frames_in_window": len(inside),
           "project_type": meta.get("project_type"),
           "assumption": "The recording time in the sequence name is assumed to be UTC; the frame timestamps then fall inside the named window."}
    if inside:
        out["first_frame_in_window"], out["last_frame_in_window"] = inside[0], inside[-1]
        d_in = [ts_s[i + 1] - ts_s[i] for i in inside[:-1]]
        outside = [i for i in range(len(ts_s) - 1) if i not in set(inside)]
        d_out = [ts_s[i + 1] - ts_s[i] for i in outside]
        if d_in:
            out["median_delta_ms_inside"] = round(statistics.median(d_in) * 1000, 1)
        if d_out:
            out["median_delta_ms_outside"] = round(statistics.median(d_out) * 1000, 1)
    return out


def analyse(seq: NormalizedSequence, sstats: dict, warnings: list[str], now: datetime) -> dict:
    findings: list[dict] = []
    frames = seq.frames
    report: dict = {"format": seq.source_format, "sample": seq.sample, "warnings": warnings, "findings": findings}

    # credentials
    latest = sstats.pop("_latest_expiry_dt", None)
    removed = sstats["signed_url_fields_removed"] + sstats["query_strings_stripped"]
    sstats["still_valid_now"] = bool(latest and latest > now)
    report["credentials"] = sstats
    if removed:
        live = sstats["still_valid_now"]
        findings.append({"id": "signed-urls-removed", "severity": "attention" if live else "info",
                         "title": "Temporary access links were found and removed",
                         "detail": (f"{removed} signed link(s) were stripped before anything was stored. "
                                    + (f"Some are still valid until {sstats['latest_expiry']}: treat the original file as sensitive and do not share or commit it. " if live
                                       else "They have expired. ")
                                    + "Fresh links are obtained from Segments.ai when an asset is needed (get_sample with include_signed_url).")})

    # timing
    values = [f.timestamp for f in frames]
    unit = timing.infer_unit(values)
    tinfo = timing.analyse(values, unit["unit"])
    report["timing"] = {"unit": unit, **tinfo}
    ts_s = None
    if tinfo.get("usable"):
        scale = {"s": 1.0, "ms": 1e3, "us": 1e6, "ns": 1e9}[unit["unit"]]
        ts_s = [v / scale for v in values]
        if not tinfo["monotonic"]:
            findings.append({"id": "timestamps-not-monotonic", "severity": "attention", "title": "Timestamps are not strictly increasing",
                             "detail": f"{tinfo['duplicate_count']} duplicate delta(s); sequence order cannot be trusted."})
        if unit["unit"] != "ns":
            findings.append({"id": "timestamp-unit", "severity": "warning", "title": f"Timestamps look like {unit['unit']}, not nanoseconds",
                             "detail": "Segments.ai asks for nanoseconds for accurate velocity and acceleration, and uses timestamps for interpolation. "
                                       "The unit here is inferred from the date range, not declared."})
        if len(tinfo["regimes"]) > 1:
            core = max(tinfo["regimes"], key=lambda r: r["count"])
            findings.append({"id": "timing-regimes", "severity": "warning", "title": "Frame spacing is not uniform",
                             "detail": "Spacing regimes (ms x frames): " + ", ".join(f"{r['delta_ms']:.0f}x{r['count']}" for r in tinfo["regimes"])
                                       + f". Most frames are {core['delta_ms']:.0f} ms apart. Frame-rate-dependent logic (tracking, propagation) must use timestamps, not frame indices."})
        win = _window_hint(seq, tinfo, ts_s)
        if win:
            report["labelled_window"] = win
            findings.append({"id": "labelled-window", "severity": "info", "title": "The named labelled window matches the dense frames",
                             "detail": (f"Project type '{win['project_type']}'. The sequence name's window {win['labelled_window_s']} s contains {win['frames_in_window']} frames"
                                        + (f" (median spacing {win.get('median_delta_ms_inside')} ms inside vs {win.get('median_delta_ms_outside')} ms outside)" if 'median_delta_ms_inside' in win else "")
                                        + ". Hypothesis: only that window needs labels and the rest is context. Confirm with the annotation instructions, which were not supplied.")})
        fps = tinfo["median_fps"]
        if fps and abs(fps - MANUAL_LIDAR_FPS) > 0.5:
            findings.append({"id": "fps-differs-from-manual", "severity": "warning", "title": "Frame rate differs from the annotation manual",
                             "detail": f"The manual states LiDAR at {MANUAL_LIDAR_FPS:g} frames per second; the median spacing here gives about {fps:g} frames per second."})

    # cameras
    cams = _camera_summaries(seq, findings)
    report["cameras"] = cams
    if any(c.get("image_size_inferred") for c in cams):
        findings.append({"id": "image-size-unverified", "severity": "info", "title": "Image resolution is not in the manifest",
                         "detail": "Sizes shown are inferred as twice the principal point. Confirm from the real image files (asset inspection)."})
    if any(not c["calibration_constant"] for c in cams):
        findings.append({"id": "calibration-varies", "severity": "info", "title": "Calibration changes between frames",
                         "detail": "At least one camera has different calibration values in different frames; per-frame calibration must be used."})
    if any(not (c["has_intrinsics"] and c["has_extrinsics"]) for c in cams):
        findings.append({"id": "uncalibrated-cameras", "severity": "warning", "title": "Some cameras lack intrinsics or extrinsics",
                         "detail": "Uncalibrated cameras are reference images only and cannot be used to project 3D points."})
    if len({len(f.cameras) for f in frames}) > 1:
        findings.append({"id": "camera-count-varies", "severity": "warning", "title": "Frames have different numbers of camera images",
                         "detail": "Per-frame camera counts: " + ", ".join(f"{k}x{v}" for k, v in sorted(Counter(len(f.cameras) for f in frames).items()))})

    # ego motion
    egos = [f.ego for f in frames]
    if all(egos):
        pos = np.array([e.position for e in egos])
        path = float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum()) if len(pos) > 1 else 0.0
        qn = [quat_norm(e.quat_xyzw) for e in egos]
        ego = {"path_length_m": round(path, 1), "x_range": [round(float(pos[:, 0].min()), 1), round(float(pos[:, 0].max()), 1)],
               "y_range": [round(float(pos[:, 1].min()), 1), round(float(pos[:, 1].max()), 1)],
               "z_range": [round(float(pos[:, 2].min()), 1), round(float(pos[:, 2].max()), 1)],
               "first_position_is_origin": bool(np.allclose(pos[0], 0, atol=1e-6)),
               "quaternion_norm_range": [round(min(qn), 6), round(max(qn), 6)]}
        if ts_s and ts_s[-1] > ts_s[0]:
            ego["mean_speed_mps"] = round(path / (ts_s[-1] - ts_s[0]), 1)
        report["ego"] = ego
    else:
        findings.append({"id": "missing-ego-pose", "severity": "warning", "title": "Some frames have no ego pose",
                         "detail": f"{sum(1 for e in egos if not e)} of {len(frames)} frames lack ego_pose; world coordinates cannot be computed for them."})

    # ortho / height maps
    tiles = []
    inside_any = np.zeros(len(frames), bool)
    for o in seq.ortho:
        try:
            g = OrthoGeometry(o.corners)
        except HeightMapError as exc:
            findings.append({"id": f"ortho-{o.index}-degenerate", "severity": "attention", "title": f"Ortho image {o.index} has invalid corners", "detail": str(exc)})
            continue
        w, h = g.size_m
        t = {"index": o.index, "size_m": [round(w, 1), round(h, 1)], "parallelogram_error": round(g.parallelogram_error, 6),
             "x_range": [round(min(g.tl[0], g.bl[0]), 1), round(max(g.tr[0], g.br[0]), 1)],
             "y_range": [round(min(g.bl[1], g.br[1]), 1), round(max(g.tl[1], g.tr[1]), 1)],
             "height_map": o.height_map, "pixel_size": "unknown until the image is loaded"}
        if all(egos):
            ins = g.contains(np.array([e.position[:2] for e in egos]))
            t["frames_with_ego_inside"] = int(ins.sum())
            inside_any |= ins
        tiles.append(t)
    report["ortho"] = tiles
    if tiles and all(egos):
        outside = [i for i in range(len(frames)) if not inside_any[i]]
        report["ortho_uncovered_frames"] = outside[:50]
        if outside:
            findings.append({"id": "ortho-coverage", "severity": "warning", "title": f"{len(outside)} frame(s) are outside every ortho tile",
                             "detail": f"Ego position falls outside all ortho image extents for frames {outside[:8]}{'...' if len(outside) > 8 else ''}. "
                                       "Top-down imagery and height maps do not cover the road near those frames."})
    elif not tiles:
        findings.append({"id": "no-ortho", "severity": "info", "title": "No ortho images", "detail": "Top-down underlay and height maps are not available for this sample."})
    if any(o.height_map is None for o in seq.ortho):
        findings.append({"id": "ortho-no-height-map", "severity": "info", "title": "Some ortho images have no height map",
                         "detail": "Ground height for lifting 2D detections to 3D would have to come from the point cloud instead."})

    # assets
    kinds, exts = Counter(), Counter()
    assets = [f.pcd for f in frames] + [c.asset for f in frames for c in f.cameras] + [o.asset for o in seq.ortho] + [o.height_asset for o in seq.ortho if o.height_asset]
    for a in assets:
        d = a.public()
        kinds[f"{a.kind}:{d.get('host_kind')}"] += 1
        exts[f"{a.kind}:{d.get('extension')}"] += 1
    report["assets"] = {"total": len(assets), "by_kind_and_host": dict(kinds), "by_kind_and_extension": dict(exts),
                        "pcd_types": dict(Counter(f.pcd_type for f in frames))}
    meta = seq.sample.get("metadata", {})
    report["scene"] = {k: meta.get(k) for k in ("scenery", "mcap_weather", "time_of_the_day", "recording_comments", "project_type") if k in meta}
    if "night" in str(meta.get("time_of_the_day", "")).lower():
        findings.append({"id": "night-scene", "severity": "info", "title": "Night-time recording",
                         "detail": "Camera-only lane detection will be harder at night; LiDAR intensity and the ortho imagery carry more of the signal."})
    report["counts"] = {"frames": len(frames), "cameras": len(cams), "camera_images": sum(len(f.cameras) for f in frames),
                        "ortho_images": len(seq.ortho), "with_ego_pose": sum(1 for e in egos if e)}
    order = {"attention": 0, "warning": 1, "info": 2}
    findings.sort(key=lambda f: order[f["severity"]])
    return report
