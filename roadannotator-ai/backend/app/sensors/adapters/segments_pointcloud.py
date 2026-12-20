"""Adapter for Segments.ai 3D point cloud (sequence) samples with reference camera images and ortho images.

Format reference: https://docs.segments.ai/reference/sample-types/ (read 2026-12-10). Both the full sample object
(`uuid`, `name`, `attributes`, `metadata`, ...) and a bare `attributes` object are accepted.
"""
import math

from ..models import AssetRef, CameraCal, CameraImage, Frame, NormalizedSequence, OrthoImage, Pose
from ..urls import is_url, without_query

PCD_TYPES = {"pcd", "binary-xyzi", "kitti", "binary-xyzir", "nuscenes", "ply"}
DISTORTION_MODELS = {"brown-conrady", "fisheye"}
SAMPLE_FIELDS = ("uuid", "name", "created_at", "priority", "label_status")


class ManifestError(Exception):
    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems[:3]))
        self.problems = problems


class UnsupportedFormat(ManifestError):
    pass


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


class _Ctx:
    def __init__(self):
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def err(self, path, msg):
        self.errors.append(f"{path}: {msg}")

    def warn(self, path, msg):
        self.warnings.append(f"{path}: {msg}")


def _vec(d, keys, path, ctx):
    if not isinstance(d, dict) or not all(_num(d.get(k)) for k in keys):
        ctx.err(path, f"needs finite numbers for {', '.join(keys)}")
        return None
    return tuple(float(d[k]) for k in keys)


def _quat(d, path, ctx):
    q = _vec(d, ("qx", "qy", "qz", "qw"), path, ctx)
    if q is not None:
        n = math.sqrt(sum(c * c for c in q))
        if n < 1e-9:
            ctx.err(path, "quaternion has zero length")
            return None
        if abs(n - 1) > 1e-3:
            ctx.warn(path, f"quaternion length is {n:.4f}, not 1 (it will be normalised)")
    return q


def _asset(kind, d, path, ctx):
    url = d.get("url") if isinstance(d, dict) else None
    if not is_url(url):
        ctx.err(path, "needs a url")
        return AssetRef(kind, None)
    return AssetRef(kind, without_query(url))


def _camera(d, path, ctx, index: int = 0) -> CameraImage | None:
    if not isinstance(d, dict):
        ctx.err(path, "must be an object")
        return None
    asset = _asset("camera_image", d, path, ctx)
    # row and col only position the image in the Segments.ai viewer grid. They are optional, and samples
    # returned by the API leave them unset (null), so only a value that is present must be an integer.
    row, col = d.get("row"), d.get("col")
    if any(v is not None and (isinstance(v, bool) or not isinstance(v, int)) for v in (row, col)):
        ctx.err(path, "row and col must be integers when given")
        row = col = None
    K = None
    if d.get("intrinsics") is not None:
        m = d["intrinsics"].get("intrinsic_matrix") if isinstance(d["intrinsics"], dict) else None
        ok = (isinstance(m, list) and len(m) == 3 and all(isinstance(r, list) and len(r) == 3 and all(_num(x) for x in r) for r in m))
        if not ok:
            ctx.err(f"{path}.intrinsics", "intrinsic_matrix must be a 3x3 matrix of finite numbers")
        else:
            K = [[float(x) for x in r] for r in m]
            if K[0][0] <= 0 or K[1][1] <= 0:
                ctx.err(f"{path}.intrinsics", "focal lengths must be positive")
            if [K[2][0], K[2][1], K[2][2]] != [0.0, 0.0, 1.0]:
                ctx.err(f"{path}.intrinsics", "last row of K must be [0, 0, 1]")
    t = q = None
    if d.get("extrinsics") is not None:
        e = d["extrinsics"]
        t = _vec(e.get("translation") if isinstance(e, dict) else None, ("x", "y", "z"), f"{path}.extrinsics.translation", ctx)
        q = _quat(e.get("rotation") if isinstance(e, dict) else None, f"{path}.extrinsics.rotation", ctx)
    declared = d.get("camera_convention") is not None
    conv = d.get("camera_convention") or "OpenGL"
    if conv not in ("OpenGL", "OpenCV"):
        ctx.err(path, f"camera_convention must be OpenGL or OpenCV, not {conv!r}")
        conv = "OpenGL"
    model, coeffs = None, {}
    if d.get("distortion") is not None:
        dd = d["distortion"]
        model = dd.get("model") if isinstance(dd, dict) else None
        c = dd.get("coefficients") if isinstance(dd, dict) else None
        if model not in DISTORTION_MODELS or not isinstance(c, dict) or not all(_num(v) for v in c.values()):
            ctx.err(f"{path}.distortion", "needs model brown-conrady|fisheye and numeric coefficients")
            model = None
        else:
            coeffs = {k: float(v) for k, v in c.items()}
    rot = d.get("rotation")
    fallback = f"camera_{row}_{col}" if row is not None and col is not None else f"camera_{index}"
    cal = CameraCal(str(d.get("name") or fallback), row, col, K, t, q, conv, declared, model, coeffs,
                    float(rot) if _num(rot) else None)
    return CameraImage(cal, asset)


def _parse_frame(i, f, ctx) -> Frame | None:
    path = f"frames[{i}]"
    if not isinstance(f, dict):
        ctx.err(path, "must be an object")
        return None
    pcd = f.get("pcd")
    if not isinstance(pcd, dict) or pcd.get("type") not in PCD_TYPES:
        ctx.err(f"{path}.pcd", f"needs a url and a type in {sorted(PCD_TYPES)}")
        pcd = {"type": None}
    passet = _asset("pcd", pcd, f"{path}.pcd", ctx)
    ego = None
    if f.get("ego_pose") is not None:
        e = f["ego_pose"]
        pos = _vec(e.get("position") if isinstance(e, dict) else None, ("x", "y", "z"), f"{path}.ego_pose.position", ctx)
        q = _quat(e.get("heading") if isinstance(e, dict) else None, f"{path}.ego_pose.heading", ctx)
        ego = Pose(pos, q) if pos and q else None
    cams = []
    for j, c in enumerate(f.get("images") or []):
        ci = _camera(c, f"{path}.images[{j}]", ctx, j)
        if ci:
            cams.append(ci)
    ts = f.get("timestamp")
    if ts is not None and not (_num(ts) or isinstance(ts, str)):
        ctx.err(path, "timestamp must be a number or a string")
        ts = None
    dz = f.get("default_z")
    return Frame(i, f.get("name"), ts, passet, str(pcd.get("type")), ego, float(dz) if _num(dz) else None, cams)


def _parse_ortho(i, o, ctx) -> OrthoImage | None:
    path = f"ortho_images[{i}]"
    if not isinstance(o, dict):
        ctx.err(path, "must be an object")
        return None
    asset = _asset("ortho_image", o, path, ctx)
    corners = o.get("corners")
    keys = ("top_left", "top_right", "bottom_right", "bottom_left")
    if not (isinstance(corners, dict) and all(isinstance(corners.get(k), dict) and _num(corners[k].get("x")) and _num(corners[k].get("y")) for k in keys)):
        ctx.err(path, "corners needs top_left, top_right, bottom_right, bottom_left with numeric x and y")
        return None
    hm, hasset = None, None
    if o.get("height_map") is not None:
        h = o["height_map"]
        if not (isinstance(h, dict) and h.get("encoding") == "rgb16" and _num(h.get("offset")) and _num(h.get("scale")) and h["scale"] > 0):
            ctx.err(f"{path}.height_map", "needs encoding 'rgb16', numeric offset and a positive scale")
        else:
            hm = {"encoding": "rgb16", "offset": float(h["offset"]), "scale": float(h["scale"])}
            hasset = _asset("height_map", h, f"{path}.height_map", ctx)
    return OrthoImage(i, asset, {k: {"x": float(corners[k]["x"]), "y": float(corners[k]["y"])} for k in keys}, hm, hasset)


def parse(manifest) -> tuple[NormalizedSequence, list[str]]:
    """Returns (sequence, warnings). Raises ManifestError with every problem found, or UnsupportedFormat."""
    if not isinstance(manifest, dict):
        raise ManifestError(["The manifest must be a JSON object."])
    attrs = manifest.get("attributes") if isinstance(manifest.get("attributes"), dict) else manifest
    if "sensors" in attrs:
        names = [f"{s.get('name')} ({s.get('task_type')})" for s in attrs["sensors"] if isinstance(s, dict)]
        raise UnsupportedFormat(["This is a multi-sensor sequence (sensors: " + ", ".join(names) + "). "
                                 "Multi-sensor samples are not supported by the ingestion module yet."])
    ctx = _Ctx()
    if isinstance(attrs.get("frames"), list):
        raw_frames, fmt = attrs["frames"], "segments:pointcloud-sequence"
    elif isinstance(attrs.get("pcd"), dict):
        raw_frames, fmt = [attrs], "segments:pointcloud"
    else:
        raise UnsupportedFormat(["Not a recognised Segments.ai 3D point cloud sample: expected 'frames' (sequence) or 'pcd' (single frame)."])
    if not raw_frames:
        raise ManifestError(["The sequence has no frames."])
    frames = [fr for i, f in enumerate(raw_frames) if (fr := _parse_frame(i, f, ctx))]
    ortho = [o for i, x in enumerate(attrs.get("ortho_images") or []) if (o := _parse_ortho(i, x, ctx))]
    names = [f.name for f in frames if f.name]
    if len(set(names)) != len(names):
        ctx.err("frames", "frame names are not unique")
    if ctx.errors:
        raise ManifestError(ctx.errors)
    sample = {k: manifest.get(k) for k in SAMPLE_FIELDS if k in manifest and isinstance(manifest, dict) and manifest is not attrs}
    meta = manifest.get("metadata") if manifest is not attrs else None
    if isinstance(meta, dict):
        sample["metadata"] = {k: v for k, v in meta.items() if isinstance(v, (str, int, float, bool, list)) and not (isinstance(v, str) and is_url(v))}
    return NormalizedSequence(fmt, sample, frames, ortho), ctx.warnings
