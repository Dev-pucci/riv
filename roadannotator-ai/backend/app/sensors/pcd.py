"""PCD (Point Cloud Data) v0.7 reader for ASCII and binary files.

Segments.ai supports only ASCII or binary PCD (not `binary_compressed`), so compressed files are rejected with a clear message.
Header inspection needs only the first few kilobytes, so large clouds can be checked without downloading them.
"""
import math
from dataclasses import dataclass

import numpy as np

MAX_HEADER_BYTES = 16384
MAX_POINTS = 30_000_000
_TYPES = {("F", 4): "<f4", ("F", 8): "<f8", ("U", 1): "u1", ("U", 2): "<u2", ("U", 4): "<u4", ("U", 8): "<u8",
          ("I", 1): "i1", ("I", 2): "<i2", ("I", 4): "<i4", ("I", 8): "<i8"}


class PcdError(ValueError):
    pass


@dataclass
class PcdHeader:
    version: str
    fields: list[str]
    sizes: list[int]
    types: list[str]
    counts: list[int]
    width: int
    height: int
    points: int
    data: str
    header_len: int

    def dtype(self) -> np.dtype:
        spec = []
        for f, s, t, c in zip(self.fields, self.sizes, self.types, self.counts):
            code = _TYPES.get((t, s))
            if code is None:
                raise PcdError(f"Unsupported field type {t}{s} for '{f}'.")
            spec.append((f, code) if c == 1 else (f, code, (c,)))
        return np.dtype(spec)


def parse_header(data: bytes) -> PcdHeader:
    head = data[:MAX_HEADER_BYTES]
    pos, meta = 0, {}
    while True:
        nl = head.find(b"\n", pos)
        if nl < 0:
            raise PcdError("The PCD header is incomplete or too long (no DATA line found).")
        line = head[pos:nl].decode("ascii", "replace").strip()
        pos = nl + 1
        if not line or line.startswith("#"):
            continue
        key, _, rest = line.partition(" ")
        meta[key.upper()] = rest.strip()
        if key.upper() == "DATA":
            break
    try:
        fields = meta["FIELDS"].split()
        n = len(fields)
        sizes = [int(x) for x in meta["SIZE"].split()]
        types = meta["TYPE"].split()
        counts = [int(x) for x in meta.get("COUNT", " ".join("1" * n)).split()]
        width, height, points = int(meta["WIDTH"]), int(meta.get("HEIGHT", "1")), int(meta["POINTS"])
    except (KeyError, ValueError) as exc:
        raise PcdError(f"The PCD header is missing or has an invalid field ({exc}).") from None
    if not (len(sizes) == len(types) == len(counts) == n):
        raise PcdError("FIELDS, SIZE, TYPE and COUNT in the PCD header do not have the same length.")
    if width * height != points:
        raise PcdError("WIDTH x HEIGHT does not equal POINTS in the PCD header.")
    kind = meta["DATA"].split()[0].lower()
    if kind == "binary_compressed":
        raise PcdError("binary_compressed PCD files are not supported (Segments.ai accepts ASCII or binary only).")
    if kind not in ("ascii", "binary"):
        raise PcdError(f"Unknown PCD DATA type '{kind}'.")
    return PcdHeader(meta.get("VERSION", "?"), fields, sizes, types, counts, width, height, points, kind, pos)


def read_points(data: bytes, header: PcdHeader | None = None) -> np.ndarray:
    h = header or parse_header(data)
    if h.points > MAX_POINTS:
        raise PcdError(f"The cloud has {h.points} points; the limit is {MAX_POINTS}.")
    dt = h.dtype()
    body = data[h.header_len:]
    if h.data == "binary":
        need = h.points * dt.itemsize
        if len(body) < need:
            raise PcdError(f"The binary body is {len(body)} bytes but {need} are required.")
        return np.frombuffer(body, dtype=dt, count=h.points)
    values = np.array(body.decode("ascii", "replace").split(), dtype=np.float64)
    cols = sum(h.counts)
    if values.size != h.points * cols:
        raise PcdError("The ASCII body does not contain POINTS x columns values.")
    grid = values.reshape(h.points, cols)
    out = np.empty(h.points, dtype=dt)
    i = 0
    for name, c in zip(h.fields, h.counts):
        out[name] = grid[:, i] if c == 1 else grid[:, i:i + c]
        i += c
    return out


def summarise(header: PcdHeader, points: np.ndarray | None = None) -> dict:
    s = {"version": header.version, "data": header.data, "points": header.points, "fields": header.fields,
         "has_xyz": all(f in header.fields for f in "xyz"), "has_intensity": "intensity" in header.fields,
         "has_rgb": "rgb" in header.fields or "rgba" in header.fields,
         "xyz_are_float32": all(t == "F" and sz == 4 for f, t, sz in zip(header.fields, header.types, header.sizes) if f in "xyz"),
         "organized": header.height > 1}
    if points is not None and s["has_xyz"] and len(points):
        xyz = np.stack([points["x"], points["y"], points["z"]], axis=1).astype(np.float64)
        finite = np.isfinite(xyz).all(axis=1)
        s["nonfinite_points"] = int((~finite).sum())
        if finite.any():
            lo, hi = xyz[finite].min(axis=0), xyz[finite].max(axis=0)
            s["bounds"] = {a: [round(float(l), 3), round(float(u), 3)] for a, l, u in zip("xyz", lo, hi)}
            s["max_range_m"] = round(float(np.linalg.norm(xyz[finite][:, :2], axis=1).max()), 2)
        if s["has_intensity"]:
            it = points["intensity"].astype(np.float64)
            it = it[np.isfinite(it)]
            if it.size:
                s["intensity_range"] = [round(float(it.min()), 3), round(float(it.max()), 3)]
    return s
