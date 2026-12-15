"""Lens distortion models and the interpretation question.

The Segments.ai documentation defines the Brown-Conrady model by k1, k2, k3, p1, p2 and notes that k4 and k5 are not used.
The supplied manifest's coefficients also include k4, k5 and k6, which matches the OpenCV *rational* model
(radial factor = (1 + k1 r2 + k2 r4 + k3 r6) / (1 + k4 r2 + k5 r4 + k6 r6)). The two readings give very different pixels,
so the interpretation is always explicit here and is reported as UNVERIFIED until it is checked against real data
(project LiDAR points into a camera image and compare with visible edges).
"""
import math

import numpy as np

DOCUMENTED = "brown_conrady_documented"   # k1, k2, k3, p1, p2 only
RATIONAL = "opencv_rational"              # k1..k6, p1, p2
FISHEYE = "opencv_fisheye"                # k1..k4 (equidistant)
INTERPRETATIONS = (DOCUMENTED, RATIONAL, FISHEYE)


def candidates(model: str | None, coefficients: dict | None) -> list[str]:
    if not model or model == "none":
        return []
    if model == "fisheye":
        return [FISHEYE]
    c = coefficients or {}
    extra = any(abs(float(c.get(k, 0) or 0)) > 0 for k in ("k4", "k5", "k6"))
    return [DOCUMENTED, RATIONAL] if extra else [DOCUMENTED]


def _pick(model, coefficients, interpretation):
    if not model or model == "none":
        return None
    if interpretation is None:
        cands = candidates(model, coefficients)
        if len(cands) != 1:
            raise ValueError("Distortion interpretation is ambiguous for these coefficients; choose one explicitly "
                             f"from {cands}.")
        interpretation = cands[0]
    if interpretation not in INTERPRETATIONS:
        raise ValueError(f"Unknown distortion interpretation '{interpretation}'.")
    return interpretation


def _brown(x, y, c, rational):
    r2 = x * x + y * y
    num = 1 + c.get("k1", 0) * r2 + c.get("k2", 0) * r2**2 + c.get("k3", 0) * r2**3
    den = (1 + c.get("k4", 0) * r2 + c.get("k5", 0) * r2**2 + c.get("k6", 0) * r2**3) if rational else 1.0
    s = num / den
    p1, p2 = c.get("p1", 0), c.get("p2", 0)
    return (x * s + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y * s + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y)


def _fisheye(x, y, c):
    r = np.sqrt(x * x + y * y)
    th = np.arctan(r)
    t2 = th * th
    thd = th * (1 + c.get("k1", 0) * t2 + c.get("k2", 0) * t2**2 + c.get("k3", 0) * t2**3 + c.get("k4", 0) * t2**4)
    scale = np.where(r > 1e-12, thd / np.where(r > 1e-12, r, 1), 1.0)
    return x * scale, y * scale


def distort(x, y, model, coefficients, interpretation=None):
    """Normalised undistorted coordinates -> normalised distorted coordinates."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    interp = _pick(model, coefficients, interpretation)
    if interp is None:
        return x, y
    c = {k: float(v) for k, v in (coefficients or {}).items()}
    if interp == FISHEYE:
        return _fisheye(x, y, c)
    return _brown(x, y, c, rational=(interp == RATIONAL))


def undistort(xd, yd, model, coefficients, interpretation=None, iterations: int = 60):
    """Inverse of distort() by damped fixed-point iteration (suitable for moderate distortion)."""
    xd, yd = np.asarray(xd, float), np.asarray(yd, float)
    interp = _pick(model, coefficients, interpretation)
    if interp is None:
        return xd, yd
    x, y = xd.copy(), yd.copy()
    for _ in range(iterations):
        fx, fy = distort(x, y, model, coefficients, interp)
        x, y = x - 0.7 * (fx - xd), y - 0.7 * (fy - yd)
    return x, y


def diagnose(model, coefficients, K, image_size: tuple[int, int]) -> dict:
    """How much the interpretation matters for this camera, and which readings are physically plausible."""
    cands = candidates(model, coefficients)
    w, h = image_size
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    pts = {"corner": ((w - cx) / fx, (h - cy) / fy), "edge_mid": ((w - cx) / fx, 0.0)}
    out = {"model": model, "candidates": cands, "image_size": list(image_size), "readings": {}}
    pix = {}
    for interp in cands:
        reading = {}
        for name, (xn, yn) in pts.items():
            xd, yd = distort(np.array([xn]), np.array([yn]), model, coefficients, interp)
            r_u, r_d = math.hypot(xn, yn), float(math.hypot(xd[0], yd[0]))
            reading[name] = {"radial_factor": round(r_d / r_u, 4) if r_u else 1.0}
            pix[(interp, name)] = (float(xd[0]) * fx, float(yd[0]) * fy)
        # a usable lens model maps radius monotonically and keeps the factor within a sane range
        rs = np.linspace(0.0, math.hypot(*pts["corner"]), 200)
        xd, yd = distort(rs, np.zeros_like(rs), model, coefficients, interp)
        monotonic = bool(np.all(np.diff(np.hypot(xd, yd)) > 0))
        s = reading["corner"]["radial_factor"]
        reading["plausible"] = monotonic and 0.2 <= s <= 3.0
        out["readings"][interp] = reading
    if len(cands) == 2:
        out["interpretation_difference_px"] = {
            name: round(math.hypot(pix[(cands[0], name)][0] - pix[(cands[1], name)][0],
                                   pix[(cands[0], name)][1] - pix[(cands[1], name)][1]), 1) for name in pts}
        plaus = [i for i in cands if out["readings"][i]["plausible"]]
        out["status"] = ("one_reading_plausible" if len(plaus) == 1 else "ambiguous_verify")
        out["suggested_interpretation"] = plaus[0] if len(plaus) == 1 else None
    else:
        out["status"] = "single_reading"
        out["suggested_interpretation"] = cands[0] if cands else None
    out["verified"] = False
    return out
