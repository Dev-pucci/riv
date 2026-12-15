"""Timestamp unit inference, ordering checks and sampling-regime analysis."""
import statistics

_UNITS = (("s", 1.0), ("ms", 1e3), ("us", 1e6), ("ns", 1e9))
_EPOCH_MIN, _EPOCH_MAX = 946_684_800, 4_102_444_800  # years 2000 to 2100


def infer_unit(values: list) -> dict:
    nums = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if len(nums) != len(values) or not nums:
        return {"unit": None, "confidence": "unknown", "note": "Timestamps are missing or not numeric."}
    med = statistics.median(nums)
    fits = [u for u, scale in _UNITS if _EPOCH_MIN <= med / scale <= _EPOCH_MAX]
    if len(fits) == 1:
        return {"unit": fits[0], "confidence": "high",
                "note": "Only this unit places the timestamps between the years 2000 and 2100 (an inference, not a declaration)."}
    if not fits:
        return {"unit": None, "confidence": "unknown", "note": "No standard unit gives a plausible calendar date; values may be relative."}
    return {"unit": fits[0], "confidence": "ambiguous", "candidates": fits, "note": "More than one unit is plausible."}


def analyse(values: list, unit: str | None) -> dict:
    nums = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    out: dict = {"count": len(values), "unit_inferred": unit}
    if unit is None or len(nums) != len(values) or len(nums) < 2:
        return {**out, "usable": False}
    scale = dict(_UNITS)[unit]
    ms = [v / scale * 1000.0 for v in nums]
    deltas = [b - a for a, b in zip(ms, ms[1:])]
    out.update(
        usable=True,
        span_s=round((ms[-1] - ms[0]) / 1000.0, 3),
        monotonic=all(d > 0 for d in deltas),
        duplicate_count=sum(1 for d in deltas if d == 0),
        delta_ms={"min": round(min(deltas), 3), "median": round(statistics.median(deltas), 3), "max": round(max(deltas), 3)},
        median_fps=round(1000.0 / statistics.median(deltas), 3) if statistics.median(deltas) > 0 else None,
    )
    # Regimes: consecutive deltas that agree to within 5 ms are one sampling regime.
    regimes: list[dict] = []
    for i, d in enumerate(deltas):
        if regimes and abs(regimes[-1]["delta_ms"] - d) <= 5.0:
            regimes[-1]["count"] += 1
            regimes[-1]["end_frame"] = i + 1
        else:
            regimes.append({"start_frame": i, "end_frame": i + 1, "delta_ms": round(d, 1), "count": 1})
    out["regimes"] = regimes
    return out
