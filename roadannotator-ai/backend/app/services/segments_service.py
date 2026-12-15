"""Segments.ai gateway built only on the official `segments-ai` SDK.

Nothing here writes to Segments.ai in Phase 2: only get_* calls are used.
The SDK client is created lazily through `app.state.segments_client_factory`, so tests inject a fake.
Error messages never contain the API key.
"""
import re
from collections import Counter
from typing import Any, Callable

from sqlalchemy.orm import Session

from .secrets_store import SEGMENTS_KEY, SecretStore


class GatewayError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


_ERRORS = {
    "AuthenticationError": (401, "invalid_api_key", "Segments.ai rejected the API key."),
    "AuthorizationError": (403, "forbidden", "The API key is not allowed to access this resource."),
    "NotFoundError": (404, "not_found", "Segments.ai could not find that dataset or sample."),
    "APILimitError": (429, "rate_limited", "Segments.ai rate limit reached. Try again later."),
    "NetworkError": (503, "network", "Could not reach Segments.ai."),
    "TimeoutError": (504, "timeout", "Segments.ai did not answer in time."),
    "ValidationError": (422, "validation", "Segments.ai rejected the request as invalid."),
    "SubscriptionError": (402, "subscription", "The Segments.ai plan does not allow this action."),
}


def map_error(exc: Exception) -> GatewayError:
    if isinstance(exc, GatewayError):
        return exc
    name = type(exc).__name__
    if name in _ERRORS:
        return GatewayError(*_ERRORS[name])
    # The installed SDK validates connectivity in its constructor and can fail with unrelated
    # exception types when offline; report that as a connectivity problem, not a crash.
    return GatewayError(502, "sdk_error", f"Segments.ai request failed ({name}). Check connectivity and the API key.")


def default_client_factory(api_key: str):
    from segments import SegmentsClient  # imported lazily: the constructor contacts the API
    return SegmentsClient(api_key)


def to_plain(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {str(k): to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    for method in ("model_dump", "dict", "to_dict"):
        fn = getattr(obj, method, None)
        if callable(fn):
            try:
                return to_plain(fn())
            except Exception:
                continue
    return getattr(obj, "value", str(obj))


def enum_value(v: Any) -> str | None:
    if v is None:
        return None
    s = str(getattr(v, "value", v))
    return s.split(".")[-1].lower().replace("_", "-") if s.startswith("TaskType.") else s


def connect(app_state, db: Session):
    store: SecretStore = app_state.secrets
    key = store.get(db, SEGMENTS_KEY)
    if not key:
        raise GatewayError(409, "no_api_key", "No Segments.ai API key is configured.")
    try:
        return app_state.segments_client_factory(key)
    except Exception as exc:
        raise map_error(exc) from None


def call(fn: Callable, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except GatewayError:
        raise
    except Exception as exc:
        raise map_error(exc) from None


def test_connection(client) -> dict:
    user = call(client.get_user)
    return {"username": getattr(user, "username", None)}


def list_datasets(client) -> list[dict]:
    out = []
    for ds in call(client.get_datasets):
        out.append({
            "identifier": getattr(ds, "full_name", None) or getattr(ds, "name", None),
            "name": getattr(ds, "name", None),
            "task_type": enum_value(getattr(ds, "task_type", None)),
            "samples_count": getattr(ds, "samples_count", None),
            "description": getattr(ds, "description", None),
        })
    return out


def dataset_details(client, identifier: str) -> dict:
    ds = call(client.get_dataset, identifier)
    attrs = to_plain(getattr(ds, "task_attributes", None)) or {}
    categories = [
        {"id": c.get("id"), "name": c.get("name")}
        for c in (attrs.get("categories") or []) if isinstance(c, dict)
    ]
    # The object-attribute format is not verified against live data (V-9): collect names best-effort.
    attr_names: list[str] = []
    raw_attrs = attrs.get("attributes")
    if isinstance(raw_attrs, list):
        attr_names = [a["name"] for a in raw_attrs if isinstance(a, dict) and isinstance(a.get("name"), str)]
    labelsets = [
        {"name": getattr(l, "name", None), "is_groundtruth": getattr(l, "is_groundtruth", None)}
        for l in call(client.get_labelsets, identifier)
    ]
    return {
        "identifier": identifier,
        "task_type": enum_value(getattr(ds, "task_type", None)),
        "samples_count": getattr(ds, "samples_count", None),
        "enable_object_linking": getattr(ds, "enable_object_linking", None),
        "enable_interpolation": getattr(ds, "enable_interpolation", None),
        "enable_label_status_verified": getattr(ds, "enable_label_status_verified", None),
        "categories": categories,
        "attribute_names": attr_names,
        "task_attribute_keys": sorted(attrs.keys()),
        "labelsets": labelsets,
    }


class ScanCancelled(Exception):
    pass


def scan_samples(client, identifier: str, labelset: str, progress: Callable[[float, str], None],
                 cancelled: Callable[[], bool], max_pages: int = 50, per_page: int = 500) -> dict:
    """Counts only: label statuses, metadata keys, name shapes. No sample contents or URLs are kept."""
    statuses: Counter = Counter()
    meta_keys: Counter = Counter()
    shapes: Counter = Counter()
    seen = 0
    truncated = False
    for page in range(1, max_pages + 1):
        if cancelled():
            raise ScanCancelled()
        batch = call(client.get_samples, identifier, labelset=labelset, per_page=per_page, page=page)
        if not batch:
            break
        for s in batch:
            seen += 1
            label = getattr(s, "label", None)
            status = enum_value(getattr(label, "label_status", None)) if label else None
            statuses[status or "NO_LABEL"] += 1
            for k in (to_plain(getattr(s, "metadata", None)) or {}):
                meta_keys[str(k)] += 1
            shapes[re.sub(r"\d", "#", str(getattr(s, "name", "") or ""))[:60]] += 1
        progress(min(0.95, page / max_pages), f"Scanned {seen} samples")
        if len(batch) < per_page:
            break
    else:
        truncated = True
    return {
        "identifier": identifier,
        "labelset": labelset,
        "samples_scanned": seen,
        "truncated": truncated,
        "label_status_counts": dict(statuses),
        "metadata_keys": dict(meta_keys),
        "sample_name_shapes": dict(shapes.most_common(10)),
    }
