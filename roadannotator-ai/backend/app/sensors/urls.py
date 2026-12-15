"""URL handling for sensor assets.

Signed URLs are temporary credentials. They are detected, stripped on ingestion, and never stored, logged or returned.
"""
import re
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qs, urlparse, urlunparse

SIGNING_KEYS = {"x-amz-signature", "x-amz-credential", "x-amz-security-token", "x-amz-algorithm", "x-amz-date",
                "x-amz-expires", "x-amz-signedheaders", "signature", "googleaccessid", "sig", "token", "expires"}
URL_RE = re.compile(r"https?://[^\s\"'<>]+")


def is_url(value) -> bool:
    return isinstance(value, str) and value.startswith(("http://", "https://"))


def has_signature(url: str) -> bool:
    return bool({k.lower() for k in parse_qs(urlparse(url).query)} & SIGNING_KEYS)


def without_query(url: str) -> str:
    p = urlparse(url)
    return urlunparse((p.scheme, p.netloc, p.path, "", "", ""))


def signature_expiry(url: str) -> datetime | None:
    """Expiry time encoded in an AWS-style signed URL (X-Amz-Date + X-Amz-Expires), else None."""
    qs = {k.lower(): v for k, v in parse_qs(urlparse(url).query).items()}
    try:
        start = datetime.strptime(qs["x-amz-date"][0], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
        return start + timedelta(seconds=int(qs["x-amz-expires"][0]))
    except (KeyError, ValueError, IndexError):
        return None


def describe(url: str) -> dict:
    """What a browser may be told about an asset: never the host path prefix, bucket or query."""
    p = urlparse(url)
    host = (p.hostname or "").lower()
    kind = "aws-s3" if host.endswith("amazonaws.com") else "segments-assets" if host.endswith("segments.ai") else "other"
    tail = p.path.rsplit("/", 1)[-1]
    return {"host_kind": kind, "extension": tail.rsplit(".", 1)[-1].lower() if "." in tail else "", "name": tail[:80]}


def redact_text(text: str) -> str:
    return URL_RE.sub("<url>", text)
