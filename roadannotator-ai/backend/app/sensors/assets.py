"""Authorised retrieval of sensor assets.

Rules: HTTPS only; host must match an allow-list; redirects are not followed; size and time limits; the URL never
appears in an error message. Fresh signed URLs come from the official SDK at the moment of use and are not stored.
"""
from urllib.parse import urlparse

import httpx

DEFAULT_ALLOWED_SUFFIXES = ("amazonaws.com", "segments.ai")


class AssetError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


def check_url(url: str, allowed_suffixes=DEFAULT_ALLOWED_SUFFIXES) -> None:
    p = urlparse(url)
    host = (p.hostname or "").lower()
    if p.scheme != "https":
        raise AssetError("insecure_url", "Only https asset links are fetched.")
    if not any(host == s or host.endswith("." + s) for s in allowed_suffixes):
        raise AssetError("host_not_allowed", "The asset host is not on the allow-list (RA_ASSET_HOSTS).")


def fetch(url: str, *, max_bytes: int, range_bytes: int | None = None, timeout: float = 30.0,
          allowed_suffixes=DEFAULT_ALLOWED_SUFFIXES, transport: httpx.BaseTransport | None = None) -> bytes:
    check_url(url, allowed_suffixes)
    headers = {"Range": f"bytes=0-{range_bytes - 1}"} if range_bytes else {}
    limit = range_bytes or max_bytes
    try:
        with httpx.Client(follow_redirects=False, timeout=timeout, transport=transport) as client:
            with client.stream("GET", url, headers=headers) as r:
                if r.status_code in (401, 403):
                    raise AssetError("access_denied", "Access was refused. The temporary link may have expired or "
                                                      "this account may not be authorised for the asset.")
                if r.status_code == 404:
                    raise AssetError("not_found", "The asset no longer exists at its location.")
                if 300 <= r.status_code < 400:
                    raise AssetError("redirect_blocked", "The asset host tried to redirect; redirects are not followed.")
                if r.status_code not in (200, 206):
                    raise AssetError("http_error", f"The asset host answered with HTTP {r.status_code}.")
                buf = bytearray()
                for chunk in r.iter_bytes():
                    buf += chunk
                    if len(buf) >= limit:
                        if range_bytes:
                            return bytes(buf[:range_bytes])  # server ignored Range: keep only the head
                        raise AssetError("too_large", f"The asset is larger than the {max_bytes // (1024 * 1024)} MB limit.")
                return bytes(buf)
    except AssetError:
        raise
    except httpx.TimeoutException:
        raise AssetError("timeout", "The asset host did not answer in time.") from None
    except httpx.HTTPError as exc:
        raise AssetError("network", f"Could not reach the asset host ({type(exc).__name__}).") from None
