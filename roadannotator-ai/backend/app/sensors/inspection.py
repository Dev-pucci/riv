"""Asset inspection job: fresh signed links from the official SDK, bounded downloads, header-level checks.

Nothing downloaded is stored. Results contain sizes, formats and statistics only, never URLs.
"""
import io
from typing import Callable

import numpy as np
from PIL import Image

from . import heightmap, pcd
from .assets import AssetError, fetch

HEAD_BYTES = 256 * 1024
PCD_HEADER_BYTES = 16384
PCD_FULL_LIMIT = 60 * 1024 * 1024
IMAGE_LIMIT = 80 * 1024 * 1024


def signed_locator(node) -> str | None:
    """The temporary link for an asset object returned by the SDK: `signed_url` if present, else a signed `url`."""
    from .urls import has_signature, is_url
    if not isinstance(node, dict):
        return None
    if is_url(node.get("signed_url")):
        return node["signed_url"]
    if is_url(node.get("url")) and has_signature(node["url"]):
        return node["url"]
    return None


def signed_map(attributes: dict) -> dict:
    """{('pcd', frame): url, ('camera', frame, name): url, ('ortho', i): url, ('height', i): url} from fresh sample attributes."""
    out = {}
    frames = attributes.get("frames") if isinstance(attributes.get("frames"), list) else [attributes]
    for i, f in enumerate(frames):
        if (u := signed_locator(f.get("pcd"))):
            out[("pcd", i)] = u
        for c in f.get("images") or []:
            if (u := signed_locator(c)) and c.get("name"):
                out[("camera", i, c["name"])] = u
    for i, o in enumerate(attributes.get("ortho_images") or []):
        if (u := signed_locator(o)):
            out[("ortho", i)] = u
        if (u := signed_locator(o.get("height_map"))):
            out[("height", i)] = u
    return out


def _try(errors: list, label: str, fn: Callable):
    try:
        return fn()
    except AssetError as exc:
        errors.append({"asset": label, "code": exc.code, "message": exc.message})
    except (pcd.PcdError, heightmap.HeightMapError) as exc:
        errors.append({"asset": label, "code": "invalid_asset", "message": str(exc)})
    except Exception as exc:  # recorded, never swallowed
        errors.append({"asset": label, "code": "unexpected", "message": type(exc).__name__})
    return None


def inspect(manifest_report: dict, ortho_specs: list[dict], fresh: dict, frame_indices: list[int], include_ortho: bool,
            *, allowed_hosts, transport, progress, cancelled) -> dict:
    kw = dict(allowed_suffixes=allowed_hosts, transport=transport)
    errors: list[dict] = []
    result: dict = {"frames": {}, "ortho": [], "errors": errors, "assets_checked": 0}
    cams = {c["name"]: c for c in manifest_report.get("cameras", [])}
    steps = max(1, len(frame_indices) * (1 + len(cams)) + (2 * len(ortho_specs) if include_ortho else 0))
    done = 0

    def tick(msg):
        nonlocal done
        done += 1
        result["assets_checked"] = done
        progress(min(0.95, done / steps), msg)

    for fi in frame_indices:
        if cancelled():
            break
        fr = result["frames"].setdefault(str(fi), {"pcd": None, "cameras": {}})
        if (url := fresh.get(("pcd", fi))):
            def do_pcd(url=url):
                head = pcd.parse_header(fetch(url, max_bytes=PCD_HEADER_BYTES, range_bytes=PCD_HEADER_BYTES, **kw))
                info = pcd.summarise(head)
                size_needed = head.points * head.dtype().itemsize if head.data == "binary" else None
                if size_needed is not None and size_needed + head.header_len <= PCD_FULL_LIMIT:
                    data = fetch(url, max_bytes=PCD_FULL_LIMIT, **kw)
                    info = pcd.summarise(head, pcd.read_points(data, head))
                return info
            fr["pcd"] = _try(errors, f"pcd[{fi}]", do_pcd)
        else:
            errors.append({"asset": f"pcd[{fi}]", "code": "no_link", "message": "Segments.ai returned no link for this asset."})
        tick(f"Checked point cloud of frame {fi}")
        for name, cam in cams.items():
            if cancelled():
                break
            url = fresh.get(("camera", fi, name))
            if not url:
                errors.append({"asset": f"camera[{fi}:{name}]", "code": "no_link", "message": "No link returned."})
            else:
                def do_img(url=url, cam=cam):
                    img = Image.open(io.BytesIO(fetch(url, max_bytes=IMAGE_LIMIT, range_bytes=HEAD_BYTES, **kw)))
                    info = {"format": img.format, "size": list(img.size), "mode": img.mode}
                    if cam.get("image_size_inferred"):
                        ex = cam["image_size_inferred"]
                        info["matches_inferred_size_within_1pct"] = bool(
                            abs(img.size[0] - ex[0]) <= 0.01 * img.size[0] and abs(img.size[1] - ex[1]) <= 0.01 * img.size[1])
                    return info
                fr["cameras"][name] = _try(errors, f"camera[{fi}:{name}]", do_img)
            tick(f"Checked {name}")
    if include_ortho:
        for i, spec in enumerate(ortho_specs):
            if cancelled():
                break
            entry = {"index": i, "ortho_image": None, "height_map": None}
            if (url := fresh.get(("ortho", i))):
                def do_ortho(url=url):
                    img = Image.open(io.BytesIO(fetch(url, max_bytes=IMAGE_LIMIT, **kw)))
                    return {"format": img.format, "size": list(img.size), "mode": img.mode}
                entry["ortho_image"] = _try(errors, f"ortho[{i}]", do_ortho)
            else:
                errors.append({"asset": f"ortho[{i}]", "code": "no_link", "message": "No link returned."})
            tick(f"Checked ortho image {i}")
            hm = spec.get("height_map")
            if hm and (url := fresh.get(("height", i))):
                def do_hm(url=url, hm=hm):
                    rgb = heightmap.load_png_rgb(fetch(url, max_bytes=IMAGE_LIMIT, **kw))
                    _, stats = heightmap.decode_rgb16(rgb, hm["offset"], hm["scale"])
                    return stats
                entry["height_map"] = _try(errors, f"height_map[{i}]", do_hm)
            tick(f"Checked height map {i}")
            result["ortho"].append(entry)
    progress(1.0, "Done")
    return result
