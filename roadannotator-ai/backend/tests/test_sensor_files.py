import io
import json

import httpx
import numpy as np
import pytest
from PIL import Image

from app.sensors import assets, heightmap, pcd, urls

SIGNED = ("https://bkt.s3-accelerate.amazonaws.com/secret-project/seq/pcd/000001.pcd?X-Amz-Algorithm=AWS4-HMAC-SHA256"
          "&X-Amz-Credential=KEY%2Fscope&X-Amz-Date=20261209T180800Z&X-Amz-Expires=86400&X-Amz-Signature=abc123")


def png(arr, mode="RGB"):
    b = io.BytesIO()
    Image.fromarray(arr, mode).save(b, "PNG")
    return b.getvalue()


# ---- urls
def test_signature_detection_stripping_and_expiry():
    assert urls.has_signature(SIGNED) and not urls.has_signature("https://x.com/a.png?v=2")
    stripped = urls.without_query(SIGNED)
    assert "?" not in stripped and "Signature" not in stripped and "abc123" not in stripped
    assert urls.signature_expiry(SIGNED).isoformat() == "2026-12-10T18:08:00+00:00"
    assert urls.signature_expiry("https://x.com/a.png") is None


def test_describe_never_leaks_bucket_or_path_prefix():
    d = urls.describe(SIGNED)
    assert d == {"host_kind": "aws-s3", "extension": "pcd", "name": "000001.pcd"}
    assert "bkt" not in json.dumps(d) and "secret-project" not in json.dumps(d)
    assert urls.redact_text(f"failed for {SIGNED} twice") == "failed for <url> twice"


# ---- height map (official formula)
def test_documented_example_decodes_to_two_metres():
    rgb = np.array([[[4, 176, 255]]], np.uint8)
    z, st = heightmap.decode_rgb16(rgb, offset=-10.0, scale=0.01)
    assert z[0, 0] == pytest.approx(2.0, abs=1e-5) and st["measured_fraction"] == 1.0


def test_blue_channel_semantics_and_no_data():
    rgb = np.array([[[0, 100, 255], [0, 100, 128], [9, 9, 0], [0, 100, 77]]], np.uint8)
    z, st = heightmap.decode_rgb16(rgb, -5.95, 0.01)
    assert z[0, 0] == pytest.approx(-4.95, abs=1e-5) and z[0, 1] == pytest.approx(-4.95, abs=1e-5)
    assert np.isnan(z[0, 2]) and np.isnan(z[0, 3])
    assert (st["measured_fraction"], st["filled_fraction"], st["no_data_fraction"], st["unexpected_blue_values"]) == (0.25, 0.25, 0.25, 1)


def test_encode_decode_roundtrip_and_range_check():
    z = np.array([[0.0, 1.234, np.nan], [10.0, -5.95, 100.0]])
    z2, _ = heightmap.decode_rgb16(heightmap.encode_height(z, -5.95, 0.01), -5.95, 0.01)
    assert np.allclose(z2[~np.isnan(z)], z[~np.isnan(z)], atol=0.006) and np.isnan(z2[0, 2])
    with pytest.raises(heightmap.HeightMapError):
        heightmap.encode_height(np.array([[1000.0]]), -5.95, 0.01)   # does not fit 16 bits


def test_png_loader_rejects_lossy_or_wrong_modes():
    rgb = np.zeros((4, 4, 3), np.uint8)
    assert heightmap.load_png_rgb(png(rgb)).shape == (4, 4, 3)
    jpeg = io.BytesIO()
    Image.fromarray(rgb).save(jpeg, "JPEG")
    for bad in (jpeg.getvalue(), png(np.zeros((4, 4, 4), np.uint8), "RGBA"), png(np.zeros((4, 4), np.uint8), "L"), b"not an image"):
        with pytest.raises(heightmap.HeightMapError):
            heightmap.load_png_rgb(bad)


def test_ortho_geometry_mapping_and_sampling():
    c = {"top_left": {"x": -10, "y": 10}, "top_right": {"x": 10, "y": 10}, "bottom_right": {"x": 10, "y": -10}, "bottom_left": {"x": -10, "y": -10}}
    g = heightmap.OrthoGeometry(c)
    assert g.size_m == (20.0, 20.0) and g.parallelogram_error == 0
    assert np.allclose(g.world_to_st([[-10, 10], [10, -10], [0, 0]]), [[0, 0], [1, 1], [0.5, 0.5]])
    grid = np.arange(16, dtype=np.float32).reshape(4, 4)
    out = g.sample(grid, [[-9, 9], [9, -9], [0, 0], [50, 0]])
    assert out[0] == grid[0, 0] and out[1] == grid[3, 3] and out[2] == grid[2, 2] and np.isnan(out[3])
    assert np.allclose(g.pixel_center_to_world([0], [0], 4, 4), [[-7.5, 7.5]])
    assert bool(g.contains([[0, 0]])[0]) and not bool(g.contains([[11, 0]])[0])


def test_ortho_parallelogram_and_degenerate_corners():
    skew = {"top_left": {"x": 0, "y": 10}, "top_right": {"x": 10, "y": 10}, "bottom_right": {"x": 15, "y": 0}, "bottom_left": {"x": 5, "y": 0}}
    assert heightmap.OrthoGeometry(skew).parallelogram_error == 0
    bad = {**skew, "bottom_right": {"x": 99, "y": 0}}
    assert heightmap.OrthoGeometry(bad).parallelogram_error > 0.1
    flat = {k: {"x": i, "y": 0} for i, k in enumerate(("top_left", "top_right", "bottom_right", "bottom_left"))}
    with pytest.raises(heightmap.HeightMapError):
        heightmap.OrthoGeometry(flat)


# ---- pcd
def make_pcd(kind="binary", n=5, fields=("x", "y", "z", "intensity"), extra_header=""):
    rng = np.random.default_rng(0)
    pts = rng.uniform(-30, 30, size=(n, len(fields))).astype("<f4")
    head = (f"# .PCD v0.7\nVERSION .7\nFIELDS {' '.join(fields)}\nSIZE {' '.join('4' * len(fields))}\nTYPE {' '.join('F' * len(fields))}\n"
            f"COUNT {' '.join('1' * len(fields))}\nWIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\n{extra_header}DATA {kind}\n")
    body = pts.tobytes() if kind == "binary" else ("\n".join(" ".join(repr(float(v)) for v in row) for row in pts) + "\n").encode()
    return head.encode() + body, pts


@pytest.mark.parametrize("kind", ["binary", "ascii"])
def test_pcd_roundtrip_and_summary(kind):
    data, pts = make_pcd(kind)
    h = pcd.parse_header(data)
    arr = pcd.read_points(data, h)
    assert h.points == 5 and h.fields == ["x", "y", "z", "intensity"]
    assert np.allclose(np.stack([arr["x"], arr["y"], arr["z"]], 1), pts[:, :3], atol=1e-4)
    s = pcd.summarise(h, arr)
    assert s["has_xyz"] and s["has_intensity"] and s["xyz_are_float32"] and s["nonfinite_points"] == 0
    assert s["bounds"]["x"][0] == pytest.approx(float(pts[:, 0].min()), abs=1e-3)


def test_pcd_header_only_from_a_prefix_of_a_large_file():
    data, _ = make_pcd("binary", n=100_000)
    h = pcd.parse_header(data[:4096])
    assert h.points == 100_000 and h.data == "binary" and h.dtype().itemsize == 16
    assert pcd.summarise(h)["points"] == 100_000


@pytest.mark.parametrize("mutate,msg", [
    (lambda d: d.replace(b"DATA binary", b"DATA binary_compressed"), "binary_compressed"),
    (lambda d: d.replace(b"WIDTH 5", b"WIDTH 6"), "WIDTH"),
    (lambda d: d.replace(b"DATA binary", b"DATA zip"), "Unknown PCD DATA"),
    (lambda d: d.replace(b"SIZE 4 4 4 4", b"SIZE 4 4 4"), "same length"),
    (lambda d: d.split(b"DATA")[0], "incomplete"),
])
def test_pcd_header_errors(mutate, msg):
    data, _ = make_pcd("binary")
    with pytest.raises(pcd.PcdError, match=msg):
        pcd.parse_header(mutate(data))


def test_pcd_truncated_body_and_point_limit():
    data, _ = make_pcd("binary")
    with pytest.raises(pcd.PcdError, match="required"):
        pcd.read_points(data[:-8])
    with pytest.raises(pcd.PcdError, match="limit"):
        pcd.read_points(data.replace(b"POINTS 5", b"POINTS 999999999").replace(b"WIDTH 5", b"WIDTH 999999999"))


def test_pcd_rgb_and_nonfinite_points():
    data, _ = make_pcd("ascii", fields=("x", "y", "z", "rgb"))
    h = pcd.parse_header(data)
    assert pcd.summarise(h)["has_rgb"] and not pcd.summarise(h)["has_intensity"]
    arr = pcd.read_points(data)
    arr["x"][0] = np.nan
    assert pcd.summarise(h, arr)["nonfinite_points"] == 1


# ---- assets
def handler_for(status=200, body=b"x" * 100, location=None, honour_range=True):
    seen = []

    def handler(request: httpx.Request):
        seen.append(request)
        if location:
            return httpx.Response(status, headers={"location": location})
        if request.headers.get("range") and honour_range and status == 200:
            end = int(request.headers["range"].split("-")[1])
            return httpx.Response(206, content=body[:end + 1])
        return httpx.Response(status, content=body)
    return handler, seen


def fetch(url=SIGNED, *, status=200, body=b"x" * 100, **kw):
    h, seen = handler_for(status, body, kw.pop("location", None), kw.pop("honour_range", True))
    return assets.fetch(url, max_bytes=kw.pop("max_bytes", 1000), transport=httpx.MockTransport(h), **kw), seen


def test_fetch_success_and_range_request():
    data, seen = fetch()
    assert data == b"x" * 100 and "range" not in seen[0].headers
    data, seen = fetch(body=b"y" * 5000, range_bytes=64)
    assert data == b"y" * 64 and seen[0].headers["range"] == "bytes=0-63"


def test_fetch_truncates_when_the_server_ignores_range():
    data, _ = fetch(body=b"z" * 5000, range_bytes=64, honour_range=False)
    assert data == b"z" * 64


@pytest.mark.parametrize("status,code", [(403, "access_denied"), (401, "access_denied"), (404, "not_found"), (500, "http_error")])
def test_fetch_error_codes_never_contain_the_url(status, code):
    with pytest.raises(assets.AssetError) as e:
        fetch(status=status)
    assert e.value.code == code and "amazonaws" not in e.value.message and "abc123" not in e.value.message


def test_fetch_blocks_redirects_insecure_and_unlisted_hosts_and_large_files():
    with pytest.raises(assets.AssetError) as e:
        fetch(status=302, location="http://169.254.169.254/latest/meta-data")
    assert e.value.code == "redirect_blocked"
    for url, code in [("http://bkt.s3.amazonaws.com/a.pcd", "insecure_url"), ("https://evil.example.com/a.pcd", "host_not_allowed"),
                      ("https://amazonaws.com.evil.com/a.pcd", "host_not_allowed")]:
        with pytest.raises(assets.AssetError) as e:
            fetch(url)
        assert e.value.code == code
    with pytest.raises(assets.AssetError) as e:
        fetch(body=b"a" * 5000, max_bytes=1000)
    assert e.value.code == "too_large"


def test_fetch_network_errors_are_mapped():
    def boom(request):
        raise httpx.ConnectError("dns failure for bkt.s3-accelerate.amazonaws.com")
    with pytest.raises(assets.AssetError) as e:
        assets.fetch(SIGNED, max_bytes=10, transport=httpx.MockTransport(boom))
    assert e.value.code == "network" and "bkt" not in e.value.message
