#!/usr/bin/env python3
"""Top-down colour picture of the road, made from the wide front camera photos and the LiDAR road height.

Each spot of road (s metres along the car's path, l metres to its left) takes its colour from the photo that saw it best
(closest, 6-28 m ahead). Vehicles are not removed: they appear as smears. Runs on this computer only.

Output: data/qa/<uuid>/photo_map.npz (rgb, dist, s0, lmax, ds, dl). Usage: python scripts/photo_map.py [uuid ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_road_maps import DATA, pose  # noqa: E402
from camera_colour import camera, project  # noqa: E402
from fit_lane_lines import Path2D  # noqa: E402
from qa_checks import Evidence  # noqa: E402

DS, DL, LMAX = 0.10, 0.04, 16.0


def build(uuid):
    frames = json.loads((DATA / "training_labels" / uuid / "sample.json").read_text(encoding="utf-8"))["attributes"]["frames"]
    ego = np.array([pose(f)[0] for f in frames])
    path, ev = Path2D(ego), Evidence(uuid)
    S, Lat = np.arange(0, path.s[-1], DS), np.arange(LMAX, -LMAX, -DL)
    # road height on a coarser grid, holes filled from the nearest seen spot along the path
    cs, cl = np.arange(0, path.s[-1], 0.5), np.arange(LMAX, -LMAX - 0.5, -0.5)
    gs, gl = np.meshgrid(cs, cl)
    xy = path.to_xy(gs.ravel(), gl.ravel())
    z = ev.lookup(np.c_[xy, np.zeros(len(xy))])[1].reshape(gs.shape)
    from scipy import ndimage
    idx = ndimage.distance_transform_edt(~np.isfinite(z), return_distances=False, return_indices=True)
    z = ndimage.median_filter(z[tuple(idx)], 5)
    rgb, best = np.zeros((len(Lat), len(S), 3), np.uint8), np.full((len(Lat), len(S)), 99, np.float32)
    for f in sorted((DATA / "training_images" / uuid).glob("*.jpg")):
        fr = frames[int(f.stem)]
        s_car = path.to_sl(ego[int(f.stem)][None])[0][0]
        j = np.flatnonzero((S > s_car + 3) & (S < s_car + 32))
        if not len(j):
            continue
        a, b = np.meshgrid(S[j], Lat)
        zz = ndimage.map_coordinates(z, [(LMAX - b.ravel()) / 0.5, a.ravel() / 0.5], order=1, mode="nearest")
        uv, d = project(fr, camera(fr), np.c_[path.to_xy(a.ravel(), b.ravel()), zz])
        im = np.asarray(Image.open(f).convert("RGB"))
        ok = np.isfinite(uv).all(1) & (d > 6) & (d < 28) & (uv[:, 0] > 5) & (uv[:, 0] < im.shape[1] - 6) & (uv[:, 1] > 5) & (uv[:, 1] < im.shape[0] - 6)
        px = np.zeros((len(uv), 3), np.uint8)
        q = uv[ok].round().astype(int)
        px[ok] = im[q[:, 1], q[:, 0]]
        ok &= px.sum(1) > 110                                       # the dark edge of the car's own housing
        d, ok, px = d.reshape(a.shape), ok.reshape(a.shape), px.reshape(*a.shape, 3)
        take = ok & (d < best[:, j])
        rows, cols = np.nonzero(take)
        best[rows, j[cols]] = d[take]
        rgb[rows, j[cols]] = px[take]
    np.savez_compressed(DATA / "qa" / uuid / "photo_map.npz", rgb=rgb, dist=best, lmax=LMAX, ds=DS, dl=DL)
    print(f"{uuid[:8]}: {path.s[-1]:.0f} m, {np.mean(best < 99):.0%} of the strip seen", flush=True)


if __name__ == "__main__":
    for u in sys.argv[1:] or sorted(p.name for p in (DATA / "training_images").iterdir()):
        build(u)
