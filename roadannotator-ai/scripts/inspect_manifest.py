#!/usr/bin/env python3
"""Offline inspection of a Segments.ai 3D point cloud sample manifest (no network, no credentials used).

Signed URLs in the file are removed before analysis; nothing containing a URL is printed or written.

Usage:  python scripts/inspect_manifest.py path/to/manifest.json [--json report.json]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.sensors.adapters.segments_pointcloud import ManifestError  # noqa: E402
from app.sensors.service import ingest  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest")
    ap.add_argument("--json", help="write the full report as JSON")
    args = ap.parse_args()
    try:
        result = ingest(Path(args.manifest).read_bytes())
    except ManifestError as exc:
        print("Cannot ingest this manifest:")
        for p in exc.problems[:20]:
            print(" -", p)
        sys.exit(1)
    r = result.report
    print(f"Format: {r['format']}   frames: {r['counts']['frames']}   cameras: {r['counts']['cameras']}   ortho images: {r['counts']['ortho_images']}")
    t = r["timing"]
    print(f"Timestamps: unit {t['unit']['unit']} ({t['unit']['confidence']}), span {t.get('span_s')} s, median {t.get('median_fps')} fps")
    for f in r["findings"]:
        print(f"[{f['severity'].upper():9s}] {f['title']}\n            {f['detail']}")
    if args.json:
        Path(args.json).write_text(json.dumps(r, indent=2, default=str), encoding="utf-8")
        print("\nFull report written to", args.json)


if __name__ == "__main__":
    main()
