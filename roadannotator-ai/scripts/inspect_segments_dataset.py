#!/usr/bin/env python3
"""RoadAnnotator AI - Phase 0 Segments.ai inspector.

READ-ONLY. Calls only get_* methods of the official `segments-ai` Python SDK.
It never calls add_*, update_*, delete_* or clone_*.

The API key is read from the SEGMENTS_API_KEY environment variable and is never printed
or written. Sample contents are reduced to a structural skeleton (key names and types,
URLs and values removed) so the output is safe to paste into a chat.

Setup:   pip install segments-ai
Usage:   python inspect_segments_dataset.py                      # list your datasets
         python inspect_segments_dataset.py --dataset owner/name  # inspect one dataset
Output:  prints a summary and writes segments_inspection.json
"""
import argparse
import json
import os
import sys
from collections import Counter

try:
    from segments import SegmentsClient
except ImportError:
    sys.exit("The 'segments' package is not installed. Run: pip install segments-ai")


def to_plain(obj):
    """Convert SDK models to plain Python data without assuming a pydantic version."""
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
    return str(obj)


def skeleton(value, depth=0, max_depth=4):
    """Key names and types only. No values, no URLs."""
    if depth >= max_depth:
        return "..."
    if isinstance(value, dict):
        return {k: skeleton(v, depth + 1, max_depth) for k, v in value.items()}
    if isinstance(value, list):
        if not value:
            return "list(0)"
        return [f"list({len(value)})", skeleton(value[0], depth + 1, max_depth)]
    return type(value).__name__


def list_datasets(client):
    rows = []
    for ds in client.get_datasets():
        rows.append({
            "full_name": getattr(ds, "full_name", None),
            "task_type": str(getattr(ds, "task_type", None)),
            "samples_count": getattr(ds, "samples_count", None),
        })
    return rows


def inspect_dataset(client, identifier, labelset, max_samples, max_pages):
    ds = client.get_dataset(identifier)
    task_attrs = to_plain(getattr(ds, "task_attributes", None)) or {}
    categories = [
        {
            "id": c.get("id"),
            "name": c.get("name"),
            "has_object_attributes": bool(c.get("has_attributes") or c.get("attributes")),
        }
        for c in task_attrs.get("categories", []) if isinstance(c, dict)
    ]
    labelsets = [
        {"name": getattr(l, "name", None), "is_groundtruth": getattr(l, "is_groundtruth", None)}
        for l in client.get_labelsets(identifier)
    ]
    report = {
        "dataset": identifier,
        "task_type": str(getattr(ds, "task_type", None)),
        "samples_count": getattr(ds, "samples_count", None),
        "enable_object_linking": getattr(ds, "enable_object_linking", None),
        "enable_interpolation": getattr(ds, "enable_interpolation", None),
        "enable_label_status_verified": getattr(ds, "enable_label_status_verified", None),
        "enable_3d_cuboid_rotation": getattr(ds, "enable_3d_cuboid_rotation", None),
        "task_attributes_keys": sorted(task_attrs.keys()),
        "categories": categories,
        "object_attribute_definitions_skeleton": skeleton(
            {k: v for k, v in task_attrs.items() if k != "categories"}),
        "labelsets": labelsets,
    }

    # Label status distribution (pages are capped so this never hammers the API).
    status_counts, seen, pages_read, samples = Counter(), 0, 0, []
    for page in range(1, max_pages + 1):
        batch = client.get_samples(identifier, labelset=labelset, per_page=200, page=page)
        pages_read += 1
        if not batch:
            break
        for s in batch:
            seen += 1
            label = getattr(s, "label", None)
            status_counts[str(getattr(label, "label_status", "NO_LABEL")) if label else "NO_LABEL"] += 1
            if len(samples) < max_samples:
                samples.append({
                    "name_pattern": "".join("#" if ch.isdigit() else ch for ch in (s.name or ""))[:60],
                    "metadata_keys": sorted((to_plain(getattr(s, "metadata", None)) or {}).keys()),
                    "attributes_skeleton": skeleton(to_plain(getattr(s, "attributes", None))),
                })
        if len(batch) < 200:
            break
    report["labelset_inspected"] = labelset
    report["samples_scanned"] = seen
    report["scan_truncated"] = pages_read >= max_pages and seen >= max_pages * 200
    report["label_status_counts"] = dict(status_counts)
    report["sample_structure_examples"] = samples
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", help="dataset identifier, e.g. owner/name")
    parser.add_argument("--labelset", default="ground-truth")
    parser.add_argument("--max-samples", type=int, default=3, help="sample structures to show")
    parser.add_argument("--max-pages", type=int, default=3, help="pages of 200 samples to scan for statuses")
    args = parser.parse_args()

    api_key = os.environ.get("SEGMENTS_API_KEY")
    if not api_key:
        sys.exit("Set the SEGMENTS_API_KEY environment variable first (it is never printed or saved).")

    client = SegmentsClient(api_key)
    user = client.get_user()
    report = {"authenticated_as": getattr(user, "username", None)}
    if args.dataset:
        report["inspection"] = inspect_dataset(client, args.dataset, args.labelset,
                                               args.max_samples, args.max_pages)
    else:
        report["datasets"] = list_datasets(client)

    text = json.dumps(report, indent=2, default=str)
    print(text)
    with open("segments_inspection.json", "w", encoding="utf-8") as f:
        f.write(text)
    print("\nWrote segments_inspection.json", file=sys.stderr)


if __name__ == "__main__":
    main()
