"""Compatibility of the annotation specification with a Segments.ai dataset.

Capabilities come from the official label-format documentation read in Phase 0
(docs/phase0/SEGMENTS_INTEGRATION_REPORT.md). Anything not documented is reported as unknown, not guessed.
"""
import re

D3, IMG = "3d", "image"

TASK_CAPABILITIES: dict[str, dict[str, str]] = {
    "pointcloud-vector": {"polygon": D3, "polyline": D3, "point": D3},
    "pointcloud-vector-sequence": {"polygon": D3, "polyline": D3, "point": D3},
    "pointcloud-cuboid": {"cuboid": D3},
    "pointcloud-cuboid-sequence": {"cuboid": D3},
    "vector": {"polygon": IMG, "polyline": IMG, "point": IMG, "bbox": IMG},
    "image-vector-sequence": {"polygon": IMG, "polyline": IMG, "point": IMG, "bbox": IMG},
    "bboxes": {"bbox": IMG},
    "keypoints": {"point": IMG},
    # Documented sensor task types for multi-sensor labels: pointcloud-cuboid-sequence, image-vector-sequence.
    "multisensor-sequence": {"cuboid": D3, "polygon": IMG, "polyline": IMG, "point": IMG, "bbox": IMG},
    "segmentation-bitmap": {}, "segmentation-bitmap-highres": {}, "image-segmentation-sequence": {},
    "pointcloud-segmentation": {}, "pointcloud-segmentation-sequence": {},
}


def norm(name: str | None) -> str:
    return re.sub(r"[\s\-]+", "_", (name or "").strip().lower())


def build_compat_report(spec: dict, dataset: dict, spec_approved: bool,
                        confirmed_mappings: dict[str, dict] | None = None) -> dict:
    confirmed_mappings = confirmed_mappings or {}
    task = dataset.get("task_type")
    caps = TASK_CAPABILITIES.get(task) if task else None
    wanted_space = spec.get("global", {}).get("geometry_space", D3)
    by_name = {norm(c["name"]): c for c in dataset.get("categories", []) if c.get("name")}
    warnings: list[str] = []
    classes = []
    matched = set()

    for cls in spec.get("classes", []):
        geom = cls.get("geometry")
        entry = {"id": cls["id"], "geometry": geom, "support": "unknown", "reason": "", "suggested_category": None,
                 "confirmed_category": confirmed_mappings.get(cls["id"])}
        if geom == "unspecified":
            entry["reason"] = "Geometry for this class is not specified in the annotation document (A-15)."
        elif caps is None:
            entry["reason"] = f"Task type '{task}' is not in the documented capability list."
        elif geom in caps:
            if caps[geom] == wanted_space:
                entry["support"] = "supported"
            else:
                entry["support"] = "image_space_only"
                entry["reason"] = (f"'{task}' stores {geom} labels in image space; the specification is {wanted_space}. "
                                   "Not equivalent.")
        else:
            entry["support"] = "unsupported"
            entry["reason"] = f"'{task}' labels cannot carry a {geom}."
        cat = by_name.get(norm(cls["id"]))
        if cat:
            entry["suggested_category"] = cat
            matched.add(norm(cat["name"]))
        classes.append(entry)

    unmapped = [c for n, c in by_name.items() if n not in matched]
    counts = {k: sum(1 for c in classes if c["support"] == k) for k in ("supported", "image_space_only", "unsupported", "unknown")}

    if not dataset.get("categories"):
        warnings.append("The dataset defines no categories, so no class can be mapped.")
    if caps is None and task:
        warnings.append(f"Task type '{task}' is not documented in the capability table; nothing is assumed.")
    if caps == {}:
        warnings.append("Segmentation task types cannot receive polyline, polygon or cuboid pre-labels.")
    if spec.get("link_types") and dataset.get("enable_object_linking") is not True:
        warnings.append("The specification needs links, but object linking is not enabled on this dataset (or unknown).")
    if not dataset.get("attribute_names"):
        warnings.append("The dataset's object-attribute schema could not be interpreted (V-9). "
                        "Attribute names and values must be checked manually before any upload.")
    if task == "multisensor-sequence":
        warnings.append("Multi-sensor labels carry 3D cuboids and image-space vectors only; 3D polylines and polygons "
                        "need a separate point cloud vector task (V-1).")

    blockers = []
    if not spec_approved:
        blockers.append("The annotation specification is not approved.")
    usable = [c for c in classes if c["support"] == "supported"]
    if not usable:
        blockers.append("No specification class is supported by this dataset's task type.")
    unconfirmed = [c["id"] for c in usable if not c["confirmed_category"]]
    if usable and unconfirmed:
        blockers.append(f"{len(unconfirmed)} supported class(es) have no confirmed category mapping.")

    return {
        "task_type": task,
        "spec_version": spec.get("spec_version"),
        "spec_approved": spec_approved,
        "geometry_space_required": wanted_space,
        "classes": classes,
        "counts": counts,
        "unmapped_categories": unmapped,
        "warnings": warnings,
        "blockers": blockers,
        "upload_ready": not blockers,
    }
