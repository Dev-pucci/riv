"""Annotation-document ingestion: validation, text and structure extraction, and comparison with a spec.

This module extracts structure and checks coverage. It does NOT interpret rules: turning a document into a
specification is a reviewed human step (see FEATURE_CHECKLIST.md). Images inside documents are counted and flagged
for human review; they are not interpreted.
"""
import io
import re
import zipfile
from collections import Counter

from fastapi import HTTPException

ALLOWED = {".pdf", ".docx", ".txt", ".md", ".markdown"}
MAX_PDF_PAGES = 1000
MAX_ZIP_ENTRIES = 5000
MAX_ZIP_UNCOMPRESSED = 200 * 1024 * 1024
SNAKE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b(?![-\w])")


def validate_upload(filename: str, data: bytes, max_bytes: int) -> str:
    name = (filename or "").replace("\\", "/").split("/")[-1]
    ext = ("." + name.rsplit(".", 1)[-1].lower()) if "." in name else ""
    if ext == ".doc":
        raise HTTPException(415, "Legacy .doc files are not supported. Save the document as .docx or PDF and upload that.")
    if ext not in ALLOWED:
        raise HTTPException(415, f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED))}.")
    if not data:
        raise HTTPException(422, "The file is empty.")
    if len(data) > max_bytes:
        raise HTTPException(413, f"The file is larger than the {max_bytes // (1024 * 1024)} MB limit.")
    if ext == ".pdf" and not data.startswith(b"%PDF-"):
        raise HTTPException(415, "The file is not a valid PDF.")
    if ext == ".docx":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                infos = z.infolist()
                if len(infos) > MAX_ZIP_ENTRIES or sum(i.file_size for i in infos) > MAX_ZIP_UNCOMPRESSED:
                    raise HTTPException(422, "The .docx archive is too large or has too many parts.")
                if "word/document.xml" not in z.namelist():
                    raise HTTPException(415, "The file is not a valid .docx document.")
        except zipfile.BadZipFile:
            raise HTTPException(415, "The file is not a valid .docx document.") from None
    if ext in (".txt", ".md", ".markdown"):
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            raise HTTPException(415, "Text files must be UTF-8.") from None
    return ext


def _flatten_outline(items, level=1, out=None):
    out = [] if out is None else out
    for it in items:
        if isinstance(it, list):
            _flatten_outline(it, level + 1, out)
        else:
            title = getattr(it, "title", None)
            if title:
                out.append({"level": level, "text": str(title)[:200]})
    return out


def _extract_pdf(data: bytes) -> tuple[str, dict]:
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        raise HTTPException(422, "Password-protected PDFs are not supported.")
    if len(reader.pages) > MAX_PDF_PAGES:
        raise HTTPException(422, f"PDFs over {MAX_PDF_PAGES} pages are not supported.")
    texts, with_images, images = [], [], 0
    for i, page in enumerate(reader.pages, start=1):
        texts.append(page.extract_text() or "")
        try:
            n = len(page.images)
        except Exception:
            n = 0
        if n:
            images += n
            with_images.append(i)
    try:
        headings = _flatten_outline(reader.outline)
    except Exception:
        headings = []
    return "\n\n".join(texts), {"pages": len(reader.pages), "headings": headings, "tables_count": None,
                                "images_count": images, "pages_with_images": with_images}


def _extract_docx(data: bytes) -> tuple[str, dict]:
    import docx
    d = docx.Document(io.BytesIO(data))
    parts, headings = [], []
    for p in d.paragraphs:
        parts.append(p.text)
        style = (p.style.name if p.style is not None else "") or ""
        m = re.match(r"Heading (\d)", style)
        if m and p.text.strip():
            headings.append({"level": int(m.group(1)), "text": p.text.strip()[:200]})
    for t in d.tables:
        for row in t.rows:
            parts.append(" | ".join(c.text.strip() for c in row.cells))
    return "\n".join(parts), {"pages": None, "headings": headings, "tables_count": len(d.tables),
                              "images_count": len(d.inline_shapes), "pages_with_images": []}


def _extract_text(data: bytes) -> tuple[str, dict]:
    text = data.decode("utf-8")
    headings, tables, in_table = [], 0, False
    for line in text.splitlines():
        m = re.match(r"(#{1,6})\s+(.+)", line)
        if m:
            headings.append({"level": len(m.group(1)), "text": m.group(2).strip()[:200]})
        is_row = line.lstrip().startswith("|")
        if is_row and not in_table:
            tables += 1
        in_table = is_row
    return text, {"pages": None, "headings": headings, "tables_count": tables, "images_count": 0, "pages_with_images": []}


def extract(ext: str, data: bytes) -> tuple[str, dict]:
    """Returns (full text, summary). The summary is safe to store and show; the text is kept on disk."""
    try:
        text, info = {".pdf": _extract_pdf, ".docx": _extract_docx}.get(ext, _extract_text)(data)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(422, f"The document could not be read ({type(exc).__name__}).") from None
    warnings = []
    pages = info.get("pages") or 1
    if len(text.strip()) < 50 * pages:
        warnings.append("Very little text was extracted. The document may be scanned images; OCR is not available.")
    if info["images_count"]:
        warnings.append(f"{info['images_count']} embedded image(s) found. Images are not interpreted automatically; "
                        "a person must review them for rules that exist only visually.")
    info.update({
        "format": ext.lstrip("."), "text_chars": len(text), "warnings": warnings,
        "visual_review_required": bool(info["images_count"]),
        "headings": info["headings"][:300],
    })
    return text, info


def _present(text_lower: str, name: str) -> bool:
    return re.search(r"(?<![a-z0-9_])" + re.escape(name.lower()) + r"(?![a-z0-9_])", text_lower) is not None


def compare_with_spec(text: str, spec: dict) -> dict:
    """Which specification names appear in the document, and which identifiers appear that the spec lacks."""
    low = text.lower()
    class_ids, attr_names, values = [], set(), set()
    for c in spec.get("classes", []):
        class_ids.append(c["id"])
        if c.get("parent_class"):
            class_ids.append(c["parent_class"])
        for a in c.get("attributes", []):
            attr_names.add(a["name"])
            values.update(v for v in a.get("values", []) if isinstance(v, str) and re.fullmatch(r"[\w\-]+", v))
    class_ids = sorted(set(class_ids))
    for l in spec.get("link_types", []):
        for a in l.get("attributes", []):
            if isinstance(a, dict) and a.get("name"):
                attr_names.add(a["name"])
    known = {n.lower() for n in [*class_ids, *attr_names, *values]}
    found_classes = [c for c in class_ids if _present(low, c)]
    found_attrs = sorted(a for a in attr_names if _present(low, a))
    counts = Counter(t for t in SNAKE.findall(low) if t not in known)
    return {
        "spec_version": spec.get("spec_version"),
        "classes_found": found_classes,
        "classes_missing_from_document": [c for c in class_ids if c not in found_classes],
        "attributes_found": found_attrs,
        "attributes_missing_from_document": sorted(attr_names - set(found_attrs)),
        "unknown_identifiers": [{"token": t, "count": n} for t, n in counts.most_common(40)],
        "note": ("Coverage is a text match, not an interpretation. 'Missing' can mean different wording; "
                 "'unknown' tokens can be new classes, attributes or ordinary prose."),
    }
