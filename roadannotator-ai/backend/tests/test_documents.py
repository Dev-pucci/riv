import io
import os
import zipfile

import pytest

from .conftest import add_user, make_admin

TEXT = """# Lane lines
The lane_line class has a fill attribute: solid, dashed, double_solid.
Use botts_dots only for raised markers. A mystery_marker class is new here.

| class | geometry |
|---|---|
| curb | polyline |
| crosswalk | polygon |
"""


def upload(env, h, name, data, client=None):
    return (client or env.client).post("/api/spec/documents", files={"file": (name, data)}, headers=h)


def test_markdown_extraction_and_compare(env):
    h = make_admin(env)
    r = upload(env, h, "spec.md", TEXT.encode())
    assert r.status_code == 200, r.text
    x = r.json()["extraction"]
    assert x["format"] == "md" and x["tables_count"] == 1 and x["headings"] == [{"level": 1, "text": "Lane lines"}]
    c = env.client.get(f"/api/spec/documents/{r.json()['id']}/compare").json()
    assert {"lane_line", "curb", "crosswalk"} <= set(c["classes_found"]) and "stop_limit_line" in c["classes_missing_from_document"]
    assert "fill" in c["attributes_found"] and any(t["token"] == "mystery_marker" for t in c["unknown_identifiers"])


def test_docx_extraction(env):
    import docx
    h = make_admin(env)
    d = docx.Document()
    d.add_heading("Road edges", level=1)
    d.add_paragraph("A road_edge and a curb are polylines.")
    t = d.add_table(rows=1, cols=2)
    t.rows[0].cells[0].text, t.rows[0].cells[1].text = "barrier", "polyline"
    buf = io.BytesIO()
    d.save(buf)
    x = upload(env, h, "spec.docx", buf.getvalue()).json()["extraction"]
    assert x["headings"] == [{"level": 1, "text": "Road edges"}] and x["tables_count"] == 1 and x["images_count"] == 0


def test_pdf_extraction(env):
    from reportlab.pdfgen import canvas
    h = make_admin(env)
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.drawString(72, 750, "The lane_line class and the stop_limit_line class are polylines. " * 3)
    c.showPage()
    c.drawString(72, 750, "The crosswalk class is a polygon with a surface attribute.")
    c.save()
    r = upload(env, h, "spec.pdf", buf.getvalue())
    assert r.status_code == 200, r.text
    assert r.json()["extraction"]["pages"] == 2
    cmp = env.client.get(f"/api/spec/documents/{r.json()['id']}/compare").json()
    assert {"lane_line", "stop_limit_line", "crosswalk"} <= set(cmp["classes_found"])


@pytest.mark.parametrize("name,data,code", [
    ("spec.doc", b"\xd0\xcf\x11\xe0 legacy", 415),
    ("run.exe", b"MZ....", 415),
    ("spec.pdf", b"not really a pdf", 415),
    ("spec.docx", b"PK\x03\x04 broken", 415),
    ("spec.txt", b"", 422),
    ("spec.txt", b"\xff\xfe\x00bad bytes", 415),
    ("big.txt", b"a" * (1024 * 1024 + 10), 413),
])
def test_rejected_uploads(env, name, data, code):
    h = make_admin(env)
    assert upload(env, h, name, data).status_code == code


def test_docx_without_document_xml_rejected(env):
    h = make_admin(env)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("hello.txt", "hi")
    assert upload(env, h, "x.docx", buf.getvalue()).status_code == 415


def test_filename_is_not_used_as_a_path(env):
    h = make_admin(env)
    r = upload(env, h, "../../etc/evil.md", TEXT.encode())
    assert r.status_code == 200 and r.json()["original_name"] == "evil.md"
    stored = list((env.settings.data_dir / "documents").rglob("original.md"))
    assert len(stored) == 1


def test_viewer_cannot_upload_but_can_read(env):
    h = make_admin(env)
    doc = upload(env, h, "spec.md", TEXT.encode()).json()
    viewer, vh = add_user(env, h, "viewer1", "viewer")
    assert upload(env, vh, "s.md", TEXT.encode(), client=viewer).status_code == 403
    assert viewer.get(f"/api/spec/documents/{doc['id']}").status_code == 200


@pytest.mark.skipif(not os.environ.get("RA_TEST_MANUAL"), reason="set RA_TEST_MANUAL to a local copy of the annotation manual")
def test_real_manual_if_available(env):
    """Runs only on a machine that has the confidential manual. The manual is never stored in the repository.

    The file may be a real PDF or a text export of it; the extension is chosen from the file's own header.
    """
    h = make_admin(env)
    data = open(os.environ["RA_TEST_MANUAL"], "rb").read()
    env.app.state.settings.max_upload_mb = 50
    is_pdf = data.startswith(b"%PDF-")
    r = upload(env, h, "manual.pdf" if is_pdf else "manual.txt", data)
    assert r.status_code == 200, r.text
    x = r.json()["extraction"]
    assert x["text_chars"] > 50000
    if is_pdf:
        assert x["pages"] >= 50 and x["visual_review_required"] is True
    c = env.client.get(f"/api/spec/documents/{r.json()['id']}/compare").json()
    assert len(c["classes_found"]) >= 20
