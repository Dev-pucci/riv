#!/usr/bin/env python3
"""End-to-end browser smoke test for the whole website (desktop and mobile viewports).

Starts the real backend with the built frontend and a FAKE Segments.ai SDK (no network, no credentials),
then drives the UI with Playwright. This verifies the website; it does NOT verify the live Segments.ai integration.

Setup:  pip install -r backend/requirements-dev.txt playwright && playwright install chromium
        (cd frontend && npm install && npm run build)
Run:    python scripts/e2e_smoke.py            # screenshots go to ./e2e-screenshots
"""
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import uvicorn  # noqa: E402
from playwright.sync_api import expect, sync_playwright  # noqa: E402

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from tests.conftest import GOOD_KEY, FakeSegments  # noqa: E402
from tests.sensor_fixtures import make_manifest  # noqa: E402
from tests.test_sensor_ingest import fresh_attributes, mock_assets  # noqa: E402

PORT = 8765
BASE = f"http://127.0.0.1:{PORT}"
SHOTS = ROOT / "e2e-screenshots"
PASSWORD = "correct-horse-battery"


def start_server(tmp: Path):
    settings = Settings(data_dir=tmp / "data", frontend_dist=ROOT / "frontend" / "dist", secret_key="e2e-passphrase")
    app = create_app(settings)
    fake = FakeSegments()
    fake.sample_attributes = fresh_attributes()          # what get_sample(include_signed_url=True) would return
    app.state.segments_client_factory = fake.factory
    app.state.asset_transport, _ = mock_assets()          # synthetic PCD / JPEG / PNG bytes, no network
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            return server
        time.sleep(0.1)
    raise RuntimeError("server did not start")


def drive_desktop(page, problems, tmp):
    page.goto(BASE)
    expect(page.get_by_text("First run: create the administrator account.")).to_be_visible()
    page.get_by_label("Username").fill("admin")
    page.get_by_label("Password").fill(PASSWORD)
    page.get_by_role("button", name="Create administrator").click()
    expect(page.get_by_role("heading", name="Dashboard")).to_be_visible()
    page.screenshot(path=str(SHOTS / "desktop-dashboard.png"), full_page=True)

    # every page reachable from the navigation
    for label, heading in [("Segments.ai", "Segments.ai"), ("Annotation Spec", "Annotation Specification"), ("Sensor Data", "Sensor Data"), ("AI Models", "AI Models"),
                           ("Training Centre", "Training Centre"), ("Processing", "Annotation Processing"),
                           ("Sync History", "Synchronisation History"), ("Jobs & Logs", "Jobs & Logs"), ("Settings", "Settings")]:
        page.get_by_role("navigation", name="Main").get_by_role("link", name=label, exact=True).click()
        expect(page.get_by_role("heading", name=heading, exact=True)).to_be_visible()

    # Segments: key, test, datasets, inspect, map, scan
    page.get_by_role("navigation", name="Main").get_by_role("link", name="Segments.ai").click()
    page.get_by_label("Segments.ai API key").fill(GOOD_KEY)
    page.get_by_role("button", name="Save key").click()
    expect(page.get_by_text("stored encrypted on the server")).to_be_visible()
    assert GOOD_KEY not in page.content(), "API key must never appear in the page"
    page.get_by_role("button", name="Test connection").click()
    expect(page.get_by_text("Connected to Segments.ai as")).to_be_visible()
    page.get_by_role("button", name="Load datasets").click()
    expect(page.get_by_text("acme/tiles")).to_be_visible()
    page.get_by_role("row", name="acme/tiles").get_by_role("button", name="Inspect").click()
    expect(page.get_by_text("Compatibility with specification 0.1.0-draft")).to_be_visible()
    expect(page.get_by_text("The annotation specification is not approved.")).to_be_visible()
    page.get_by_role("button", name="Use “lane_line”").click()
    expect(page.get_by_label("Category for lane_line")).to_have_value("1")
    page.get_by_role("button", name="Scan label statuses").click()
    expect(page.get_by_text("Scanned 5 samples")).to_be_visible(timeout=10000)
    page.screenshot(path=str(SHOTS / "desktop-segments.png"), full_page=True)

    # Sensor data: upload a synthetic manifest, read the findings, inspect assets through the mocked SDK and network
    manifest = tmp / "manifest.json"
    manifest.write_text(__import__("json").dumps(make_manifest()))
    page.get_by_role("navigation", name="Main").get_by_role("link", name="Sensor Data").click()
    expect(page.get_by_role("heading", name="Sensor Data")).to_be_visible()
    page.locator("input[type=file]").set_input_files(str(manifest))
    expect(page.get_by_text("Manifest ingested")).to_be_visible()
    expect(page.get_by_text("Temporary access links were found and removed")).to_be_visible()
    expect(page.get_by_role("cell", name="cam_front_narrow", exact=True)).to_be_visible()
    expect(page.get_by_text("Frame spacing is not uniform")).to_be_visible()
    expect(page.get_by_text("Frames (25 of 42 shown)")).to_be_visible()
    page.get_by_role("button", name="Show more").click()
    expect(page.get_by_text("Frames (42 of 42 shown)")).to_be_visible()
    page.get_by_role("button", name="Inspect assets").click()
    expect(page.get_by_text("Point cloud: 2,000 points")).to_be_visible(timeout=15000)
    expect(page.get_by_text("differs from the size inferred from calibration").first).to_be_visible()
    for leak in ("amazonaws", "fake-bucket", "X-Amz", "deadbeef"):
        assert leak not in page.content(), f"{leak} must never reach the browser"
    page.screenshot(path=str(SHOTS / "desktop-sensors.png"), full_page=True)

    # Spec: classes, approval gate, approval
    page.get_by_role("navigation", name="Main").get_by_role("link", name="Annotation Spec").click()
    expect(page.get_by_text("26 classes")).to_be_visible()
    page.get_by_role("tab", name="Classes").click()
    page.get_by_role("cell", name="lane_line", exact=True).click()
    expect(page.get_by_text("label only visible lines; never infer")).to_be_visible()
    page.get_by_role("tab", name="Open questions").click()
    approve = page.get_by_role("button", name="Approve this specification")
    expect(approve).to_be_disabled()
    for radio in page.get_by_label("Accept as open").all():
        radio.check()
    expect(approve).to_be_enabled()
    page.screenshot(path=str(SHOTS / "desktop-spec-questions.png"), full_page=True)
    approve.click()
    expect(page.get_by_text("Specification 0.1.0-draft approved.")).to_be_visible()

    # Documents tab
    page.get_by_role("tab", name="Documents").click()
    doc = tmp / "rules.md"
    doc.write_text("# Lane lines\nThe lane_line class has a fill attribute. A mystery_marker class is new.\n")
    page.locator("input[type=file]").set_input_files(str(doc))
    expect(page.get_by_text("Extraction: rules.md")).to_be_visible()
    expect(page.get_by_text("mystery_marker ×1")).to_be_visible()
    page.screenshot(path=str(SHOTS / "desktop-documents.png"), full_page=True)

    # Jobs
    page.get_by_role("navigation", name="Main").get_by_role("link", name="Jobs & Logs").click()
    page.get_by_role("button", name="Run diagnostic job").click()
    expect(page.get_by_text("succeeded").first).to_be_visible(timeout=15000)
    page.get_by_role("tab", name="Audit log").click()
    expect(page.get_by_text("spec.approve")).to_be_visible()

    # Settings
    page.get_by_role("navigation", name="Main").get_by_role("link", name="Settings").click()
    page.get_by_placeholder("not set").nth(1).fill("5")
    page.get_by_role("button", name="Save").click()
    expect(page.get_by_role("status").filter(has_text="Saved.")).to_be_visible()

    # Sign out and back in
    page.get_by_role("button", name="Sign out").click()
    expect(page.get_by_text("Sign in to the control centre.")).to_be_visible()


def drive_mobile(page):
    page.goto(BASE)
    page.get_by_label("Username").fill("admin")
    page.get_by_label("Password").fill(PASSWORD)
    page.get_by_role("button", name="Sign in").click()
    expect(page.get_by_role("heading", name="Dashboard")).to_be_visible()
    for path in ["/", "/segments", "/spec", "/sensors", "/models", "/training", "/processing", "/sync", "/activity", "/settings"]:
        page.goto(BASE + path)
        page.wait_for_load_state("networkidle")
        overflow = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
        assert overflow <= 1, f"horizontal page overflow of {overflow}px on {path} at mobile width"
    page.goto(BASE + "/")
    page.get_by_role("button", name="Toggle menu").click()
    page.get_by_role("navigation", name="Main").get_by_role("link", name="Models" if False else "AI Models").click()
    expect(page.get_by_role("heading", name="AI Models")).to_be_visible()
    page.screenshot(path=str(SHOTS / "mobile-models.png"), full_page=True)
    page.goto(BASE + "/spec")
    expect(page.get_by_text("26 classes")).to_be_visible()
    page.get_by_role("tab", name="Classes").click()
    expect(page.get_by_role("cell", name="lane_line", exact=True)).to_be_visible()
    overflow = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    assert overflow <= 1, f"horizontal page overflow of {overflow}px on the class table at mobile width"
    page.screenshot(path=str(SHOTS / "mobile-spec.png"), full_page=False)


def main():
    SHOTS.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        server = start_server(tmp)
        problems = []
        with sync_playwright() as p:
            browser = p.chromium.launch()
            for name, ctx_args, drive in [
                ("desktop", {"viewport": {"width": 1280, "height": 800}}, lambda pg: drive_desktop(pg, problems, tmp)),
                ("mobile", {"viewport": {"width": 390, "height": 844}, "is_mobile": True, "has_touch": True}, drive_mobile),
            ]:
                ctx = browser.new_context(**ctx_args)
                page = ctx.new_page()
                page.on("pageerror", lambda e, n=name: problems.append(f"[{n}] page error: {e}"))
                page.on("console", lambda m, n=name: m.type in ("error", "warning") and problems.append(f"[{n}] console {m.type}: {m.text}"))
                page.on("response", lambda r, n=name: r.status >= 400 and problems.append(f"[{n}] HTTP {r.status} {r.url}"))
                drive(page)
                print(f"{name}: all steps passed")
                ctx.close()
            browser.close()
        server.should_exit = True
    if problems:
        print("\nBrowser problems:")
        print("\n".join(problems))
        sys.exit(1)
    print("No console errors, page errors or failed requests.")


if __name__ == "__main__":
    main()
