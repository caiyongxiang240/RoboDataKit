"""Offline reviewer smoke test. Run python -m tests.browser_annotation [chromium executable]."""

import json
from pathlib import Path
import sys
import tempfile

from playwright.sync_api import sync_playwright


def verify(browser, folder, page, draft):
    errors = []
    p = browser.new_page(viewport={"width": 1360, "height": 900}, offline=True)
    p.set_default_timeout(4500)
    p.on("pageerror", lambda error: errors.append(str(error)))
    p.goto(page.resolve().as_uri())
    assert p.is_disabled("#export") and p.inner_text("#status") == "Pending"
    assert p.locator("#cameras img").count() == 2 and p.locator("#thumbs button").count() == 8
    p.click("#thumbs [data-frame='29']")
    assert p.inner_text("#frame") == "F29 / 39"
    assert all("6.900 s" in text for text in p.locator("figcaption").all_inner_texts())
    p.locator("svg.box rect").wait_for()
    assert "500 / 1000" in p.inner_text("#rise") and "388" in p.inner_text("#rise")
    p.uncheck("#boxes")
    assert not p.is_visible("svg.box rect")
    p.check("#boxes")
    p.keyboard.press("ArrowRight")
    assert p.inner_text("#frame") == "F30 / 39"
    assert not p.is_visible("svg.box rect") and "No model box" in p.inner_text("#cueTitle")
    p.click("#play")
    p.locator("#frame").filter(has_text="F39 / 39").wait_for()

    def export(decision):
        p.click(f"#choice [data-value='{decision}']")
        with p.expect_download() as download:
            p.click("#export")
        path = folder / f"{decision}.json"
        download.value.save_as(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["decision"] == decision and data["draft_id"] == draft["id"]
        assert "images" not in data and "observations" not in data
        return data

    p.fill("#reviewer", "A")
    assert export("accepted")["labels"] == draft["labels"]
    p.click("#choice [data-value='rejected']")
    assert p.is_disabled("#export")
    p.fill("#note", "Occlusion")
    assert export("rejected")["labels"] == draft["labels"]

    # Rebuild the intervals while retaining the original model observations.
    p.click("#editPhase")
    while p.locator(".phase").count() > 1:
        p.locator(".phase .danger").last.click()
    for frame, phase in [(10, "close"), (16, "lift"), (26, "hold")]:
        p.locator("#seek").press("Home")
        for _ in range(frame):
            p.locator("#seek").press("ArrowRight")
        p.select_option("#newPhase", phase)
        p.click("#split")
    start = p.get_by_label("Phase 2 start frame")
    start.fill("0")
    start.press("Enter")
    assert start.input_value() == "10"
    start.fill("11")
    start.press("Enter")
    assert start.input_value() == "11"
    p.locator(".phase .start").nth(1).click()
    assert p.inner_text("#frame") == "F11 / 39"

    p.click("[data-tab=events]")
    while p.locator(".anomaly").count():
        p.locator(".anomaly .danger").last.click()
    p.click("#thumbs [data-frame='29']")
    p.click("#addEvent")
    p.select_option(".anomaly select", "slip")
    p.get_by_label("Anomaly 1 End", exact=True).fill("34")
    p.fill(".anomaly textarea", "The block leaves the gripper and lands on the table.")
    p.click("#prev")
    p.click("#alerts button")
    assert p.inner_text("#frame") == "F29 / 39"

    p.click("[data-tab=task]")
    p.click("#next")
    p.click("#addEvidence")
    p.fill("#reason", "The block slipped after the lift.")
    text = "Pick up the block </textarea><img src=x>"
    p.fill("#description", text)
    p.click("#outcome [data-value=failure]")
    p.fill("#note", "Adjusted the boundary using the side view.")
    assert p.is_disabled("#choice [data-value=accepted]")
    result = export("edited")
    labels = result["labels"]
    assert labels["task"] == text and labels["outcome"] == "failure" and 30 in labels["evidence"]
    assert labels["anomalies"][0]["end"] == 34
    assert [x["start"] for x in labels["phases"]] == [0, 11, 16, 26]

    p.reload()
    p.set_input_files("#infile", folder / "edited.json")
    p.locator("#message").filter(has_text="Imported").wait_for()
    assert p.input_value("#description") == text and p.locator("aside img").count() == 0
    for key, value in [
        ("draft_id", "wrong"),
        ("decision", "accepted"),
        ("decision", "pending"),
        ("note", ""),
        ("labels", draft["labels"]),
        ("labels", dict(labels, phases=[{"start": 0, "phase": "__proto__"}])),
        ("labels", dict(labels, evidence=[0])),
    ]:
        invalid = folder / "invalid.json"
        invalid.write_text(json.dumps({**result, key: value}), encoding="utf-8")
        p.set_input_files("#infile", invalid)
        p.locator("#message").filter(has_text="Import failed").wait_for()
        assert p.input_value("#description") == text and p.inner_text("#phaseCount") == "4"
        p.set_input_files("#infile", folder / "edited.json")
        p.locator("#message").filter(has_text="Imported").wait_for()
    for width in (1090, 390):
        p.set_viewport_size({"width": width, "height": 800})
        assert p.evaluate("document.documentElement.scrollWidth") == width
    p.close()
    assert not errors, errors


def run(browser, folder):
    from examples.make_annotation_demo import make_annotation_demo
    from robodatakit.annotation import annotate, finalize

    make_annotation_demo(folder / "demo")
    output = folder / "output"
    draft = annotate(folder / "demo/robot", output, episode=1, fixture=True)
    verify(browser, folder, output / "review.html", draft)
    for decision in ("accepted", "edited", "rejected"):
        result = finalize(
            output / "draft.json",
            folder / f"{decision}.json",
            folder / f"result-{decision}.json",
            dataset=folder / "demo/robot",
        )
        assert (result["labels"] is None) == (decision == "rejected")
        assert (result["comparison"] is None) == (decision == "rejected")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, **({"executable_path": sys.argv[1]} if len(sys.argv) > 1 else {})
        )
        try:
            run(browser, Path(temp))
            print("Browser annotation smoke checks passed.")
        finally:
            browser.close()
