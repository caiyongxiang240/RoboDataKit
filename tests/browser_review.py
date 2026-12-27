"""Optional offline Chromium smoke test. Run as python -m tests.browser_review from repo."""

import json
from pathlib import Path
import tempfile

from playwright.sync_api import sync_playwright
from examples.make_review_demo import make_review_demo
from robodatakit.replay import write_replay


def verify(browser, folder):
    root = folder / "demo"
    make_review_demo(root)
    config = json.loads(Path("examples/review_demo.json").read_text())
    dest = folder / "review.html"
    write_replay(root, dest, episode=1, review_config=config)
    write_replay(root, folder / "empty.html", episode=0, review_config=config)

    errors = []

    def new_tab(source=dest, block=False):
        p = browser.new_page(viewport={"width": 1420, "height": 930}, offline=True)
        p.set_default_timeout(3500)
        p.on("pageerror", lambda e: errors.append(str(e)))
        if block:
            p.add_init_script(
                "Object.defineProperty(window,'localStorage',{get(){throw Error('not available')}})"
            )
        p.goto(source.resolve().as_uri())
        p.locator("#frame").filter(has_text="Frame ").wait_for()
        return p

    def at(i):
        p.locator("#frame").filter(has_text=f"Frame {i} /").wait_for()

    def move(i):
        p.eval_on_selector("#seek", "(e,i)=>{e.value=i;e.dispatchEvent(new Event('input'))}", i)
        at(i)

    def choose(rule, frame, where=".entry"):
        p.locator(f'{where}[data-rule="{rule}"][data-frame="{frame}"]').click()
        at(frame)

    p = new_tab()
    assert p.locator(".entry").count() == 7
    choose("action_jump", 9, "#lanes button")
    assert p.input_value("#actionAxis") == "1"
    assert p.locator("#value-du").inner_text() == "-0.800"
    choose("joint_acceleration", 6)
    assert p.input_value("#axis") == "0"
    assert p.locator(".videoEvent").count() == 4
    assert p.locator("#value-a").inner_text() == "-60.000"
    assert p.locator("figcaption span:first-child").all_text_contents() == ["PTS 2.600 s", "PTS 3.100 s"]
    assert p.locator(".axisHit").first.get_attribute("aria-pressed") == "true"
    p.click("[data-choice=confirmed]")
    note = "Review A <tag> both views agree"
    p.fill("#note", note)
    p.press("#note", "ArrowLeft")
    p.press("#note", "Space")
    at(6)
    p.fill("#note", note)
    choose("joint_speed", 6)
    assert p.locator("#stateTag").inner_text() == "Pending"
    p.click("[data-choice=dismissed]")
    choose("joint_acceleration", 6)
    assert p.locator("#stateTag").inner_text() == "Confirmed anomaly"
    assert p.input_value("#note") == note
    p.reload()
    choose("joint_acceleration", 6)
    assert p.input_value("#note") == note
    p.select_option("#filter", "confirmed")
    assert p.locator(".entry").count() == 1
    p.select_option("#filter", "all")
    choose("stationary_segment", 14)
    p.select_option("#rate", "2")
    p.click("#preview")
    at(19)
    p.wait_for_selector('#play[aria-label="Play"]')
    assert p.locator("#play").get_attribute("aria-label") == "Play"
    assert p.locator(".videoEvent").count() == 2
    p.click("#locate")
    at(14)
    p.click("[data-choice=uncertain]")
    p.click("#pending")
    at(2)
    p.click("#point")
    assert p.locator(".entry").count() == 8
    p.click("#point")
    assert p.locator(".entry").count() == 8
    p.once("dialog", lambda dialog: dialog.accept())
    p.click("#remove")
    assert p.locator(".entry").count() == 7
    move(3)
    p.click("#rangeStart")
    move(8)
    p.click("#rangeStart")
    at(3)
    assert p.locator("#focusTitle").inner_text().endswith("F3–8")
    p.fill("#note", "Range marker")
    with p.expect_download() as item:
        p.click("#export")
    file = folder / "decisions.json"
    item.value.save_as(file)
    doc = json.loads(file.read_text())
    assert len(doc["events"]) == 8 and len(set(x["id"] for x in doc["events"])) == 8
    assert sum(x["review"]["status"] == "confirmed" for x in doc["events"]) == 1
    assert "images" not in doc
    p.close()
    p = new_tab()
    assert p.locator(".entry").count() == 7
    p.set_input_files("#infile", file)
    p.locator("#saveState").filter(has_text="Import complete").wait_for()
    choose("manual", 3)
    assert p.input_value("#note") == "Range marker"
    choose("joint_acceleration", 6)
    assert p.input_value("#note") == note
    for key in ["id", "status", "missing", "duplicate", "run"]:
        invalid = json.loads(file.read_text())
        if key == "run":
            invalid["run_id"] = "wrong"
        elif key == "id":
            invalid["events"][0]["id"] = "bad"
        elif key == "status":
            invalid["events"][0]["review"]["status"] = "invalid"
        elif key == "missing":
            invalid["events"].pop()
        elif key == "duplicate":
            invalid["events"].append(invalid["events"][0])
        bad = folder / (key + ".json")
        bad.write_text(json.dumps(invalid))
        p.eval_on_selector("#saveState", "(e)=>e.textContent=''")
        p.set_input_files("#infile", bad)
        p.locator("#saveState").filter(has_text="Import failed").wait_for()
        assert p.input_value("#note") == note and p.locator(".entry").count() == 8
    p.click("#resetChoice")
    assert p.locator("#stateTag").inner_text() == "Pending"
    p.close()
    p = new_tab(folder / "empty.html")
    assert p.locator("#empty").is_visible()
    p.click("#point")
    assert p.locator("#focusTitle").inner_text().endswith("F0")
    p.close()
    p = new_tab(block=True)
    choose("action_jump", 2)
    p.click("[data-choice=confirmed]")
    assert "Saved only" in p.inner_text("#saveState")
    with p.expect_download() as item:
        p.click("#export")
    assert item.value.suggested_filename.endswith(".json")
    p.close()
    assert not errors, errors
    print("Browser review smoke checks passed.")


if __name__ == "__main__":
    import sys

    with tempfile.TemporaryDirectory() as temp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, **({"executable_path": sys.argv[1]} if len(sys.argv) > 1 else {})
        )
        try:
            verify(browser, Path(temp))
        finally:
            browser.close()
