"""Optional offline smoke test on any nonempty 'score --html' report."""

import json
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright


def test_report(browser, path):
    p = browser.new_page(offline=True, viewport={"width": 1400, "height": 960})
    errors = []
    p.on("pageerror", lambda e: errors.append(str(e)))
    p.goto(path.resolve().as_uri())
    p.set_default_timeout(3000)
    d = json.loads(p.locator("#payload").text_content())
    assert p.locator("#rows tr").count() == len(d["episodes"])
    for key, n in d["summary"]["counts"].items():
        if n:
            p.click("[data-status=" + key + "]")
            assert p.locator("#rows tr").count() == n
    p.click("[data-status=all]")
    p.click("#columns th:nth-child(2) button")
    p.click("#rows tr:first-child td:nth-child(6) span")
    assert p.locator("details[open]").first.get_attribute("data-key") == "video"
    p.click("#method")
    assert p.locator("#how").is_visible()
    p.click("#close")
    p.click("#try")
    original = p.inner_text("#grade").split()[0]
    assert p.inner_text("#trial") == original
    for slider in p.locator("#sliders input").all():
        slider.press("Home")
    assert p.inner_text("#trial") == "—"
    p.click("#reset")
    assert p.inner_text("#trial") == original
    p.set_viewport_size({"width": 390, "height": 844})
    assert p.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    assert not errors, errors
    p.close()
    print("Offline dashboard passed:", path.name)


if __name__ == "__main__":
    with sync_playwright() as pw:
        args = {"executable_path": sys.argv[2]} if len(sys.argv) > 2 else {}
        browser = pw.chromium.launch(headless=True, **args)
        try:
            test_report(browser, Path(sys.argv[1]))
        finally:
            browser.close()
