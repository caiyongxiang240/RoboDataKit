"""Optional offline browser smoke for the two full v0.7 example reports."""

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright


def check(browser, path, preview):
    for width, height in [(1440, 944), (390, 844)]:
        page = browser.new_page(viewport=dict(width=width, height=height), offline=True)
        page.set_default_timeout(4000)
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.goto(path.resolve().as_uri())
        report = json.loads(page.locator("#payload").text_content())
        assert page.locator("h1").text_content() == report["title"]
        assert page.locator(".cluster").count() == report["diversity"]["k"]
        assert page.locator("#map canvas").is_visible()
        if width == 1440 and preview and report["workspace"]["available"]:
            page.screenshot(path=str(preview), full_page=True)
        for key in ["umap", "byTask", "episodesTask", "frames", "next", "prev", "pca", "why"]:
            page.click("#" + key)
        assert page.locator("dialog").is_visible()
        page.click("#close")
        page.click("#actions")
        assert page.locator("#corr button").count() == len(report["action_geometry"]["active"]) - 1
        page.locator("#axisList button").last.click()
        page.click("#steps")
        page.click("#joints")
        page.click("#values")
        expected = report["diversity"]["clusters"][0]["state_p50"][1][0]
        cell = page.locator("#phaseTable tbody tr:first-child td:nth-child(3)")
        assert abs(float(cell.text_content()) - expected) < 0.001
        page.locator("#phaseTable tbody button").first.click()
        assert page.locator("#map").is_visible()
        page.click("#workspace")
        if report["workspace"]["available"]:
            page.locator("#planes button").last.click()
            page.select_option("#spaceEp", index=2)
            assert page.locator("#spaceChart").is_visible()
        else:
            assert page.locator("#noSpace").is_visible()
        for tab in ["workspace", "joints", "actions", "overview"]:
            page.click("#" + tab)
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert not errors, errors
        print(path.name, width, "PASS")
        page.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--chrome", help="Path to Chrome, otherwise use Playwright Chromium")
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.chrome, headless=True)
        for report in args.reports:
            check(browser, report, args.preview)
        browser.close()
