"""Run a browser smoke test on the two full v0.8 HTML examples."""

from pathlib import Path
import argparse
import json

from playwright.sync_api import sync_playwright


def check(browser, report, preview):
    for width, height in [(1440, 896), (390, 844)]:
        page = browser.new_page(viewport=dict(width=width, height=height), offline=True)
        page.set_default_timeout(3500)
        errors = []
        page.on("pageerror", lambda msg: errors.append(str(msg)))
        page.goto(report.resolve().as_uri())
        data = json.loads(page.locator("#payload").text_content())
        candidates = data["summary"]["candidates"]
        assert candidates == sum(e["pca"] is not None for e in data["episodes"])
        assert page.locator("#map canvas").is_visible()
        if width == 1440 and preview and data["features"]["workspace_eligible"]:
            page.screenshot(path=str(preview), full_page=True)

        def click(selector):
            page.locator("#" + selector).first.click()

        click("prev")
        assert int(page.locator("#step").input_value()) == data["summary"]["train"] - 1
        click("next")
        click("openRecord")
        assert page.locator("#record").is_visible()
        click("recordMap")
        click("compare")
        assert page.locator("#methods tbody tr").count() == len(data["methods"])
        click("radiusAll")
        click("methods tbody tr:first-child button")
        click("viewMethod")
        assert page.locator("#mode").input_value() == data["methods"][0]["method"]
        click("auditLink")
        assert page.locator("#checks").is_visible()
        click("groups tbody button")
        click("clear")
        page.select_option("#status", "train")
        assert page.locator("#decisionTable tbody tr").count() == min(data["summary"]["train"], 12)
        page.fill("#search", "no match")
        assert page.is_visible("#decisionTable td.empty")
        click("clear")
        click("forward")
        click("back")
        click("why")
        assert page.is_visible("dialog")
        click("close")
        for tab in ["audit", "decisions", "compare", "overview"]:
            click(tab)
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert not errors, errors
        print(report.name, width, "PASS")
        page.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--chrome")
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.chrome, headless=True)
        for path in args.reports:
            check(browser, path, args.preview)
        browser.close()
