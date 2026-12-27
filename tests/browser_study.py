"""Offline paired study smoke test. Run python -m tests.browser_study [chromium executable]."""

import csv
from pathlib import Path
import sys
import tempfile

from playwright.sync_api import sync_playwright

from robodatakit.reports import write_standalone
from robodatakit.study_stats import DOMAINS, VARIANTS, summarize


def fixture(folder, *, single=False):
    """Prescribe all four scene outcomes without fitting any policies."""
    plan = dict(
        title="Grasp </script><img src=x>",
        models=["act"] if single else ["act", "diffusion"],
        seeds=[1234567890] if single else [11, 12],
        trials=1 if single else 2,
        trial_seed=2_100_000,
        budget=16,
        steps=200,
        warmup=20,
        batch_size=32,
        lag=2,
        label_shift=4,
    )
    runs = []
    for model in plan["models"]:
        for seed in plan["seeds"]:
            for variant in VARIANTS:
                rollout = {}
                for domain in DOMAINS:
                    outcomes = [variant == "full", False]
                    if variant == "unclean":
                        outcomes = [seed == 12, seed == 11]
                    if model == "diffusion" and domain == "shifted":
                        outcomes = [variant != "full", variant != "full"]
                    scenes = [
                        dict(seed=plan["trial_seed"] + i, success=ok, final_height=0.1 if ok else 0)
                        for i, ok in enumerate(outcomes[: plan["trials"]])
                    ]
                    # Correct pairing depends on scene IDs, never list position.
                    rollout[domain] = scenes if variant == "full" else scenes[::-1]
                runs.append(
                    dict(
                        model=model,
                        seed=seed,
                        variant=variant,
                        metrics={"nmae": 0.025 if variant == "full" else 0.04, "mae": 0.004},
                        rollout=rollout,
                    )
                )
    path = folder / ("single.html" if single else "study.html")
    data = dict(title=plan["title"], plan=plan, runs=runs[::-1], stats=summarize(runs, plan))
    write_standalone(data, folder / "source", None, path, "study.html", "___STUDY_JSON___")
    return path.as_uri()


def verify(browser, folder):
    p = browser.new_page(viewport={"width": 1360, "height": 900}, offline=True)
    errors = []
    p.on("pageerror", lambda error: errors.append(str(error)))
    p.set_default_timeout(4500)
    p.goto(fixture(folder))
    assert p.inner_text("#title") == "Grasp </script><img src=x>" and not p.locator("img").count()
    assert p.inner_text("#scope") == "ACT · Standard"
    assert p.locator(".option").count() == p.locator(".band").count() == 5
    assert p.locator(".pv").all_inner_texts() == ["1.0000"] * 4 + ["—"]
    assert p.inner_text("#primary") == "Primary" and "8 tests" in p.inner_text("#pnote")
    assert p.locator("#success b").all_inner_texts() == ["50.0%", "50.0%"]
    assert p.locator("#error b").all_inner_texts() == ["2.50%", "4.00%"]
    assert "4.00 mm" in p.inner_text("#error")
    cells = p.locator("#cells button")
    assert [cell.get_attribute("data-cell") for cell in cells.all()] == [
        "win",
        "loss",
        "both",
        "neither",
    ]
    cells.nth(1).click()
    assert "11" in p.inner_text("#context") and "2100001" in p.inner_text("#context")
    assert "Control only" in p.inner_text("#strip") and "10.0 cm" in p.inner_text("#strip")
    with p.expect_download() as download:
        p.click("#download")
    assert download.value.suggested_filename == "act-in_domain-unclean.csv"
    csv_path = folder / "pairs.csv"
    download.value.save_as(csv_path)
    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(r["full_minus_variant"]) for r in rows] == [1, -1, 0, 0]
    assert rows[1]["training_seed"] == "11" and rows[1]["scene_seed"] == "2100001"
    p.click("[data-variant=raw]")
    assert p.inner_text("#primary") == "Descriptive"
    p.click("[data-variant=lagged]")
    assert p.inner_text(".option[aria-pressed=true] b") == "+50.0"
    assert p.inner_text("#factor") == "Timestamp alignment"
    p.click("[data-choice=diffusion]")
    p.click("[data-choice=shifted]")
    assert p.inner_text("#scope") == "Diffusion Policy · Edge"
    assert p.inner_text("#primary") == "Descriptive"
    assert p.locator(".pv").all_inner_texts() == ["—"] * 5
    assert p.inner_text(".option[aria-pressed=true] b") == "−100.0"
    assert p.locator("#success b").all_inner_texts() == ["0.0%", "100.0%"]
    assert p.locator("#cells [data-cell=loss]").count() == 4
    p.click("summary")
    assert "Holm" in p.inner_text("#rules") and "undefined" not in p.inner_text("body")
    for width in (1024, 390, 320):
        p.set_viewport_size({"width": width, "height": 780})
        assert p.evaluate("document.documentElement.scrollWidth") == width
        assert p.locator(".scale span").last.bounding_box()["height"] < 20
    p.goto(fixture(folder, single=True))
    assert p.locator("#models button").count() == p.locator("#cells button").count() == 1
    assert p.inner_text("#primary") == "Pipeline check" and not p.locator(".band").count()
    assert p.locator(".pv").all_inner_texts() == ["—"] * 5
    assert "1234567890" in p.inner_text("#context")
    assert p.evaluate("document.documentElement.scrollWidth") == 320
    p.close()
    assert not errors, errors


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, **({"executable_path": sys.argv[1]} if len(sys.argv) > 1 else {})
        )
        try:
            verify(browser, Path(temp))
            print("Browser study smoke checks passed.")
        finally:
            browser.close()
