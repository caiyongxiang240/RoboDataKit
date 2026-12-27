"""Check the public entry points against the package and its recorded experiments."""

from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
import re
import unittest
from urllib.parse import unquote, urlsplit

from examples.plot_alignment import render
from robodatakit.cli import main

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "docs" / "README.md"
REFERENCE = ROOT / "reference"


def headings(path):
    """Return the fragments for the simple, unique headings used by navigation links."""
    titles = re.findall(r"^#{1,6} (.+)$", path.read_text(encoding="utf-8"), re.MULTILINE)
    return {re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-") for title in titles}


class DocumentationTests(unittest.TestCase):
    def test_every_command_has_a_reference_entry(self):
        output = StringIO()
        with redirect_stdout(output), self.assertRaises(SystemExit) as status:
            main(["--help"])
        self.assertEqual(status.exception.code, 0)
        choices = re.search(r"\{([a-z0-9,\s-]+)\}", output.getvalue())
        self.assertIsNotNone(choices)
        commands = {name.strip() for name in choices[1].split(",")}
        entries = set()
        for line in INDEX.read_text(encoding="utf-8").splitlines():
            if line.startswith("|"):
                for invocation in re.findall(r"`([^`]+)`", line.split("|")[2]):
                    entries.add(invocation.split()[0])
        self.assertSetEqual(commands, entries)

    def test_chapters_are_reachable_from_both_reading_paths(self):
        guide = (ROOT / "GUIDE.md").read_text(encoding="utf-8")
        index = INDEX.read_text(encoding="utf-8")
        for path in ROOT.glob("*.md"):
            if path.read_text(encoding="utf-8").startswith("# RoboDataKit v"):
                self.assertIn(f"({path.name})", guide)
                self.assertIn(f"(../{path.name})", index)

    def test_local_links_and_entry_scripts_exist(self):
        for folder in (ROOT, ROOT / "docs", ROOT / "examples", REFERENCE):
            for path in folder.glob("*.md"):
                doc = path.read_text(encoding="utf-8")
                targets = re.findall(r"\]\(([^\s)]+)\)", doc)
                targets.extend(re.findall(r'<(?:img|a)\s+(?:src|href)="([^"]+)"', doc))
                for target in targets:
                    url = urlsplit(target)
                    if url.scheme or url.netloc:
                        continue
                    link = path.parent / unquote(url.path) if url.path else path
                    message = f"{path.name} links to {target}"
                    self.assertTrue(link.exists(), message)
                    if url.fragment and link.suffix == ".md":
                        self.assertIn(unquote(url.fragment), headings(link), message)
                for script in re.findall(r"\bexamples/[\w.-]+\.(?:py|sh)\b", doc):
                    self.assertTrue((ROOT / script).is_file(), f"{path.name} refers to {script}")

    def test_readme_grasp_counts_and_chart_follow_the_saved_trials(self):
        records = json.loads((REFERENCE / "study-grasp.json").read_text(encoding="utf-8"))
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for model, label in (("act", "(ACT)"), ("diffusion", "Diffusion Policy")):
            row = next(line for line in readme.splitlines() if line.startswith("| ") and label in line)
            rates = []
            for variant in ("lagged", "full"):
                trials = [
                    trial["success"]
                    for run in records["runs"]
                    if run["model"] == model and run["variant"] == variant
                    for trial in run["rollout"]["in_domain"]
                ]
                rates.append(sum(trials) / len(trials))
                self.assertIn(f"{sum(trials)}/{len(trials)} ({rates[-1]:.1%})", row)
            self.assertIn(f"{100 * (rates[1] - rates[0]):+.1f} percentage points", row)
        self.assertEqual(
            render(records), (REFERENCE / "grasp-alignment.svg").read_text(encoding="utf-8")
        )

    @unittest.skipUnless(find_spec("PIL"), "requires Pillow to decode the gallery")
    def test_gallery_contains_complete_animated_trials(self):
        from PIL import Image, ImageSequence
        from examples.make_annotation_demo import COUNT
        from examples.render_gallery import tracking
        from robodatakit.grasp import HORIZON

        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        expected = {"slip": COUNT, "grasp": HORIZON, "tracking": sum(1 for _ in tracking())}
        for name, count in expected.items():
            with self.subTest(name=name):
                path = f"docs/{name}.gif"
                self.assertIn(f"]({path})", readme)
                with Image.open(ROOT / path) as image:
                    self.assertEqual(image.info["loop"], 0)
                    self.assertEqual(image.n_frames, count)
                    for frame in ImageSequence.Iterator(image):
                        frame.load()
                        self.assertEqual(frame.size, (480, 384))
                        self.assertGreater(frame.info["duration"], 0)

    @unittest.skipUnless(find_spec("PIL") and find_spec("mujoco"), "requires simulation extras")
    def test_gallery_rejects_mismatched_recorded_lift(self):
        from examples.render_gallery import grasp
        from robodatakit.grasp import HORIZON, START

        trial = {
            "seed": 2000000,
            "actions": [START.tolist()] * HORIZON,
            "heights": [1.0] * HORIZON,
            "bilateral": [False] * HORIZON,
            "success": False,
        }
        run = {
            "config": {"model": "act", "views": [0, 1], "fusion": "concat"},
            "rollout": {"in_domain": {"example": trial}},
        }
        with self.assertRaisesRegex(ValueError, "diverged at step 1"):
            next(grasp({"runs": [{}, {}, run]}))
