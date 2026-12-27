"""Exercise comparisons of matched experiments and histories that require separate axes."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

from robodatakit.experiment_compare import compare_experiments


def _run(tag, losses=(1.5, 1.0), **changes):
    params = dict(model="mlp", epochs=len(losses), seed=4, lr=0.001, batch_size=4)
    params.update(changes)
    return dict(
        run_id=tag * 32,
        name="run-" + tag,
        experiment="reach",
        version="f" * 64,
        stream_id="e" * 64,
        code_sha256="d" * 64,
        parent=None,
        recipe="c" * 64,
        checkpoint_sha256="b" * 64,
        weights_sha256="a" * 64,
        params=params,
        environment={"python": "3.12.16", "packages": {"torch": "2.8"}},
        history=[
            dict(epoch=i, loss=loss, steps=3, samples=12, seconds=i) for i, loss in enumerate(losses, 1)
        ],
    )


class ExperimentComparison(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name) / "comparison"

    def test_summary_and_total_throughput_preserve_input_order(self):
        first = _run("a")
        alternate = _run("b", (1.25, 0.75), lr=0.01)
        report = compare_experiments([first, alternate], self.output)
        self.assertEqual(json.loads((self.output / "comparison.json").read_text()), report)
        self.assertEqual(report["varying_parameters"], ["lr"])
        a, b = report["runs"]
        self.assertIsNone(a["loss_delta"])
        self.assertEqual((a["steps"], a["samples_per_second"]), (6, 8.0))
        self.assertEqual(b["baseline_run_id"], a["run_id"])
        self.assertEqual((b["final_loss"], b["loss_delta"]), (0.75, -0.25))
        self.assertEqual(a["history"][-1], {"epoch": 2, "loss": 1.0})
        page = (self.output / "index.html").read_text()
        self.assertIn("checkpoint_sha256", page)
        svg = ElementTree.fromstring(page[page.index("<svg") : page.index("</svg>") + 6])
        self.assertEqual(len(svg.findall("g/polyline")), 2)
        self.assertEqual(len(svg.findall("g/circle")), 4)
        with self.assertRaises(FileExistsError):
            compare_experiments([first, alternate], self.output)

    def test_never_subtract_incompatible_objectives_or_budgets(self):
        runs = [
            _run("a"),
            _run("b", model="diffusion"),
            _run("c", (1.0,)),
            dict(_run("d"), stream_id="b" * 64),
            dict(_run("e"), version="0" * 64),
            dict(_run("f"), parent="1" * 64),
            dict(_run("0"), code_sha256="2" * 64),
            _run("1", seed=14),
        ]
        report = compare_experiments(runs, self.output)
        self.assertEqual([r["group"] for r in report["runs"]], [1, 2, 3, 4, 5, 6, 7, 1])
        self.assertEqual([r["loss_delta"] for r in report["runs"]], [None] * 7 + [0])
        self.assertEqual(report["varying_parameters"], ["epochs", "model", "seed"])
        page = (self.output / "index.html").read_text()
        self.assertEqual(page.count("<svg"), 7)
        self.assertIn("identical losses", page)

    def test_escape_all_display_fields_and_render_a_flat_single_epoch(self):
        content = "</title></svg><script>alert(1)</script>"
        first = _run("a", (0.0,))
        first["name"] = content
        first["params"][content] = content
        first["environment"][content] = content
        compare_experiments([first, _run("b", (0.0,))], self.output)
        page = (self.output / "index.html").read_text()
        self.assertIn("&lt;script&gt;", page)
        self.assertNotIn("<script", page)
        self.assertNotIn("nan", page.lower())
        self.assertEqual(page.count("<circle"), 2)

    def test_reject_duplicates_invalid_numbers_or_incomplete_epochs(self):
        a = _run("a")
        for invalid in (
            [a],
            [a, a],
            [a, _run("b", (float("nan"),))],
            [a, _run("b", epochs=3)],
            [a, dict(_run("b"), history=[])],
        ):
            with self.assertRaises(ValueError):
                compare_experiments(invalid, self.output)
            self.assertFalse(self.output.exists())
