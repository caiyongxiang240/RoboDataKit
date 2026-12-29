"""Exercise the published study protocol on a small real panel and verify its evidence."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow to run active perception studies")

from robodatakit import active_plan, active_policy, active_report, active_runs, search_proposals
from robodatakit.bench_audit import _files
from robodatakit.cli import main
from robodatakit.pair_plan import read

DESIGN = Path(__file__).resolve().parents[1] / "examples" / "active.json"


class StudyTests(unittest.TestCase):
    def test_schedule_matches_each_controller_and_delay_on_the_same_pairs(self):
        _, panel = active_plan.panels(active_plan.load(DESIGN))
        prices = {name: i + 2 for i, name in enumerate(active_policy.ARMS)}
        frozen = dict(model={}, timers={}, profile=prices)
        tasks = active_runs._schedule(Path("traces"), 156, panel, {}, frozen)
        self.assertEqual([t.index for t in tasks], list(range(156, 1276)))
        for arm in active_policy.ARMS:
            for controller, delay in active_plan.CONDITIONS:
                group = [t for t in tasks if (t.arm, t.controller, t.delay) == (arm, controller, delay)]
                main_panel = (controller, delay) == ("fixed", "zero")
                self.assertEqual(
                    [(t.case, t.seed) for t in group],
                    panel if main_panel else active_plan.diagnostic(panel),
                )
                self.assertEqual(
                    {t.inference_ms for t in group},
                    {dict(zero=0, stress=80, profile=prices[arm])[delay]},
                )
                self.assertEqual(sum(t.compare_steering for t in group), 8 if main_panel else 0)

    def test_reject_invalid_parallelism_and_existing_paths_without_writes(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "study"
            for value in (0, False, 9, 1.5):
                with self.assertRaisesRegex(ValueError, "workers"):
                    active_runs.run(DESIGN, folder, workers=value)
                self.assertFalse(folder.exists())
            folder.mkdir()
            with self.assertRaises(FileExistsError):
                active_runs.run(DESIGN, folder)
            self.assertEqual(list(folder.iterdir()), [])

    def test_rebuild_a_small_study_and_reject_a_resealed_decision_summary(self):
        dev, panel = active_plan.panels(active_plan.load(DESIGN))
        subset = active_plan.diagnostic(panel)[:2]
        arms = ("History", "Hold", "Legacy timer", "Selected timer", "Active")
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            stack.enter_context(patch.object(active_runs, "ProcessPoolExecutor", ThreadPoolExecutor))
            for module in (active_runs, active_report):
                stack.enter_context(patch.object(module, "ARMS", arms))
            stack.enter_context(patch.object(active_plan, "CONDITIONS", (("fixed", "zero"),)))
            stack.enter_context(patch.object(active_plan, "panels", return_value=(dev[:1], subset)))
            stack.enter_context(
                patch.object(active_runs, "grid", return_value=search_proposals.grid()[:1])
            )
            folder = Path(tmp) / "study"
            result = active_runs.run(DESIGN, folder)
            self.assertEqual(result["episodes"], 24)
            self.assertEqual(result["replays"], 20)
            self.assertNotIn("___ACTIVE_JSON___", (folder / "report.html").read_text(encoding="utf-8"))
            self.assertEqual(result, active_runs.verify(folder, reference=folder / "summary.json"))
            report = read(folder / "report.json")
            report["scores"]["Active"]["clean"] += 1
            (folder / "report.json").write_text(json.dumps(report), encoding="utf-8")
            receipt = dict(format=active_plan.FORMAT, files=_files(folder))
            (folder / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "report.json"):
                active_runs.verify(folder, replay=True)
            (folder / "extra.json").touch()
            with self.assertRaisesRegex(ValueError, "receipt.json"):
                active_runs.verify(folder)

    def test_cli_forwards_the_replay_mode_and_reference(self):
        with patch.object(active_runs, "verify", return_value={}) as verify, redirect_stdout(StringIO()):
            self.assertEqual(
                main(["active-verify", "out", "--replay", "--workers", "3", "--reference", "ref.json"]),
                0,
            )
            verify.assert_called_once_with(
                Path("out"), workers=3, replay=True, reference=Path("ref.json")
            )
