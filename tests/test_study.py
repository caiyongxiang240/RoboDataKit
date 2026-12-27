"""Regression checks for the published observations, paired replay and CLI."""

from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from robodatakit.cli import main
from robodatakit.study import analyze, replay_study

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "reference/study-grasp.json"


class PublishedStudy(unittest.TestCase):
    def test_reference_pairs_and_controls(self):
        raw = json.loads(RECORDS.read_text(encoding="utf-8"))
        plan = json.loads((ROOT / "examples/study_grasp.json").read_text(encoding="utf-8"))
        self.assertEqual(raw["plan"], plan)
        report = analyze(raw)
        self.assertEqual(len(report["runs"]), 144)
        for control, domains in report["controls"].items():
            for trials in domains.values():
                self.assertEqual(len(trials), plan["trials"])
                self.assertTrue(all(t["success"] == (control == "expert") for t in trials))
        rows = [r for r in report["stats"]["comparisons"] if r["primary"]]
        self.assertEqual(len(rows), 8)
        act, diff = [r for r in rows if r["variant"] == "lagged"]
        self.assertEqual((act["wins"], act["losses"], act["ties"]), (69, 15, 60))
        self.assertEqual(act["delta"], 0.375)
        self.assertEqual(act["p_holm"], 0.08203125)
        self.assertEqual(diff["p_holm"], 0.0625)

    def test_recompute_ignore_stale_summary_and_refuse_changed_outcome(self):
        with TemporaryDirectory() as tmp:
            source, dest = Path(tmp) / "copy.json", Path(tmp) / "report"
            raw = json.loads(RECORDS.read_text(encoding="utf-8"))
            raw["stats"] = {"seed_count": 1}
            source.write_text(json.dumps(raw))
            result = replay_study(source, dest)
            self.assertEqual(result["stats"]["seed_count"], 12)
            html = (dest / "report.html").read_text(encoding="utf-8")
            self.assertIn(raw["sha256"], html)
            self.assertNotIn("___STUDY_JSON___", html)
            saved = (dest / "report.json").read_text(encoding="utf-8")
            self.assertEqual(analyze(json.loads(saved)), result)
            with self.assertRaises(FileExistsError):
                replay_study(source, dest)
            raw["runs"][0]["rollout"]["shifted"][0]["success"] ^= True
            source.write_text(json.dumps(raw))
            with redirect_stderr(io.StringIO()) as err:
                code = main(["study-report", str(source), "--output", str(dest / "bad")])
            self.assertEqual(code, 2)
            self.assertIn("observations changed", err.getvalue())
            self.assertFalse((dest / "bad").exists())


@unittest.skipUnless(all(find_spec(p) for p in ("torch", "PIL", "mujoco")), "needs vision and sim")
class TrainingBlock(unittest.TestCase):
    def test_phase_shift_changes_only_half_the_starts(self):
        from types import SimpleNamespace
        import torch
        from robodatakit.study_train import PhaseReplay

        w = SimpleNamespace(start=torch.arange(4) * 24, lengths=torch.full((4,), 24))
        full = PhaseReplay(w, [10, 11, 12], 91)
        late = PhaseReplay(w, [14, 15, 16], 91)
        for _ in range(3):
            a, b = full.draw(64), late.draw(64)
            self.assertTrue(torch.equal(a // 24, b // 24))
            self.assertTrue(torch.equal(a[:32], b[:32]))
            self.assertTrue(torch.equal(a[32:] + 4, b[32:]))
            self.assertEqual(set((a[32:] % 24).tolist()), {10, 11, 12})

    def test_cli_keeps_source_and_repeats_all_observations(self):
        from robodatakit.vision_corpus import grasp_demo, read_corpus

        with TemporaryDirectory() as tmp:
            data = Path(tmp) / "lab"
            original = grasp_demo(data, train=4, validation=2)
            args = ["study", str(data), "--plan", str(ROOT / "examples/study_smoke.json"), "--output"]
            with redirect_stderr(io.StringIO()):
                self.assertEqual(main([*args, str(data / "nested")]), 2)
                self.assertEqual(main([*args, str(data.parent / "bad"), "--workers", "0"]), 2)
            self.assertFalse((data / "nested").exists())
            copies = []
            for folder in ("a", "b"):
                dest = Path(tmp) / folder
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(main([*args, str(dest)]), 0)
                report = json.loads((dest / "report.json").read_text(encoding="utf-8"))
                self.assertEqual(len(report["runs"]), 12)
                self.assertEqual(report["digest"], original["digest"])
                self.assertTrue(all(r["ci95"] is None for r in report["stats"]["comparisons"]))
                self.assertTrue((dest / "protocol.json").is_file())
                copies.append(report)
            self.assertEqual(read_corpus(data).digest, original["digest"])
            self.assertEqual(copies[0], copies[1])
