"""Test the paired experiment, proposal archive and independent checks of physical execution."""

from contextlib import redirect_stderr, redirect_stdout
import gzip
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow for the policy experiment")

from robodatakit.cli import main
from robodatakit.memory_analysis import aggregate, contrast, freeze
from robodatakit.memory_experiment import evaluate, profile
from robodatakit.memory_recording import capture, _reconstruct, recorded_groups
from robodatakit.memory_replay import Rule, rollout
from robodatakit.memory_study import study
from robodatakit.memory_trace import save, verify
from robodatakit.vision_corpus import read_corpus
from robodatakit.vla_scenario import scenario_demo

ROOT = Path(__file__).resolve().parents[1]


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.data = Path(folder.name) / "data"
        scenario_demo(cls.data)
        cls.corpus = read_corpus(cls.data)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "runs").mkdir()

    def test_matched_instruction_probes_and_nearest_rank(self):
        class Spy(Rule):
            def reset(self):
                windows.append([])

            def predict(self, images, states, times, text):
                windows[-1].append((images.tobytes(), states.tobytes(), times.tobytes()))
                return super().predict(images, states, times, text)

        windows = []
        ticks = [t for n in range(1, 21) for t in (0, n * 1_000_000)]
        with patch("robodatakit.memory_experiment.perf_counter_ns", side_effect=ticks):
            result = profile(Spy(), self.corpus)
        self.assertEqual([len(x) for x in windows], [1, 10, 10])
        self.assertEqual(windows[1], windows[2])
        self.assertEqual((result["p50_ms"], result["p95_ms"], result["changed"]), (10.0, 19.0, 10))

    def test_measured_delay_rounds_up_twice_and_resets_at_start(self):
        run = next(
            evaluate(Rule(), "rule", self.corpus, clocks=("measured",), calibration={"p95_ms": 66.1})
        )
        self.assertEqual(run["latency_ms"], 67)
        self.assertEqual(run["frames"][0]["due_frame"], 2)
        self.assertIsNone(run["frames"][1]["age_ms"])

    def run_rule(self, scene):
        result = rollout(scene, "fixed", Rule())
        result.update(method="rule", clock="equal", seed=None)
        save(self.root, result)
        return result

    def test_partial_replay_never_imputes_missing_decisions(self):
        clear = self.run_rule("clear")
        outage = self.run_rule("outage")
        frozen = freeze(clear, outage)
        save(self.root, frozen)
        self.assertEqual(frozen["outcome"], "censored")
        c = contrast(clear, outage)
        self.assertEqual((c["first_observation"], c["first_action"], c["first_motion"]), (30, None, 31))
        dest = self.root / frozen["path"]
        for source in (None, self.root / outage["path"]):
            with self.assertRaises(ValueError):
                verify(dest, source=source)
        with redirect_stdout(StringIO()):
            self.assertEqual(
                main(["memory-verify", str(dest), "--source-trace", str(self.root / clear["path"])]), 0
            )

    def test_independent_verification_rejects_a_changed_image_motion_or_score(self):
        run = self.run_rule("extended")
        file = self.root / run["path"]
        raw = gzip.decompress(file.read_bytes())
        self.assertTrue(verify(file)["verified"])
        for key, value in (
            ("action", "wait"),
            ("due_frame", 2),
            ("pose", [0, 0, 3]),
            ("view_sha256", "bad"),
            ("correct", False),
        ):
            edited = json.loads(raw)
            edited["frames"][0][key] = value
            file.write_bytes(gzip.compress(json.dumps(edited).encode()))
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify(file)

    def test_departure_is_a_negative_control(self):
        run = rollout("departure", "pursuit", Rule())
        run.update(method="rule", clock="equal", seed=None)
        result = aggregate([save(self.root, run)])
        self.assertEqual(result["departures"], 1)
        self.assertEqual(result["departure_stops"], 0)
        self.assertEqual(result["trials"], 0)
        self.assertIsNone(result["age_ms"])

    def test_recording_binds_each_stream_to_its_observations(self):
        run = self.run_rule("crossing")
        recorded = capture(run)
        keys = ("equal", "crossing", "fixed")
        new = _reconstruct(recorded, "rule", None, keys, 0)
        self.assertEqual(new["summary"], run["summary"])
        for field, value in [
            ("inputs_sha256", "other"),
            ("compute_ms", []),
            ("outcome", "timeout"),
            ("proposals", ["wander"]),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                _reconstruct(dict(recorded, **{field: value}), "rule", None, keys, 0)

    def test_archived_training_inputs_match_the_recorded_model(self):
        reference = ROOT / "reference"
        with ZipFile(reference / "memory-activities.zip") as archive:
            self.assertEqual(set(archive.namelist()), {"dataset.npz", "manifest.json"})
            for name in archive.namelist():
                (self.root / name).write_bytes(archive.read(name))
        corpus = read_corpus(self.root)
        data = json.loads((reference / "memory-smolvla.json").read_text(encoding="utf-8"))
        self.assertEqual(corpus.digest, data["profile"]["policy"]["corpus"])
        self.assertEqual(corpus.meta, self.corpus.meta)
        for split in ("train", "validation"):
            for local, saved in zip(getattr(self.corpus, split), getattr(corpus, split)):
                self.assertEqual(local["u"].tolist(), saved["u"].tolist())

    def test_recorded_model_must_match_the_training_corpus(self):
        from types import SimpleNamespace

        with self.assertRaisesRegex(ValueError, "corpus"):
            next(
                recorded_groups(
                    ROOT / "reference" / "memory-smolvla.json", SimpleNamespace(digest="another")
                )
            )

    def test_invalid_inputs_and_failure_do_not_publish_a_partial_report(self):
        dest = self.root / "out"
        for options in (
            dict(seeds=[1, 1]),
            dict(seeds=[-1]),
            dict(seeds=[]),
            dict(adapter=self.data),
            dict(source=self.data),
            dict(device="mps"),
            dict(adapter=self.data, recording=self.data),
        ):
            with self.assertRaises(ValueError):
                study(self.data, dest, **options)
        with patch("robodatakit.memory_study.save", side_effect=RuntimeError("interrupted")):
            with redirect_stderr(StringIO()):
                self.assertEqual(main(["memory-study", str(self.data), "--output", str(dest)]), 2)
        self.assertFalse(dest.exists())
        dest.mkdir()
        with self.assertRaises(FileExistsError):
            study(self.data, dest)
