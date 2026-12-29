"""Check the original development pilot and its deliberately mismatched screens."""

import gzip
from hashlib import sha256
from importlib.util import find_spec
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow to exercise the paired pilot")

from robodatakit.batch_store import _encode
from robodatakit.bench_plan import load_plan
from robodatakit.bench_probe import CONDITIONS, PLAN, record, trials
from robodatakit.bench_score import evaluate
from robodatakit.mining_runs import read, write
from robodatakit.pair_pilot import RECORDS, _group, _trace, pilot

ROOT = Path(__file__).resolve().parents[1]


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plan = load_plan(ROOT / "examples/benchmark.json", all_seeds=True)
        cls.models = {(a, m["seed"]): m for a, p in plan["policies"].items() for m in p["models"]}
        cls.runs = dict(zip(CONDITIONS, islice(trials(plan), len(CONDITIONS))))

    def test_the_control_is_a_visible_screen_change_under_one_future(self):
        short, long = _group(self.runs)
        self.assertEqual((short["public_frame"], short["decision_frame"]), (66, 75))
        self.assertTrue(long["censored"])
        self.assertIsNone(long["decision_frame"])
        missing = dict(self.runs)
        missing["departure", 2.8] = missing["departure", 4.4]
        with self.assertRaisesRegex(ValueError, "escaped"):
            _group(missing)

    def test_pilot_rejects_partial_or_substituted_records(self):
        self.assertEqual(RECORDS, read(ROOT / "reference/integrity.json")["probe"]["records"])
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            first = self.runs["return", 4.4]
            write(directory / "probes.json", [record(first, evaluate(first))])
            with self.assertRaisesRegex(ValueError, "360 development records"):
                pilot(directory)

    def test_valid_media_cannot_be_reassigned_to_another_checkpoint_or_partition(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "traces/probe"
            folder.mkdir(parents=True)
            trial = self.runs["return", 4.4]
            row = record(trial, evaluate(trial))
            key = trial["key"]
            raw = gzip.compress(_encode(trial), mtime=0)
            file = folder / (key + ".json.gz")
            file.write_bytes(raw)
            entry = dict(
                key=key,
                trace_sha256=sha256(raw).hexdigest(),
                plan=PLAN,
                split="development",
                session=trial["job"]["session"],
                arm=row["arm"],
                seed=row["seed"],
            )
            self.assertEqual(_trace(root, entry, row, self.models)["key"], key)
            for changed in [
                dict(entry, split="test"),
                dict(entry, arm="Wait once"),
                dict(entry, session="alias"),
            ]:
                with self.assertRaisesRegex(ValueError, "development role"):
                    _trace(root, changed, row, self.models)
            with self.assertRaisesRegex(ValueError, "development role"):
                _trace(
                    root, entry, row, {("baseline", row["seed"]): self.models["candidate", row["seed"]]}
                )
            file.write_bytes(raw + b"changed")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                _trace(root, entry, row, self.models)
