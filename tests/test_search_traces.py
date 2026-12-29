"""Exercise publication, interrupted slots and independent search-trace verification."""

from contextlib import contextmanager
import gzip
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow to exercise search evidence")

from robodatakit.batch_store import _encode
from robodatakit.bench_engine import unpack
from robodatakit.bench_plan import load_plan
from robodatakit.mining_runs import publish
from robodatakit.pair_plan import public, read
from robodatakit.pair_world import simulate
from robodatakit.search_traces import Evidence

ROOT = Path(__file__).resolve().parents[1]
TIMER = dict(wait_calls=1, scan_calls=2, pause_calls=1)
OWNER = "grid/0/1"


@contextmanager
def interrupt_after_publish(folder):
    with publish(folder) as staging:
        yield staging
    raise KeyboardInterrupt


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = load_plan(ROOT / "examples/benchmark.json", all_seeds=True)["policies"]
        cls.case = public(read(ROOT / "examples/paired.json"))["cases"][0]
        cls.panel = [(cls.case, 29)]
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.source = Path(tmp.name)
        cls.rows, cls.receipts = Evidence(cls.source, cls.models).panel(TIMER, cls.panel, owner=OWNER)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "traces"
        self.first = self.root / self.receipts[0]["key"]
        self.trace = self.first / "trace.json.gz"

    def test_recovery_on_both_sides_of_the_atomic_rename(self):
        worker = Evidence(self.root, self.models)
        with patch("robodatakit.search_traces.write", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                worker.panel(TIMER, self.panel, owner=OWNER)
        self.assertEqual(worker.account(OWNER), [])
        with patch("robodatakit.search_traces.publish", interrupt_after_publish):
            with self.assertRaises(KeyboardInterrupt):
                worker.panel(TIMER, self.panel, owner=OWNER)

        resumed = Evidence(self.root, self.models)
        partial = resumed.account(OWNER)
        self.assertEqual(len(partial), 1)
        audit = Evidence(self.root, self.models, readonly=True, replay=True)
        with patch("robodatakit.search_traces.simulate", wraps=simulate) as execute:
            self.assertEqual(audit.account(OWNER, candidate=TIMER, panel=self.panel), partial)
            execute.assert_called_once()
        with self.assertRaisesRegex(ValueError, "expected prefix"):
            audit.account(OWNER, candidate=dict(TIMER, wait_calls=0), panel=self.panel)
        with patch("robodatakit.search_traces.simulate", wraps=simulate) as execute:
            rows, receipts = resumed.panel(TIMER, self.panel, owner=OWNER)
            self.assertEqual(rows, self.rows)
            self.assertEqual(receipts[:1], partial)
            self.assertFalse(any(r["hit"] for r in receipts))
            rows[0].clear()
            shared, hits = resumed.panel(TIMER, self.panel, owner="random/0/4")
            self.assertEqual(shared, self.rows)
            self.assertEqual(hits, [dict(r, hit=True) for r in receipts])
            self.assertEqual(resumed.account("random/0/4"), [])
            self.assertEqual(execute.call_count, 1)

    def test_readonly_replay_and_job_identity(self):
        review = Evidence(self.root, self.models, readonly=True, replay=True)
        with self.assertRaisesRegex(ValueError, "missing published"):
            review.panel(TIMER, self.panel, owner=OWNER)
        self.assertFalse(self.root.exists())
        copytree(self.source, self.root)
        with patch("robodatakit.search_traces.simulate", wraps=simulate) as execute:
            for _ in range(2):
                result = review.panel(TIMER, self.panel, owner=OWNER)
                self.assertEqual(result, (self.rows, self.receipts))
            for policy, seed in ((dict(TIMER, wait_calls=2), 29), (TIMER, 28), ("Corrected", 29)):
                with self.assertRaisesRegex(ValueError, "missing published"):
                    review.panel(policy, [(self.case, seed)], owner=OWNER)
            with patch("robodatakit.pair_world.revision", return_value="another simulator"):
                with self.assertRaisesRegex(ValueError, "missing published"):
                    review.panel(TIMER, self.panel, owner=OWNER)
            self.assertEqual(execute.call_count, 2)

    def test_windows_and_cached_rows_require_intact_evidence(self):
        copytree(self.source, self.root)
        evidence = Evidence(self.root, self.models)
        rows, receipts = evidence.panel(TIMER, self.panel, owner=OWNER)
        self.assertEqual(rows, self.rows)
        calls = list(evidence.calls(receipts))
        self.assertEqual({c["dataset"] for c in calls}, {"search"})
        self.assertEqual({c["trace_key"] for c in calls}, {r["key"] for r in receipts})
        for change in (dict(key="../escape"), dict(owner="other"), dict(seconds=0)):
            with self.assertRaises(ValueError):
                list(evidence.calls([dict(receipts[0], **change)]))
        self.trace.write_bytes(b"incomplete")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            evidence.panel(TIMER, self.panel, owner=OWNER)
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            list(evidence.calls(receipts))
        self.assertEqual(self.trace.read_bytes(), b"incomplete")

    def _replace_first_trace(self, raw):
        self.trace.write_bytes(raw)
        path = self.first / "receipt.json"
        path.write_bytes(_encode(dict(read(path), sha256=sha256(raw).hexdigest())))

    def test_matching_checksum_cannot_substitute_another_job_or_fool_replay(self):
        copytree(self.source, self.root)
        original = unpack(self.trace.read_bytes())
        other = self.root / self.receipts[1]["key"] / "trace.json.gz"
        self._replace_first_trace(other.read_bytes())
        with self.assertRaisesRegex(ValueError, "unexpected benchmark trace"):
            Evidence(self.root, self.models).panel(TIMER, self.panel, owner=OWNER)

        original["frames"][0]["teacher"] = "altered"
        self._replace_first_trace(gzip.compress(_encode(original), mtime=0))
        with self.assertRaisesRegex(ValueError, "replay differs"):
            Evidence(self.root, self.models, replay=True).panel(TIMER, self.panel, owner=OWNER)

    def test_symlinks_cannot_redirect_reads_or_writes(self):
        self.root.symlink_to(self.source, target_is_directory=True)
        with self.assertRaises(ValueError):
            Evidence(self.root, self.models)
        self.root.unlink()
        evidence = Evidence(self.root, self.models)
        self.first.symlink_to(self.source / self.first.name, target_is_directory=True)
        with self.assertRaises(ValueError):
            evidence.panel(TIMER, self.panel, owner=OWNER)
        self.first.unlink()
        copytree(self.source / self.first.name, self.first)
        self.trace.unlink()
        self.trace.symlink_to(self.source / self.first.name / self.trace.name)
        with self.assertRaises(ValueError):
            evidence.account(OWNER)
