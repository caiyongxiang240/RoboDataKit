"""Verify published bytes, crash recovery, invalidation and bounded retries."""

import contextlib
import errno
from importlib.util import find_spec
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from examples.make_batch_demo import make_batch_demo
from robodatakit import batch, batch_store
from robodatakit.cli import main
from robodatakit.conversion import verify_conversion


def save(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


class BatchPlan(unittest.TestCase):
    def test_boundaries_and_invalid_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            plan = base / "input" / "collection.json"
            plan.parent.mkdir()
            store = base / "store"
            row = dict(id="left", source="a.h5")
            obj = dict(to="lerobot", recordings=[row])
            for bad in [
                dict(obj, recordings=[]),
                dict(obj, recordings=[row, row]),
                dict(obj, recordings=[dict(row, source="../a.h5")]),
                dict(obj, recordings=[dict(row, mapping=str(base / "external.json"))]),
                dict(obj, alignment="future"),
                dict(obj, to="other"),
                dict(obj, max_skew_ms=-1),
                dict(obj, unknown=True),
            ]:
                save(plan, bad)
                with self.assertRaises(ValueError):
                    batch.run_batch(plan, store)
            save(plan, obj)
            for bad in [
                dict(workers=0),
                dict(shard_size=-1),
                dict(retries=21),
                dict(backoff=float("nan")),
                dict(max_shards=False),
            ]:
                with self.assertRaises(ValueError):
                    batch.run_batch(plan, store, **bad)
            with self.assertRaises(ValueError):
                batch.run_batch(plan, plan.parent / "output")
            self.assertFalse(store.exists())
            (plan.parent / "a.h5").symlink_to(base / "target")
            with self.assertRaisesRegex(ValueError, "symbolic"):
                batch.run_batch(plan, store)

    def test_lock_and_content_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with batch_store.writer(root):
                with self.assertRaisesRegex(ValueError, "another writer"):
                    with batch_store.writer(root):
                        self.fail()
            (root / "one").write_bytes(b"abc")
            old = batch_store.fingerprint(root)
            (root / "one").rename(root / "two")
            self.assertNotEqual(old, batch_store.fingerprint(root))
            (root / "link").symlink_to(root / "two")
            with self.assertRaisesRegex(ValueError, "symbolic"):
                batch_store.fingerprint(root)
            with self.assertRaises(ValueError):
                batch_store.load_version(root, "../invalid")


@unittest.skipUnless(all(find_spec(x) for x in ("h5py", "av", "PIL", "pandas")), "install convert")
class BatchConversion(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = make_batch_demo(self.root / "input", count=3, frames=6)
        self.spec = json.loads(self.plan.read_text())
        self.store = self.root / "store"

    def run_plan(self, **kwargs):
        return batch.run_batch(self.plan, self.store, **kwargs)

    def modify(self, i=0):
        p = self.plan.parent / self.spec["recordings"][i]["mapping"]
        obj = json.loads(p.read_text())
        save(p, dict(obj, task="Reach the target"))

    def test_partial_restart_with_new_shards_and_pin(self):
        a = self.run_plan(shard_size=1, max_shards=1)
        self.assertEqual(a["status"], "paused")
        self.assertFalse((self.store / "CURRENT").exists())
        b = self.run_plan(shard_size=2, workers=2)
        self.assertEqual(b["metrics"]["cache_hits"], 1)
        self.assertEqual(b["metrics"]["frames"], 18)
        self.assertEqual([j["shard"] for j in b["jobs"]], [0, 0, 1])
        save(self.plan, dict(self.spec, recordings=self.spec["recordings"][::-1]))
        c = self.run_plan()
        self.assertEqual(b["version"], c["version"])
        self.assertEqual(c["metrics"]["cache_hits"], 3)
        pinned = batch_store.load_version(self.store, b["version"], verify=True)
        self.assertEqual(
            [r["id"] for r in pinned["recordings"]], sorted(r["id"] for r in self.spec["recordings"])
        )
        self.assertEqual([r["images"] for r in pinned["recordings"]], [12] * 3)
        row = pinned["recordings"][0]
        export = batch_store.payload(self.store, row["artifact"]["sha256"], "lerobot")
        self.assertTrue(
            verify_conversion(
                self.plan.parent / row["source"], export, mapping=self.plan.parent / row["mapping"]
            )["verified"]
        )
        # The reverse direction reads a whole dataset directory, including the video streams.
        reverse = self.store / "reverse.json"
        save(
            reverse,
            dict(to="hdf5", recordings=[dict(id="one", source=str(export.relative_to(self.store)))]),
        )
        rev = batch.run_batch(reverse, self.root / "other")
        self.assertEqual(rev["status"], "published")
        out = batch_store.payload(
            self.root / "other", rev["jobs"][0]["record"]["artifact"]["sha256"], "hdf5"
        )
        self.assertTrue(verify_conversion(export, out)["verified"])

    def test_failure_keeps_last_publication_and_successful_siblings(self):
        original = self.run_plan()
        missing = self.plan.parent / self.spec["recordings"][1]["source"]
        moved = missing.rename(missing.with_suffix(".away"))
        self.modify()
        failed = self.run_plan(retries=3)
        self.assertEqual((failed["status"], failed["version"]), ("failed", None))
        self.assertEqual(failed["metrics"]["failed"], 1)
        self.assertEqual(failed["jobs"][1]["attempts"], 1)
        self.assertEqual(batch_store.load_version(self.store)["version"], original["version"])
        moved.rename(missing)
        after = self.run_plan()
        self.assertEqual(after["metrics"]["cache_hits"], 3)
        diff = batch_store.diff_versions(self.store, original["version"], after["version"])
        self.assertEqual(diff["changed"], ["arm-000000"])
        self.assertFalse(diff["recipe_changed"])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["batch-select", str(self.store), original["version"]]), 0)
            self.assertEqual(main(["batch-verify", str(self.store)]), 0)
            self.assertEqual(
                main(["batch-diff", str(self.store), original["version"], after["version"]]), 0
            )
        self.assertEqual(batch_store.load_version(self.store)["version"], original["version"])
        self.assertEqual(
            batch_store.load_version(self.store, after["version"], verify=True)["version"],
            after["version"],
        )

    def test_retry_schedule_and_exhaustion(self):
        original = batch.convert
        attempts = []

        def intermittent(*args, **kwargs):
            attempts.append(args[0])
            if len(attempts) < 3:
                raise OSError(errno.EBUSY, "busy")
            return original(*args, **kwargs)

        with (
            patch.object(batch, "sleep") as delay,
            patch.object(batch, "convert", side_effect=intermittent),
        ):
            result = self.run_plan(retries=2, backoff=0.125)
        self.assertEqual(result["status"], "published")
        self.assertEqual(result["metrics"]["retries"], 2)
        self.assertEqual([x.args[0] for x in delay.call_args_list], [0.125, 0.25])
        self.modify()
        with patch.object(batch, "convert", side_effect=TimeoutError("busy")):
            result = self.run_plan(retries=2, backoff=0)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["jobs"][0]["attempts"], 3)
        self.assertEqual(result["metrics"]["cache_hits"], 2)

    def test_corrupt_cache_and_artifact_are_never_trusted(self):
        original = self.run_plan()
        row = original["jobs"][0]["record"]
        receipt = self.store / "cache" / (row["key"] + ".json")
        receipt.write_text("incomplete")
        self.assertEqual(self.run_plan()["metrics"]["cache_hits"], 2)
        dest = batch_store.payload(self.store, row["artifact"]["sha256"], "lerobot")
        (dest / "meta/info.json").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "artifact mismatch"):
            batch_store.load_version(self.store, verify=True)
        repaired = self.run_plan()
        self.assertEqual(repaired["metrics"]["cache_hits"], 2)
        batch_store.load_version(self.store, verify=True)
        manifest = self.store / "versions" / (repaired["version"] + ".json")
        save(manifest, {})
        with self.assertRaisesRegex(ValueError, "manifest"):
            batch_store.select_version(self.store, repaired["version"])

    def test_content_changes_recipe_and_set_membership(self):
        import h5py

        first = self.run_plan()
        with h5py.File(self.plan.parent / "arm-000001.h5", "r+") as f:
            f["u"][0, 0] += 0.01
        changed = self.run_plan()
        self.assertEqual([j["cache_hit"] for j in changed["jobs"]], [True, False, True])
        self.assertNotEqual(first["version"], changed["version"])
        save(self.plan, dict(self.spec, alignment="nearest"))
        new = self.run_plan()
        self.assertEqual(new["metrics"]["cache_hits"], 0)
        self.assertTrue(
            batch_store.diff_versions(self.store, first["version"], new["version"])["recipe_changed"]
        )
        rows = self.spec["recordings"]
        save(self.plan, dict(self.spec, recordings=[*rows[1:], dict(rows[0], id="arm-new")]))
        final = self.run_plan()
        delta = batch_store.diff_versions(self.store, changed["version"], final["version"])
        self.assertEqual(delta["added"], ["arm-new"])
        self.assertEqual(delta["removed"], ["arm-000000"])
        self.assertEqual(delta["unchanged"], 2)

    def test_mutation_during_verification_blocks_publication(self):
        original = batch.convert

        def mutate(*args, **kwargs):
            out = original(*args, **kwargs)
            if args[0].name.endswith("2.h5"):
                self.modify()
            return out

        with patch.object(batch, "convert", side_effect=mutate):
            with self.assertRaisesRegex(ValueError, "changed before publication"):
                self.run_plan()
        self.assertFalse((self.store / "CURRENT").exists())
        self.assertEqual(self.run_plan()["metrics"]["cache_hits"], 2)

    def test_source_extension_affects_dispatch(self):
        self.run_plan()
        row = self.spec["recordings"][0]
        shutil.copyfile(self.plan.parent / row["source"], self.plan.parent / "same.db3")
        row["source"] = "same.db3"
        save(self.plan, self.spec)
        with patch.object(batch, "convert", side_effect=ValueError("new format")):
            failed = self.run_plan()
        self.assertEqual(failed["metrics"]["failed"], 1)
        self.assertEqual(failed["metrics"]["cache_hits"], 2)
