"""Check decision identity and coverage from WebDataset members through loader batches."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from examples.make_batch_demo import make_batch_demo
from robodatakit.batch import run_batch
from robodatakit.stream_pack import pack_stream

if find_spec("torch"):
    import torch

    from robodatakit.stream_benchmark import _measure, benchmark_stream
    from robodatakit.streaming import _decode, _statistics, assigned_shards, make_loader


@unittest.skipUnless(
    all(find_spec(p) for p in ("torch", "webdataset", "h5py", "pandas", "av", "PIL")),
    "Requires PyTorch, WebDataset and conversion dependencies",
)
class DecisionLoading(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.stream = cls.root / "train"
        plan = make_batch_demo(cls.root / "input", count=4, frames=6)
        run_batch(plan, cls.root / "collection")
        cls.manifest = pack_stream(cls.root / "collection", cls.stream, shard_size=5, images=True)

    def test_normalization_and_reset_at_episode_boundary(self):
        b = next(iter(make_loader(self.stream, shuffle=0, batch_size=24)))
        self.assertEqual(tuple(b["rgb"].shape), (24, 2, 3, 48, 64))
        self.assertEqual(b["rgb"].dtype, torch.uint8)
        self.assertEqual(b["index"].tolist(), list(range(24)))
        self.assertEqual([m["step"] for m in b["metadata"]], list(range(6)) * 4)
        self.assertEqual(b["valid"].sum(1).tolist(), [4, 4, 4, 3, 2, 1] * 4)
        self.assertEqual(torch.count_nonzero(b["action"][~b["valid"]]), 0)
        torch.testing.assert_close(b["state"][::6, 0], b["state"][::6, 1])
        for x in [b["state"][:, -1], b["action"][:, 0]]:
            torch.testing.assert_close(x.mean(0), torch.zeros(2))
            torch.testing.assert_close(x.std(0, unbiased=False), torch.ones(2))
        self.assertEqual(sum(m.get("access") == "local" for m in b["metadata"]), 5)

    def test_assignment_across_more_consumers_than_shards(self):
        for ranks, workers in ((1, 1), (2, 3), (9, 4)):
            for epoch in range(4):
                groups = [
                    assigned_shards(
                        range(5),
                        rank=r,
                        world_size=ranks,
                        worker=w,
                        workers=workers,
                        seed=12,
                        epoch=epoch,
                        shuffle=3,
                    )
                    for r in range(ranks)
                    for w in range(workers)
                ]
                self.assertEqual(sorted(i for group in groups for i in group), list(range(5)))

    def test_spawned_workers_preserve_tails_and_reproduce_a_fixed_epoch(self):
        def indices(rank, depth=2):
            loader = make_loader(
                self.stream,
                rank=rank,
                world_size=2,
                workers=2,
                seed=19,
                shuffle=3,
                prefetch=depth,
                batch_size=4,
            )
            self.assertEqual(loader.prefetch_factor, depth)
            return [i for b in loader for i in b["index"].tolist()]

        a, b = indices(0), indices(1)
        self.assertEqual(a, indices(0, depth=1))
        self.assertEqual(sorted(a + b), list(range(24)))
        self.assertTrue(set(a).isdisjoint(b))

    def test_shard_only_shuffle_and_epoch_mixing(self):
        def indices(epoch, size):
            loader = make_loader(self.stream, epoch=epoch, seed=20, shuffle=size)
            self.assertIsNone(loader.prefetch_factor)
            return [i for b in loader for i in b["index"].tolist()]

        ordered = indices(0, 1)
        for i in range(0, 24, 5):
            start = ordered.index(i)
            self.assertEqual(ordered[start : start + min(5, 24 - i)], list(range(i, min(i + 5, 24))))
        mixed = indices(0, 7)
        self.assertNotEqual(ordered, mixed)
        self.assertNotEqual(mixed, indices(1, 7))
        self.assertEqual(sorted(mixed), list(range(24)))
        self.assertEqual(indices(0, 0), list(range(24)))

    def test_reject_invalid_windows_and_clock_evidence(self):
        from webdataset.tariterators import group_by_keys, tar_file_expander
        from robodatakit.stream_pack import _npy

        path = self.stream / "shards" / (self.manifest["shards"][0]["sha256"] + ".tar")
        with path.open("rb") as f:
            items = list(group_by_keys(tar_file_expander([dict(url=path.name, stream=f)])))
        sample = items[0]
        meta = json.loads(sample["json"])
        for bad in (
            {"__key__": "000000000009"},
            {"state.npy": sample["action.npy"]},
            {"action.npy": sample["action.npy"] + b"trailing"},
            {"valid.npy": _npy(torch.tensor([True, False, True, False]).numpy())},
            {"valid.npy": _npy(torch.tensor([True, False, False, False]).numpy())},
            {"json": json.dumps(dict(meta, state_time=meta["time"] + 0.01))},
            {"json": json.dumps(dict(meta, camera_times=[]))},
        ):
            with self.assertRaises(ValueError):
                _decode({**sample, **bad}, 0, self.manifest["schema"], _statistics(self.manifest))

    def test_options_and_manifest_must_match(self):
        for bad in (
            dict(rank=1),
            dict(workers=-1),
            dict(batch_size=0),
            dict(prefetch=0),
            dict(cache_bytes=30),
            dict(cache="s3://remote/cache", cache_bytes=30),
            dict(shuffle=-1),
            dict(stream_id="b" * 64),
        ):
            with self.assertRaises(ValueError):
                make_loader(self.stream, **bad)
        with self.assertRaisesRegex(ValueError, "scale"):
            _statistics(dict(self.manifest, stats=dict(self.manifest["stats"], q_std=[0, 1])))

    def test_local_benchmark_checks_coverage_before_comparing_settings(self):
        report = self.root / "measure" / "loader.json"
        data = benchmark_stream(self.stream, report, workers=1, batch_size=8, repeats=1, warmup=0)
        self.assertEqual(json.loads(report.read_text()), data)
        self.assertEqual(len(data["medians"]), 3)
        self.assertEqual([r["prefetch"] for r in data["runs"]], [0, 1, 2])
        for row in data["runs"]:
            self.assertEqual((row["samples"], row["valid_actions"]), (24, 72))
            self.assertEqual(row["shard_access"], {"local": 5})
            self.assertGreater(row["samples_per_second"], 0)
            self.assertGreater(row["first_batch_ms"], 0)
            self.assertIsNotNone(row["next_p95_ms"])
        with self.assertRaises(FileExistsError):
            benchmark_stream(self.stream, report)
        fake = next(iter(make_loader(self.stream, shuffle=0)))
        fake["index"][1] = 0
        for batches in ([], [fake]):
            with patch("robodatakit.stream_benchmark.make_loader", return_value=batches):
                with self.assertRaises(ValueError):
                    _measure(self.stream, self.manifest, {})
