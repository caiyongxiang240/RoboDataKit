"""Verify masked window objectives, portable checkpoints and uneven distributed epochs."""

from datetime import timedelta
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from examples.make_batch_demo import make_batch_demo
from robodatakit.batch import run_batch
from robodatakit.stream_pack import pack_stream

if find_spec("torch"):
    import torch
    from torch import distributed as dist

    from robodatakit.stream_train import StreamPolicy, train_stream
    from robodatakit.streaming import make_loader

# Local batch sizes cover an uneven tail, unequal active ranks and a rank with no shards.
CASES = (("stream", 2, [3, 2]), ("stream", 4, [3, 2]), ("single-shard", 2, [5, 0]))


def _cpu_worker(rank, root):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=(root / "rendezvous").as_uri(),
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=60),
    )
    try:
        for name, size, _ in CASES:
            report = train_stream(
                root / name, root / f"ddp-{name}-{size}", batch_size=size, shuffle=0, device="cpu"
            )
            if (rank == 0) != (report is not None):
                raise AssertionError("only rank zero should publish a report")
        options = dict(batch_size=2, shuffle=0, device="cpu", epochs=2)
        train_stream(root / "stream", root / "ddp-full", **options)
        train_stream(
            root / "stream",
            root / "ddp-resumed",
            resume=root / "ddp-stream-2" / "latest.pt",
            **options,
        )
        # A rank-local output error must reach the other process before its next DDP operation.
        with unittest.TestCase().assertRaises(FileExistsError if rank == 0 else RuntimeError):
            train_stream(root / "stream", root / "ddp-stream-2", device="cpu")
        with unittest.TestCase().assertRaisesRegex(ValueError, "ranks disagree"):
            train_stream(root / "stream", root / "mismatch", seed=rank, device="cpu")
    finally:
        dist.destroy_process_group()


def _read(folder):
    return torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)


@unittest.skipUnless(
    all(find_spec(p) for p in ("torch", "webdataset", "h5py", "pandas", "av", "PIL")),
    "Requires PyTorch, WebDataset and conversion dependencies",
)
class StreamTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        plan = make_batch_demo(cls.root / "input", count=1, frames=5)
        store = cls.root / "store"
        run_batch(plan, store)
        cls.stream = cls.root / "stream"
        cls.manifest = pack_stream(store, cls.stream, shard_size=2, horizon=3)
        pack_stream(store, cls.root / "single-shard", horizon=3)
        cls.views = cls.root / "views"
        pack_stream(store, cls.views, images=True, horizon=3)

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.default_generator.manual_seed(71)

    def test_short_and_full_windows_receive_equal_weight(self):
        batch = next(iter(make_loader(self.stream, shuffle=0)))
        policy = StreamPolicy(self.manifest["schema"], "mlp")
        batch["action"][~batch["valid"]] = float("nan")
        expected = sum(
            policy.head.loss(q[None], u[None], mask[None])
            for q, u, mask in zip(batch["state"], batch["action"], batch["valid"])
        )
        torch.testing.assert_close(policy(batch), expected)
        policy(None).backward()
        for p in policy.parameters():
            self.assertEqual(torch.count_nonzero(p.grad), 0)

    def test_visual_act_checkpoint_predicts_with_two_cameras(self):
        folder = self.root / "visual"
        report = train_stream(self.views, folder, model="act", device="cpu")
        saved = _read(folder)
        self.assertEqual(report, json.loads((folder / "report.json").read_text()))
        self.assertEqual(len(saved["schema"]["cameras"]), 2)
        policy = StreamPolicy(saved["schema"], saved["config"]["model"])
        policy.load_state_dict(saved["model"])
        batch = next(iter(make_loader(self.views)))
        prediction = policy.predict(batch["state"], batch["rgb"])
        self.assertEqual(prediction.shape, batch["action"].shape)
        self.assertTrue(torch.isfinite(prediction).all())
        prediction.sum().backward()
        self.assertGreater(torch.count_nonzero(policy.encoder[0].weight.grad), 0)

    def test_resuming_diffusion_matches_continuous_training(self):
        full, first, resumed = (self.root / x for x in ("full", "first", "resumed"))
        args = dict(model="diffusion", batch_size=2, device="cpu", seed=8)
        rng = torch.get_rng_state()
        train_stream(self.stream, full, epochs=2, **args)
        train_stream(self.stream, first, **args)
        checkpoint = first / "latest.pt"
        result = train_stream(self.stream, resumed, resume=checkpoint, epochs=2, **args)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual((result["epochs"], result["steps"]), (2, 6))
        self.assertEqual(result["stream_id"], self.manifest["id"])
        self.assertEqual(result["stats"], self.manifest["stats"])
        expected, actual = _read(full), _read(resumed)
        for key in ("model", "optimizer"):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        for bad in (dict(args, seed=7), dict(args, batch_size=3), dict(args, model="mlp")):
            with self.assertRaisesRegex(ValueError, "configuration"):
                train_stream(self.stream, self.root / "bad", epochs=2, resume=checkpoint, **bad)
        with self.assertRaisesRegex(ValueError, "configuration"):
            train_stream(self.views, self.root / "bad", epochs=2, resume=checkpoint, **args)
        with self.assertRaisesRegex(ValueError, "higher"):
            train_stream(self.stream, self.root / "bad", resume=checkpoint, **args)
        self.assertFalse((self.root / "bad").exists())

    def test_reject_invalid_configuration(self):
        for options in (dict(device="gpu"), dict(epochs=0), dict(seed=-1), dict(lr=float("nan"))):
            with self.assertRaises(ValueError):
                train_stream(self.stream, self.root / "bad", **options)
        with self.assertRaisesRegex(ValueError, "outside"):
            train_stream(self.stream, self.stream / "run")
        with self.assertRaisesRegex(ValueError, "local"):
            train_stream(self.stream, "s3://bucket/run")

    @unittest.skipUnless(find_spec("torch") and dist.is_gloo_available(), "Requires Gloo")
    def test_two_ranks_match_global_batches_including_empty_rank(self):
        torch.multiprocessing.spawn(_cpu_worker, args=(self.root,), nprocs=2)
        resumed, full = _read(self.root / "ddp-resumed"), _read(self.root / "ddp-full")
        for key in ("model", "optimizer"):
            torch.testing.assert_close(resumed[key], full[key], rtol=0, atol=0)
        for name, size, counts in CASES:
            folder = self.root / f"reference-{name}-{size}"
            batch_size = size * sum(n > 0 for n in counts)
            reference = train_stream(
                self.root / name, folder, batch_size=batch_size, shuffle=0, device="cpu"
            )
            saved = _read(self.root / f"ddp-{name}-{size}")
            epoch = saved["history"][0]
            self.assertEqual((saved["backend"], saved["world_size"]), ("gloo", 2))
            self.assertEqual(epoch["samples_per_rank"], counts)
            self.assertEqual([v is None for v in epoch["loss_per_rank"]], [n == 0 for n in counts])
            self.assertEqual(epoch["samples"], sum(counts))
            self.assertEqual(epoch["steps"], reference["steps"])
            self.assertGreater(epoch["samples_per_second"], 0)
            self.assertAlmostEqual(epoch["loss"], reference["history"][0]["loss"], places=5)
            torch.testing.assert_close(saved["model"], _read(folder)["model"], atol=1e-5, rtol=1e-5)
