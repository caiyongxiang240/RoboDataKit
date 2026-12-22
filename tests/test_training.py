"""Temporal boundaries, sampling, split checks and exact CPU restarts."""

from importlib.util import find_spec
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HAS_TORCH = find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from robodatakit.training_data import fit_stats, load_data, subset, Windows, SequenceReplay
    from robodatakit.training_eval import offline_metrics, validate_rollout
    from robodatakit.training import load_policy, train_run, evaluate_checkpoint, benchmark, settings


def episode(arr):
    x = np.array(arr, dtype=np.float64).reshape(-1, 1)
    return dict(q=x, u=x.copy())


@unittest.skipUnless(HAS_TORCH, "requires train extra")
class Sampling(unittest.TestCase):
    def test_left_padding_actions_mask_and_resets(self):
        episodes = [episode([1, 2]), episode([99, 98, 97])]
        stats = fit_stats(episodes)
        w = Windows(episodes, stats, 3, 4)
        idx = torch.tensor([0, 1, 2, 4])
        x, y, m = w.batch(idx)
        raw_x = (x * stats["q_std"] + stats["q_mean"]).round().squeeze(-1)
        self.assertEqual(raw_x.tolist(), [[1, 1, 1], [1, 1, 2], [99, 99, 99], [99, 98, 97]])
        self.assertEqual(m.sum(1).tolist(), [2, 1, 3, 1])
        self.assertEqual(int(torch.count_nonzero(y[~m])), 0)
        commands = (y * stats["u_std"] + stats["u_mean"]).round()
        self.assertEqual(commands[m].flatten().tolist(), [1, 2, 2, 99, 98, 97, 97])
        self.assertEqual(w.indices(idx)[1][1].tolist(), [1, 1, 1, 1])
        with self.assertRaises(ValueError):
            w.batch(torch.tensor([-1]))

    def test_norm_uses_real_frames_and_handles_constant_channels(self):
        stats = fit_stats([episode([1, 1]), episode([4])])
        self.assertEqual(stats["q_mean"].item(), 2)
        self.assertAlmostEqual(stats["u_std"].item(), 2**0.5, places=6)
        const = fit_stats([episode([4, 4])])
        self.assertEqual(const["u_std"].item(), 1)
        held = Windows([episode([30, 30])], const, 1, 1)
        self.assertEqual(held.q[0].item(), 26)

    def test_sampler_restores_rng_order_cursor_and_balances_episodes(self):
        eps = [episode([1]), episode(range(9))]
        w = Windows(eps, fit_stats(eps), 2, 2)
        for mode in ["episode", "frame", "shuffle"]:
            s = SequenceReplay(w, mode, 17)
            first = s.draw(23)
            other = SequenceReplay(w, mode, 98)
            other.load_state_dict(s.state_dict())
            self.assertTrue(torch.equal(s.draw(33), other.draw(33)))
            if mode == "shuffle":
                self.assertEqual(sorted(first[10:20].tolist()), list(range(10)))
            else:
                freq = float((s.draw(10000) == 0).float().mean())
                self.assertAlmostEqual(freq, 0.5 if mode == "episode" else 0.1, delta=0.025)

    def test_chunk_denominator_and_eval_rng(self):
        eps = [episode([1, 3])]
        stats = fit_stats([episode([0])])
        w = Windows(eps, stats, 1, 3)

        class Zero(torch.nn.Module):
            def predict(self, x):
                torch.randn(7)
                return torch.zeros(len(x), 3, 1)

        model = Zero().train()
        before = torch.random.get_rng_state()
        result = offline_metrics(model, w, stats, [2])
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertTrue(model.training)
        self.assertEqual(result["valid_by_offset"], [2, 1, 0])
        self.assertEqual(result["nmae_by_offset"], [1, 1.5, None])
        self.assertEqual(result["mae"], 2)
        self.assertAlmostEqual(result["chunk_nmae"], 7 / 6)

    def test_invalid_options_fail_early(self):
        for bad in [
            dict(seed=True),
            dict(lr=float("nan")),
            dict(rollout="true"),
            dict(model="new"),
            dict(unknown=1),
            dict(history=0),
            dict(width=6),
            dict(grad_clip=0),
            dict(steps=-1),
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                settings(bad)


@unittest.skipUnless(
    HAS_TORCH and find_spec("sklearn") and find_spec("pandas"), "requires train and curate"
)
class Training(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from examples.make_reach_demo import make_demo

        cls.tmp = TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.path = Path(cls.tmp.name)
        make_demo(cls.path / "fixture")
        cls.root = cls.path / "fixture/subsets"

    def test_subset_nested_and_validation_not_selectable(self):
        d = load_data(self.root)
        for method in ("random", "hybrid", "kcenter"):
            a, _ = subset(d, settings(dict(method=method, budget=8)))
            b, _ = subset(d, settings(dict(method=method, budget=16, seed=0)))
            self.assertTrue(set(a) < set(b))
            self.assertTrue(set(b).isdisjoint(d.val_ids))
        d.orders["hybrid"][0] = d.val_ids[0]
        for cfg in [dict(method="hybrid", budget=4), dict(budget=8), dict(budget=1000)]:
            with self.assertRaises(ValueError):
                subset(d, settings(cfg))
        d.schema["state"]["names"][0] = "gripper"
        with self.assertRaisesRegex(ValueError, "point-reach"):
            validate_rollout(d, settings(dict(rollout=True)))

    def test_identical_stream_or_wrong_robot_after_export_rejected(self):
        dst = self.path / "bad"
        shutil.copytree(self.root, dst)
        info = dst / "validation/meta/info.json"
        original = info.read_text()
        info.write_text(json.dumps(dict(json.loads(original), robot_type="other")))
        with self.assertRaisesRegex(ValueError, "schemas differ"):
            load_data(dst)
        info.write_text(original)

        def shard(split):
            return next((dst / split / "data").rglob("*.parquet"))

        train = pq.read_table(shard("train"))
        val = pq.read_table(shard("validation"))
        for col in ("observation.state", "action"):
            values = pa.concat_arrays([train[col].combine_chunks()[:32], val[col].combine_chunks()[32:]])
            val = val.set_column(val.schema.get_field_index(col), col, values)
        pq.write_table(val, shard("validation"))
        with self.assertRaisesRegex(ValueError, "identical numeric"):
            load_data(dst)

    def test_interruption_reproduces_diffusion_parameters_replay_and_metrics(self):
        cfg = dict(
            model="diffusion",
            replay="shuffle",
            history=2,
            horizon=3,
            diffusion_steps=3,
            seed=6,
            steps=7,
            log_every=3,
            method="random",
            budget=2,
            batch_size=17,
            width=12,
        )
        before = torch.random.get_rng_state()
        full = train_run(self.root, self.path / "full", cfg)["runs"][0]
        train_run(self.root, self.path / "partial", dict(cfg, steps=4))
        path = self.path / "partial/latest.pt"
        resumed = train_run(self.root, self.path / "resume", dict(steps=7), resume=path)["runs"][0]
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertEqual(full["metrics"], resumed["metrics"])
        self.assertEqual(full["trace"], resumed["trace"])
        self.assertEqual([r["step"] for r in resumed["trace"]], [1, 3, 6, 7])
        left, right = (
            torch.load(self.path / tag / "latest.pt", map_location="cpu", weights_only=True)
            for tag in ("full", "resume")
        )
        for name in left["model"]:
            self.assertTrue(torch.equal(left["model"][name], right["model"][name]))
        self.assertTrue(torch.equal(left["rng"], right["rng"]))
        self.assertEqual(left["replay"]["cursor"], right["replay"]["cursor"])
        for k in ["rng", "order"]:
            self.assertTrue(torch.equal(left["replay"][k], right["replay"][k]))
        for bad in (dict(seed=9, steps=11), dict(steps=4)):
            with self.assertRaisesRegex(ValueError, "resume only"):
                train_run(self.root, self.path / "fail", bad, resume=path)
        dst = self.path / "mutated"
        shutil.copytree(self.root, dst)
        file = next((dst / "validation/data").rglob("*.parquet"))
        tab = pq.read_table(file)
        col = tab["action"].to_pylist()
        col[0][0] += 0.1
        tab = tab.set_column(
            tab.schema.get_field_index("action"), "action", pa.array(col, type=tab["action"].type)
        )
        pq.write_table(tab, file)
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            evaluate_checkpoint(dst, self.path / "fail", path)

    def test_policy_chunk_first_action_and_private_rng(self):
        cfg = dict(model="diffusion", steps=1, batch_size=4, diffusion_steps=2)
        train_run(self.root, self.path / "predict", cfg)
        rng = torch.random.get_rng_state()
        policy = load_policy(self.root, self.path / "predict/latest.pt")
        x = np.zeros((3, 4, 6), np.float32)
        chunk = policy.predict_chunk(x)
        self.assertEqual(chunk.shape, (3, 6, 2))
        self.assertFalse(np.array_equal(chunk[:, 0], policy(x)))
        policy.reset()
        np.testing.assert_array_equal(chunk[:, 0], policy(x))
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        with self.assertRaises(ValueError):
            policy(x[:, :2])

    def test_paired_benchmark_checkpoint_and_offline_html(self):
        cfg = dict(
            cases=[dict(model="mlp"), dict(model="act")],
            seeds=[42, 43],
            title="</script><bad>",
            common=dict(steps=2, rollout=True, trials=4, batch_size=8),
        )
        dest = self.path / "bench"
        result = benchmark(self.root, dest, cfg)
        self.assertEqual(len(result["summary"]), 2)
        self.assertEqual(len(result["runs"]), 4)
        self.assertNotIn(cfg["title"], (dest / "report.html").read_text())
        self.assertNotIn("___TRAINING_JSON___", (dest / "report.html").read_text())
        self.assertEqual(result, json.loads((dest / "report.json").read_text()))
        initial = result["runs"][2]
        verified = evaluate_checkpoint(
            self.root, self.path / "recheck", dest / initial["name"] / "latest.pt"
        )["runs"][0]
        self.assertEqual(initial["metrics"], verified["metrics"])
        self.assertEqual(initial["rollout"], verified["rollout"])
        self.assertFalse((self.path / "recheck/latest.pt").exists())
        with self.assertRaises(FileExistsError):
            benchmark(self.root, dest, cfg)
        with self.assertRaisesRegex(ValueError, "outside"):
            train_run(self.root, self.root / "blocked", dict(steps=2))
        cfg["cases"][0]["trials"] = 5
        with self.assertRaisesRegex(ValueError, "paired"):
            benchmark(self.root, self.path / "fail", cfg)
