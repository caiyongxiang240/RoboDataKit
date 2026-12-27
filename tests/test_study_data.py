"""Trace controlled study interventions to train-only source rows, without rendering or training."""

from copy import deepcopy
import unittest

import numpy as np

from robodatakit.grasp import HORIZON
from robodatakit.study_data import camera_rows, repair_spikes, treatment, validate_plan
from robodatakit.vision_corpus import Corpus


def _data():
    # Nonmonotonic IDs distinguish the lowest source ID from the first row.
    ids = [19, 5, 8, 22, 14, 77]
    xy = [(-0.03, 0), (0, 0), (0.07, 0), (0, 0.06), (0, 0.02), (0.07, 0.07)]
    meta = dict(
        kind="grasp",
        cameras=["top", "oblique"],
        size=16,
        states=["x", "y", "z", "width", "phase"],
        actions=["x", "y", "z", "width"],
        scale=[0.29, 0.29, 0.15, 0.07],
        train_ids=ids[:-1],
        validation_ids=ids[-1:],
    )
    episodes = []
    rgb = np.zeros((len(ids), HORIZON, 2, 16, 16, 3), np.uint8)
    for i, target in enumerate(xy):
        t = np.arange(HORIZON)
        u = np.zeros((HORIZON, 4), np.float32)
        u[:, :2] = target
        u[:, 3] = 0.09 - 0.02 * np.clip(t - 9, 0, 3)
        q = np.column_stack((u, t / HORIZON)).astype(np.float32)
        q[:, 0] += 0.00001 * t**2  # Interpolation should leave a small, measurable residual.
        episodes.append(dict(q=q, u=u))
        rgb[i, ..., 0] = ids[i]
        rgb[i, ..., 1] = t[:, None, None, None]
        rgb[i, :, 1, ..., 2] = 255
    images = rgb.reshape(-1, 2, 16, 16, 3)
    data = Corpus(meta, episodes[:-1], episodes[-1:], images[:-HORIZON], images[-HORIZON:])
    data.validate()
    return data


class StudyData(unittest.TestCase):
    def setUp(self):
        self.data = _data()
        self.plan = dict(
            title="paired",
            models=["act", "diffusion"],
            seeds=[101, 102],
            trials=3,
            trial_seed=1_000_000,
            budget=3,
            steps=4,
            batch_size=8,
            warmup=1,
            lag=2,
            label_shift=4,
        )
        validate_plan(self.plan, self.data)

    def arm(self, name, seed=101):
        return treatment(self.data, self.plan, seed, name)

    def test_budget_radius_and_train_only_selection(self):
        before = self.data.arrays()
        full, audit = self.arm("full")
        self.assertEqual(audit["train_ids"], [5, 8, 22])
        self.assertAlmostEqual(audit["radius_m"], 0.03)
        self.assertEqual(self.arm("full", 102)[1], audit)
        _, random = self.arm("random")
        draws = {tuple(self.arm("random", seed)[1]["train_ids"]) for seed in range(101, 107)}
        self.assertGreater(len(draws), 1)
        for variant in ("full", "random", "noisy", "unclean", "lagged", "raw"):
            data, info = self.arm(variant)
            expected = random if variant in ("random", "raw") else audit
            self.assertEqual(info["train_ids"], expected["train_ids"])
            self.assertEqual(data.meta["train_ids"], info["train_ids"])
            self.assertEqual(len(set(info["train_ids"])), 3)
            self.assertNotIn(77, info["train_ids"])
            np.testing.assert_array_equal(data.val_images, before["validation_images"])
            for k in ("q", "u"):
                np.testing.assert_array_equal(data.validation[0][k], before["validation_" + k])
        for k, value in self.data.arrays().items():
            np.testing.assert_array_equal(value, before[k])
        self.data.validation[0]["u"][:, :2] = 1.0
        self.data.val_images.fill(193)
        self.assertEqual(self.arm("full")[1], audit)
        self.assertEqual(self.arm("random")[1], random)
        self.assertEqual(len(full.images), 3 * HORIZON)

    def test_single_ablation_fingerprints_and_priority_windows(self):
        full = self.arm("full")[1]
        self.assertEqual(full["priority"], [10, 11, 12])
        for variant, changed in (
            ("unclean", "state_sha256"),
            ("lagged", "images_sha256"),
            ("noisy", "priority"),
        ):
            other = self.arm(variant)[1]
            with self.subTest(variant=variant):
                keys = ["state_sha256", "images_sha256", "action_sha256", "priority"]
                self.assertEqual([k for k in keys if full[k] != other[k]], [changed])
        self.assertEqual(self.arm("noisy")[1]["priority"], [14, 15, 16])
        raw = self.arm("raw")[1]
        random = self.arm("random")[1]
        self.assertEqual(raw["priority"], [14, 15, 16])
        self.assertEqual(raw["action_sha256"], random["action_sha256"])
        self.assertNotEqual(raw["state_sha256"], random["state_sha256"])
        self.assertNotEqual(raw["images_sha256"], random["images_sha256"])

    def test_camera_lag_never_wraps_or_changes_view_order(self):
        for lag in [1, 2, HORIZON - 1]:
            self.plan["lag"] = lag
            expected = np.maximum(np.arange(HORIZON) - lag, 0)
            np.testing.assert_array_equal(camera_rows(lag, True), np.arange(HORIZON))
            for name in ("lagged", "raw"):
                data, audit = self.arm(name)
                np.testing.assert_array_equal(audit["camera_rows"], expected)
                for i, source in enumerate(audit["train_ids"]):
                    rgb = data.images[i * HORIZON : (i + 1) * HORIZON]
                    np.testing.assert_array_equal(rgb[..., 0], source)
                    np.testing.assert_array_equal(rgb[:, 0, 0, 0, 1], expected)
                    np.testing.assert_array_equal(rgb[:, 1, 0, 0, 1], expected)
                    np.testing.assert_array_equal(rgb[:, 0, ..., 2], 0)
                    np.testing.assert_array_equal(rgb[:, 1, ..., 2], 255)

    def test_repair_uses_neighbours_and_spike_follows_source(self):
        glitches = {}
        for dirty, clean in (("unclean", "full"), ("raw", "random")):
            data, audit = self.arm(dirty)
            repaired, info = self.arm(clean)
            for i, hit in enumerate(audit["spikes"]):
                frame = hit["frame"]
                source = hit["episode"]
                self.assertEqual(hit["hits"], [frame])
                self.assertEqual(info["spikes"][i]["hits"], [frame])
                original = self.data.train[self.data.meta["train_ids"].index(source)]["q"]
                q = data.train[i]["q"]
                self.assertEqual(np.argwhere(q != original).tolist(), [[frame, 0]])
                self.assertAlmostEqual(hit["residual_m"], 0.075)
                self.assertAlmostEqual(info["spikes"][i]["residual_m"], 0.00001)
                expected = original.copy()
                expected[frame, 0] = (q[frame - 1, 0] + q[frame + 1, 0]) / 2
                np.testing.assert_array_equal(repaired.train[i]["q"], expected)
                signal = (frame, float(q[frame, 0]))
                self.assertEqual(glitches.setdefault(source, signal), signal)
        self.assertLess(len(glitches), 6)  # Two triples from five sources must overlap.

    def test_monotone_motion_is_not_a_single_sample_glitch(self):
        q = np.array([[0], [0.1], [0.2], [0.2], [0.4], [0.4], [0.3]])
        repaired, hits = repair_spikes(q)
        self.assertEqual(hits, [])
        np.testing.assert_array_equal(repaired, q)

    def test_refuse_invalid_plans_and_unpaired_data(self):
        missing = self.plan.copy()
        del missing["seeds"]
        with self.assertRaises(ValueError):
            validate_plan(missing, self.data)
        for change in (
            dict(title=" "),
            dict(extra=True),
            dict(models=[]),
            dict(models=["act", "act"]),
            dict(models=["mlp"]),
            dict(seeds=[1, 1]),
            dict(seeds=[True]),
            dict(seeds=[2**31]),
            dict(budget=5),
            dict(budget=0),
            dict(lag=HORIZON),
            dict(trial_seed=999999),
            dict(batch_size=3),
            dict(trials=False),
            dict(steps=1.5),
            dict(label_shift=9),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_plan(dict(self.plan, **change), self.data)
        validate_plan(dict(self.plan, label_shift=8), self.data)  # Last valid chunk starts at frame 20.
        for field, value in (
            ("kind", "lerobot"),
            ("validation_ids", [1_000_000]),
            ("scale", [1.0] * 4),
        ):
            data = deepcopy(self.data)
            data.meta[field] = value
            with self.assertRaises(ValueError):
                validate_plan(self.plan, data)
        with self.assertRaises(ValueError):
            self.arm("unknown")
        self.data.train[0]["u"][:, 3] = 0.08
        with self.assertRaisesRegex(ValueError, "closure"):
            validate_plan(self.plan, self.data)

    def test_reject_incomplete_commands_before_reading_jaw_width(self):
        for split, shape in (("train", (HORIZON, 3)), ("validation", (HORIZON - 1, 4))):
            data = deepcopy(self.data)
            getattr(data, split)[0]["u"] = np.zeros(shape, np.float32)
            with self.subTest(split=split), self.assertRaisesRegex(ValueError, "complete"):
                validate_plan(self.plan, data)
