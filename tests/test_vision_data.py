"""Real H.264 exports and synthetic clock edge cases. Tests require no remote data."""

from importlib.util import find_spec
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

if not all(find_spec(name) for name in ("torch", "av", "PIL", "pandas")):
    raise unittest.SkipTest("Video training tests require PyTorch, PyAV, Pillow and pandas")

from examples.make_replay_demo import make_replay_demo
from robodatakit.clean_tables import MAP
from robodatakit.curate_export import export_subsets
from robodatakit.vision_data import _causal_indices, _clip, load_visual

UP, SIDE = "observation.images.up", "observation.images.side"


class DualClock(unittest.TestCase):
    def test_latest_past_even_when_future_is_nearer(self):
        camera = np.array([0.0, 0.1, 0.2, 0.3])
        target = np.array([0.0, 0.099, 0.199, 0.299])
        selected, age = _causal_indices(camera, target, camera + 3, target + 3, 100)
        self.assertEqual(selected.tolist(), [0, 0, 1, 2])
        np.testing.assert_allclose(age, [0, 99, 99, 99])
        with self.assertRaisesRegex(ValueError, "stale"):
            _causal_indices(camera, target, camera, target, 98)

    def test_source_and_export_both_gate_observation(self):
        clock = np.array([0.0, 0.1, 0.2])
        delayed = np.array([0.0, 0.101, 0.2])
        for out, src in ((clock, delayed), (delayed, clock)):
            selected, _ = _causal_indices(out, clock, src, clock, 100)
            self.assertEqual(selected.tolist(), [0, 0, 2])
        # Permit float32 representation error but never borrow the preceding episode.
        _causal_indices(clock, clock.astype(np.float32).astype(float), clock, clock, 0)
        with self.assertRaisesRegex(ValueError, "no causal image"):
            _causal_indices(clock, clock, clock + 0.000002, clock, 1000)
        for stamps in ([0, 0.1, 0.1], [0, np.nan, 0.2]):
            with self.assertRaises(ValueError):
                _causal_indices(np.array(stamps), clock, clock, clock, 1000)


class VisualExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.raw = Path(tmp.name) / "raw"
        cls.out = Path(tmp.name) / "export"
        make_replay_demo(cls.raw)
        report = dict(
            schema="robodatakit.curation/1",
            train_ids=[0],
            validation_ids=[1],
            leakage=dict(passed=True),
            methods=[],
            config=dict(action_scale=[4, 4]),
            episodes=[
                dict(episode=i, group=i, origin=i, status=split, frames=20)
                for i, split in enumerate(("train", "validation"))
            ],
        )
        export_subsets(cls.raw, cls.out, report)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "copy"
        shutil.copytree(self.out, self.path)

    def test_real_views_letterbox_trajectory_and_camera_order(self):
        data, train, val, stats = load_visual(self.path, size=128, max_age_ms=0)
        self.assertEqual(data.ids, [0])
        self.assertEqual(data.val_ids, [1])
        self.assertEqual(stats["cameras"], [UP, SIDE])
        self.assertEqual(stats["train"][UP]["reused"], 0)
        self.assertEqual(stats["validation"][SIDE]["decoded"], 20)
        json.dumps(stats, allow_nan=False)
        for frames in [train, val]:
            self.assertEqual(frames.shape, (20, 2, 128, 128, 3))
            self.assertEqual(frames.dtype, np.uint8)
            self.assertFalse(frames[:, :, :28].any())
            self.assertFalse(frames[:, :, 100:].any())
            for t in (0, 9, 19):
                # The moving marker lies at x = 28+24*t, y=232 on a 512x288 image.
                pixel = frames[t, :, 28 + 58, 7 + 6 * t].astype(float)
                self.assertGreater(pixel[0, 1] - pixel[0, 0], 70)
                self.assertGreater(pixel[1, 0] - pixel[1, 1], 30)
        _, other, _, details = load_visual(self.path, cameras=[SIDE, UP], size=128)
        np.testing.assert_array_equal(train[:, ::-1], other)
        self.assertNotEqual(details["rgb_sha256"]["train"], stats["rgb_sha256"]["train"])

    def test_decode_only_inside_half_open_camera_span(self):
        file = next((self.raw / "videos" / SIDE).rglob("*.mp4"))
        # 0.5s calibration pad then two adjacent 2s episodes in one shard.
        for start in (0.5, 2.5):
            expected = start + np.arange(20) / 10
            stamps, frames = _clip(file, start, start + 2, [288, 512, 3], 32, expected)
            np.testing.assert_allclose(stamps, expected)
            self.assertEqual(frames.shape[0], 20)
        with self.assertRaisesRegex(ValueError, "missing decoded"):
            _clip(file, 2.5, 4.5, [288, 512, 3], 32, 2.5 + np.arange(21) / 10)

    def mutate(self, index, **add):
        path = self.path / "train" / MAP
        table = pq.read_table(path)
        rows = table.to_pylist()
        for column, value in add.items():
            rows[index][column] += value
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)

    def test_retiming_does_not_hide_source_future_image(self):
        self.mutate(1, **{UP + "/source_pts_s": 0.003, UP + "/skew_ms": 3.0})
        _, train, _, stats = load_visual(self.path, cameras=[UP])
        self.assertEqual(stats["train"][UP]["future_source_rows"], 1)
        self.assertEqual(stats["train"][UP]["reused"], 1)
        np.testing.assert_array_equal(train[1], train[0])
        self.assertFalse(np.array_equal(train[2], train[0]))
        with self.assertRaisesRegex(ValueError, "stale"):
            load_visual(self.path, cameras=[UP], max_age_ms=50)
        self.mutate(0, **{UP + "/source_pts_s": 0.003, UP + "/skew_ms": 3.0})
        with self.assertRaisesRegex(ValueError, "no causal"):
            load_visual(self.path, cameras=[UP])

    def test_corrupt_lineage_and_invalid_inputs(self):
        for arguments in (
            dict(size=0),
            dict(max_age_ms=-1),
            dict(cameras=[]),
            dict(cameras=[UP, UP]),
            dict(cameras=["unknown"]),
        ):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                load_visual(self.path, **arguments)
        self.mutate(1, output_pts_s=0.01)
        with self.assertRaisesRegex(ValueError, "decoded PTS"):
            load_visual(self.path)
        self.mutate(1, **{UP + "/skew_ms": 5.0})
        with self.assertRaisesRegex(ValueError, "source clock"):
            load_visual(self.path)

    def test_fine_tune_on_realigned_rgb_and_replay_with_original_prompt(self):
        from robodatakit.vision_corpus import prepare_visual
        from robodatakit.vla import load_policy, replay, train

        self.mutate(1, **{UP + "/source_pts_s": 0.003, UP + "/skew_ms": 3.0})
        corpus, adapter = self.path.parent / "observations", self.path.parent / "adapter"
        meta = prepare_visual(self.path, corpus, size=32)["meta"]
        self.assertEqual(meta["alignment"]["train"][UP]["reused"], 1)
        report = train(
            corpus,
            adapter,
            backend="reference",
            prompts={"0": "move right", "1": "move left"},
            steps=3,
            horizon=2,
            cameras=[SIDE, UP],
        )
        self.assertEqual(report["schema"]["cameras"], [SIDE, UP])
        prediction = replay(load_policy(adapter), corpus, frame=18)
        self.assertEqual(prediction["episode_id"], 1)
        self.assertEqual(prediction["instruction"], "move left")
        self.assertEqual(np.shape(prediction["chunk"]), (2, 2))
