"""Quality measurement, using synthetic PTS sequences and real shifted MP4 shards."""

from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq

if find_spec("av") is None or find_spec("PIL") is None:
    raise unittest.SkipTest("Video diagnostics require PyAV, test fixture requires Pillow")

import av
from examples.make_replay_demo import make_replay_demo, CAMERAS
from robodatakit.quality_video import inspect_camera

KEY = "observation.images.up"
CONFIG = dict(
    width=160,
    dark=8,
    bright=247,
    clipped_fraction=0.95,
    min_laplacian=12.0,
    freeze_mad=0.3,
    freeze_seconds=0.5,
)


class QualityVideo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name) / "input"
        make_replay_demo(cls.root)
        cls.info = json.loads((cls.root / "meta/info.json").read_text())
        cls.meta = pq.read_table(cls.root / "meta/episodes/chunk-000/file-000.parquet").to_pylist()

    def fake(self, levels, times=None):
        def generate(path, start, stop):
            for i, level in enumerate(levels):
                pixels = np.broadcast_to(level, (8, 8)).astype(np.uint8)
                yield i / 10, av.VideoFrame.from_ndarray(pixels, format="gray")

        feature = {**self.info["features"][KEY], "shape": [8, 8, 3]}
        info = {**self.info, "features": {KEY: feature}}
        if times is None:
            times = [i / 10 for i in range(len(levels))]
        with patch("robodatakit.quality_video._frames", generate):
            return inspect_camera(self.root, KEY, info, self.meta[0], times, dict(CONFIG, width=8))

    def test_shifted_cameras_and_small_float32_clock_noise(self):
        times = (np.arange(20, dtype=np.float32) / 10).tolist()
        for key in CAMERAS:
            r = inspect_camera(self.root, key, self.info, self.meta[1], times, CONFIG)
            self.assertEqual(r["camera"], key)
            self.assertEqual((r["expected"], r["matched"], r["missing"]), (20, 20, 0))
            self.assertEqual((r["p95_ms"], r["p95_half_frames"]), (0.0, 0.0))
            self.assertGreater(r["laplacian_median"], 12)
            self.assertEqual((r["exposure_bad"], r["blur_bad"], r["freeze_bad"]), (0, 0, 0))
            self.assertEqual(r["freeze_windows"], 19)
            json.dumps(r, allow_nan=False)

    def test_one_to_one_no_borrowing_or_invalid_times(self):
        for key in CAMERAS:
            times = [0, 0.04, None, 0.1, 0.1, 0.2, 0.36, 1.99, 2.0, float("nan")]
            r = inspect_camera(self.root, key, self.info, self.meta[0], times, CONFIG)
            self.assertEqual((r["matched"], r["missing"]), (4, 6))
            self.assertEqual(r["examples"]["missing"], [1, 2, 4, 7, 8])
            self.assertAlmostEqual(r["p95_ms"], 34.0)  # percentile of 0, 0, 0 and 40
            self.assertAlmostEqual(r["p95_half_frames"], 0.68)
            self.assertEqual(r["freeze_windows"], 0)

    def test_clipping_union_and_signed_laplacian(self):
        checker = np.indices((8, 8)).sum(axis=0) % 2
        r = self.fake([0, 255, 100, 40 + 120 * checker, 255 * checker])
        self.assertEqual(r["exposure_bad"], 3)
        self.assertEqual(r["examples"]["exposure"], [0, 1, 4])
        self.assertEqual(r["examples"]["blur"], [0, 1, 2])
        self.assertEqual(r["blur_bad"], 3)
        self.assertEqual(self.fake([40 + 120 * checker])["laplacian_median"], 480.0**2)

    def test_freeze_counts_right_frames_for_qualified_runs_only(self):
        r = self.fake([110] * 7 + [100] * 5)
        self.assertEqual(r["freeze_windows"], 11)
        self.assertEqual(r["freeze_bad"], 6)
        self.assertEqual(r["examples"]["freeze"], [1, 2, 3, 4, 5])
        r = self.fake([110] * 8, [0, 0.1, 0.2, None, 0.4, 0.5, 0.6, 0.7])
        self.assertEqual((r["freeze_bad"], r["freeze_windows"]), (0, 5))
        self.assertEqual(r["eligible_freeze_windows"], 0)
        r = self.fake([110] * 8, [0, 0.1, 0.2, 0.4, 0.5, 0.6, 0.7])
        self.assertEqual((r["freeze_bad"], r["freeze_windows"]), (0, 5))
        self.assertEqual(r["eligible_freeze_windows"], 0)

    def test_unknown_and_failed_decode(self):
        r = self.fake([], [0, 0.1, 0.2])
        self.assertEqual((r["matched"], r["missing"]), (0, 3))
        for name in ("laplacian_median", "p95_ms", "p95_half_frames"):
            self.assertIsNone(r[name])
        with self.assertRaises(FileNotFoundError):
            inspect_camera(self.root / "absent", KEY, self.info, self.meta[0], [0], CONFIG)
        with patch("robodatakit.quality_video._frames", side_effect=av.error.EOFError(1, "test")):
            with self.assertRaisesRegex(ValueError, "decode failed"):
                inspect_camera(self.root, KEY, self.info, self.meta[0], [0], CONFIG)
