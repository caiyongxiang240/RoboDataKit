"""Exercise real MP4 trimming, including a source view with 5 pre-roll frames."""

from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow.parquet as pq

if find_spec("av") is None or find_spec("PIL") is None:
    raise unittest.SkipTest("Video export tests require PyAV and Pillow")

import av
from examples.make_replay_demo import make_replay_demo, CAMERAS
from robodatakit.clean_video import write_camera


UP = "observation.images.up"


class CleanVideoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name) / "input"
        make_replay_demo(cls.root)
        cls.info = json.loads((cls.root / "meta/info.json").read_text())
        cls.meta = pq.read_table(cls.root / "meta/episodes/chunk-000/file-000.parquet").to_pylist()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.target = Path(tmp.name) / "view/clip.mp4"

    def test_multiview_packed_pts_pixels_and_statistics(self):
        pieces = [
            {"meta": self.meta[0], "times": [1.8, 1.9]},
            {"meta": self.meta[1], "times": [0.0, 0.1]},
            {"meta": self.meta[1], "times": [1.2, 1.3, 1.4]},
        ]
        for key, (_, padding) in CAMERAS.items():
            with self.subTest(camera=key):
                dest = self.target.with_name(key + ".mp4")
                result = write_camera(self.root, dest, key, self.info, pieces)
                source_indices = [f + padding for f in (18, 19, 20, 21, 32, 33, 34)]
                self.assertEqual(result["written"], 7)
                self.assertLess(result["max_abs_skew_ms"], 1e-6)
                self.assertEqual([p for p, _ in result["frame_map"]], [n / 10 for n in source_indices])

                # Verify the actual card pixels across both cuts. The nearest source
                # image must match even when a camera uses another file and origin.
                path = next((self.root / "videos" / key).glob("*/*.mp4"))
                with av.open(str(path)) as src:
                    cards = np.stack(
                        [f.to_ndarray(format="rgb24")[100:200:3, ::3] for f in src.decode(video=0)]
                    ).astype(np.int16)
                with av.open(str(dest)) as src:
                    frames = list(src.decode(video=0))
                np.testing.assert_allclose(
                    [f.time for f in frames], [n / 10 for n in range(7)], atol=1e-8
                )
                self.assertTrue(all(frames[i].key_frame for i in (0, 2, 4)))
                rgb = np.stack([f.to_ndarray(format="rgb24") for f in frames])
                for img, expected in zip(rgb, source_indices):
                    error = np.abs(cards - img[100:200:3, ::3]).mean(axis=(1, 2, 3))
                    self.assertEqual(int(error.argmin()), expected)
                self.assertEqual([s["count"] for s in result["stats"]], [[2], [2], [3]])
                for stats, chunk in zip(result["stats"], np.split(rgb, [2, 4])):
                    for name in ("min", "max", "mean", "std"):
                        expected = getattr(np, name)(chunk, axis=(0, 1, 2)) / 255
                        np.testing.assert_allclose(stats[name], expected[:, None, None], atol=1e-9)

    def test_missing_reused_or_outside_clip_never_silently_substitutes(self):
        for times, message in (
            ([0, 1.99], "no matching PTS"),  # 2.0 belongs to episode 1
            ([0.01, 0.04], "reused PTS"),
            ([0.1, 0.1], "must increase"),
            ([2.0], "outside episode"),
        ):
            with self.subTest(times=times), self.assertRaisesRegex(ValueError, message):
                write_camera(
                    self.root, self.target, UP, self.info, [{"meta": self.meta[0], "times": times}]
                )
            self.assertFalse(self.target.exists())

    def test_custom_skew_and_tie_break(self):
        pieces = [{"meta": self.meta[1], "times": [0.615, 0.75]}]
        with self.assertRaisesRegex(ValueError, "no matching PTS"):
            write_camera(self.root, self.target, UP, self.info, pieces, max_skew_ms=10)
        self.assertFalse(self.target.exists())
        report = write_camera(self.root, self.target, UP, self.info, pieces)
        np.testing.assert_allclose(report["frame_map"], [(2.6, -15), (2.7, -50)])

    def test_protect_source_existing_output_and_unsupported_views(self):
        pieces = [{"meta": self.meta[1], "times": [0]}]
        with self.assertRaisesRegex(ValueError, "outside"):
            write_camera(self.root, self.root / "clip.mp4", UP, self.info, pieces)
        self.target.parent.mkdir()
        self.target.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            write_camera(self.root, self.target, UP, self.info, pieces)
        self.assertEqual(self.target.read_bytes(), b"existing")
        for flag in ("video.is_depth_map", "has_audio"):
            info = json.loads(json.dumps(self.info))
            info["features"][UP]["info"][flag] = True
            with self.assertRaisesRegex(ValueError, "silent RGB"):
                write_camera(self.root, self.target, UP, info, pieces)
