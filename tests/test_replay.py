"""Black-box replay tests using real video and Parquet, with no network access."""

import base64
from importlib.util import find_spec
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

if find_spec("av") is None or find_spec("PIL") is None:
    raise unittest.SkipTest("Replay tests require PyAV and Pillow")

from PIL import Image

from examples.make_replay_demo import make_replay_demo
from robodatakit.replay import build_replay, write_replay


UP = "observation.images.up"
SIDE = "observation.images.side"


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.demo = Path(tmp.name) / "demo"
        make_replay_demo(cls.demo)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "dataset"
        shutil.copytree(self.demo, self.root)

    def edit(self, episode, mutate):
        path = self.root / "data/chunk-000/file-000.parquet"
        table = pq.read_table(path)
        rows = table.to_pylist()
        span = slice(20 * episode, 20 * (episode + 1))
        selected = rows[span]
        mutate(selected)
        rows[span] = selected
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)

    def test_camera_offsets_pts_and_actual_images(self):
        for episode in (0, 1):
            result = build_replay(self.root, episode=episode)
            self.assertEqual(result["episode"], episode)
            self.assertEqual(result["frames"], list(range(20)))
            self.assertEqual(len(result["times"]), 20)
            self.assertCountEqual([cam["key"] for cam in result["cameras"]], [UP, SIDE])
            for cam in result["cameras"]:
                start = 2 * episode + (0.5 if cam["key"] == SIDE else 0)
                self.assertAlmostEqual(cam["start"], start)
                self.assertAlmostEqual(cam["stop"], start + 2)
                for field in ("images", "pts", "skew_ms"):
                    self.assertEqual(len(cam[field]), 20)
                for i, t in enumerate(result["times"]):
                    self.assertAlmostEqual(t, i / 10, delta=1e-6)
                    self.assertAlmostEqual(cam["pts"][i], start + i / 10, delta=1e-6)
                    self.assertAlmostEqual(cam["skew_ms"][i], 0, delta=0.001)
                # Inspect the moving dot, so reporting correct PTS with wrong pixels fails.
                for i in (0, 9, 19):
                    with self.subTest(episode=episode, camera=cam["key"], frame=i):
                        jpeg = base64.b64decode(cam["images"][i], validate=True)
                        with Image.open(io.BytesIO(jpeg)) as img:
                            self.assertEqual(img.format, "JPEG")
                            x = round((28 + 24 * i) * img.width / 512)
                            # Sample above the horizontal trail at y=232.
                            y = round(225 * img.height / 288)
                            r, g, _ = img.convert("RGB").getpixel((x, y))
                            if cam["key"] == UP:
                                self.assertGreater(g - r, 70)
                            else:
                                self.assertGreater(r - g, 30)

    def test_exclusive_stop_never_borrows_next_episode(self):
        # The next episode is only 10 ms away, but outside the allowed clip.
        self.edit(0, lambda rows: rows[-1].update(timestamp=1.99))
        result = build_replay(self.root, episode=0, max_skew_ms=15)
        for cam in result["cameras"]:
            self.assertIsNotNone(cam["images"][-2])
            self.assertIsNone(cam["images"][-1])
            self.assertIsNone(cam["pts"][-1])

    def test_skew_limit_and_camera_selection(self):
        self.edit(1, lambda rows: rows[6].update(timestamp=0.615))
        tight = build_replay(self.root, episode=1, cameras=[SIDE], max_skew_ms=10)
        self.assertEqual([cam["key"] for cam in tight["cameras"]], [SIDE])
        cam = tight["cameras"][0]
        self.assertIsNone(cam["images"][6])
        self.assertIsNone(cam["pts"][6])
        self.assertAlmostEqual(cam["pts"][7], 3.2)
        loose = build_replay(self.root, episode=1, cameras=[SIDE], max_skew_ms=20)
        cam = loose["cameras"][0]
        self.assertIsNotNone(cam["images"][6])
        self.assertAlmostEqual(cam["pts"][6], 3.1)
        self.assertAlmostEqual(abs(cam["skew_ms"][6]), 15, delta=0.001)

    def test_nonuniform_sampling_right_velocity_centered_acceleration(self):
        def jitter(rows):
            for i, row in enumerate(rows):
                t = i / 10 + (0.015 if i % 2 else 0)
                row["timestamp"] = t
                row["observation.state"][0] = t * t

        self.edit(1, jitter)
        result = build_replay(self.root, episode=1)
        self.assertIsNone(result["v"][0])
        self.assertIsNone(result["a"][0])
        self.assertIsNone(result["a"][-1])
        for i in range(1, 20):
            t0, t1 = result["times"][i - 1 : i + 1]
            self.assertAlmostEqual(result["q"][i][0], t1 * t1, delta=1e-6)
            self.assertAlmostEqual(result["v"][i][0], t0 + t1, delta=1e-5)
            if i < 19:
                self.assertAlmostEqual(result["a"][i][0], 2, delta=0.001)

    def test_missing_frame_does_not_get_renumbered_or_bridged(self):
        def remove(rows):
            rows.pop(7)
            # Keep dt regular so the frame number gap alone breaks continuity.
            for i, row in enumerate(rows):
                row["timestamp"] = i / 10

        self.edit(1, remove)
        result = build_replay(self.root, episode=1)
        self.assertEqual(result["frames"], [i for i in range(20) if i != 7])
        self.assertIsNone(result["v"][7])
        self.assertEqual(result["a"][6:8], [None, None])
        self.assertIsNotNone(result["v"][8])
        self.assertIsNotNone(result["a"][8])

    def test_nan_introduces_local_break_and_json_stays_finite(self):
        def inject(rows):
            rows[8]["observation.state"][0] = float("nan")

        self.edit(1, inject)
        result = build_replay(self.root, episode=1)
        json.dumps(result, allow_nan=False)
        self.assertIsNone(result["q"][8])
        self.assertEqual(result["v"][8:10], [None, None])
        self.assertEqual(result["a"][7:10], [None, None, None])
        self.assertAlmostEqual(result["a"][10][0], 2, delta=0.001)
        for cam in result["cameras"]:
            self.assertIsNotNone(cam["images"][8])

    def test_offline_html_and_read_only_guards(self):
        inside = self.root / "report.html"
        with self.assertRaises((ValueError, OSError)):
            write_replay(self.root, inside, episode=1)
        self.assertFalse(inside.exists())
        outside = self.root.parent / "report.html"
        write_replay(self.root, outside, episode=1)
        html = outside.read_text(encoding="utf-8")
        self.assertIn("<script", html.lower())
        self.assertIn("/9j/", html)  # Embedded base64 JPEG.
        self.assertNotRegex(html, r"(?i)<(?:script|link)\b[^>]*\b(?:src|href)\s*=")
        with self.assertRaises((ValueError, OSError)):
            write_replay(self.root, outside, episode=0)
        self.assertEqual(outside.read_text(encoding="utf-8"), html)

    def test_bad_timestamps_and_unsuitable_selection(self):
        self.edit(1, lambda rows: rows[6].update(timestamp=rows[5]["timestamp"]))
        with self.assertRaisesRegex(ValueError, "non-increasing timestamp"):
            build_replay(self.root, 1)
        for args in ({"episode": 3}, {"cameras": ["unknown"]}, {"max_skew_ms": -0.5}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                build_replay(self.root, **args)

    def test_binary_search_vfr_edges(self):
        from robodatakit.replay import _nearest

        pts = [2.0, 2.070, 2.095, 2.150]
        self.assertEqual(_nearest(pts, 2.035, 0.045), 0)  # tie, earlier PTS
        self.assertEqual(_nearest(pts, 2.090, 0.015), 2)
        self.assertIsNone(_nearest(pts, 2.115, 0.010))
        self.assertIsNone(_nearest([], 2.115, 0.999))
        self.assertEqual(_nearest(pts, 2.159, 0.010), 3)

    def test_no_reordering_or_video_guesses(self):
        (self.root / "videos" / UP / "chunk-000/file-000.mp4").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "observation.images.up"):
            build_replay(self.root, 1)
        chosen = build_replay(self.root, 1, cameras=[SIDE])
        self.assertEqual(chosen["cameras"][0]["missing"], 0)
