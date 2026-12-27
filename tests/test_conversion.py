"""Exercise both codecs, original capture clocks, and verification on reopened files."""

from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

if any(find_spec(k) is None for k in ("av", "h5py", "pandas")):
    raise unittest.SkipTest("Requires pip install '.[convert]'")

import h5py

from examples.make_conversion_demo import make_demo as make_recording
from examples.make_demo import make_demo as make_numeric
from robodatakit import check
from robodatakit.clean_tables import DATA, MAP, source_tasks
from robodatakit.cli import main
from robodatakit.conversion import convert, verify_conversion

UP, SIDE = "observation.images.up", "observation.images.side"


class Conversion(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.robot = self.root / "lerobot"
        self.native = self.root / "native.h5"

    def recording(self):
        folder = self.root / "recording"
        make_recording(folder)
        self.source = folder / "source.h5"
        self.spec = folder / "mapping.json"
        self.mapping = json.loads(self.spec.read_text(encoding="utf-8"))

    def assert_verified(self, report, episodes, frames):
        self.assertIs(report["verified"], True)
        self.assertEqual((report["episodes"], report["frames"]), (episodes, frames))

    def test_sharded_numeric_round_trip_and_splits(self):
        make_numeric(self.robot)
        info_file = self.robot / "meta/info.json"
        info = json.loads(info_file.read_text())
        info["splits"] = {"train": "0:2", "validation": "2:3"}
        info_file.write_text(json.dumps(info))
        self.assert_verified(convert(self.robot, self.native, to="hdf5"), 3, 18)
        rebuilt = self.root / "rebuilt"
        self.assert_verified(convert(self.native, rebuilt, to="lerobot"), 3, 18)
        self.assertEqual(check(rebuilt)["status"], "PASS")
        self.assertEqual(json.loads((rebuilt / "meta/info.json").read_text())["splits"], info["splits"])
        original = pq.read_table(self.robot / "data").sort_by("index")
        new = pq.read_table(rebuilt / DATA)
        for field in original.column_names:
            self.assertEqual(new[field].to_pylist(), original[field].to_pylist(), field)
        with h5py.File(self.native, "r+") as f:
            f["episodes/000002/action"][5, 1] += 0.001
        with self.assertRaises(ValueError):
            verify_conversion(self.robot, self.native)

    def test_two_clocks_and_rgb_survive_both_policies(self):
        self.recording()
        for policy, offset, skew in (("causal", 0, -30), ("nearest", 1, 20)):
            with self.subTest(policy=policy):
                output = self.root / policy
                native = output.with_suffix(".h5")
                opts = dict(mapping=self.mapping, alignment=policy)
                report = convert(self.source, output, to="lerobot", **opts)
                self.assert_verified(report, 1, 6)
                camera = report["details"][0]["cameras"][UP]
                self.assertEqual((camera["available"], camera["unused"]), (12, 6))
                self.assertEqual(camera["future_frames"], 6 * offset)
                self.assert_verified(verify_conversion(self.source, output, **opts), 1, 6)
                self.assertEqual(source_tasks(output), {0: "Pick up the block"})
                rows = pq.read_table(output / DATA)
                np.testing.assert_allclose(rows["timestamp"], np.arange(6) / 10)
                lineage = pq.read_table(output / MAP)
                np.testing.assert_allclose(lineage[f"{UP}/skew_ms"], skew)
                np.testing.assert_allclose(lineage[f"{SIDE}/skew_ms"], -5)
                self.assert_verified(convert(output, native, to="hdf5", alignment=policy), 1, 6)
                with h5py.File(self.source) as raw, h5py.File(native) as f:
                    meta = json.loads(f.attrs["meta_json"])
                    self.assertEqual(
                        meta["state"], {"names": ["shoulder", "elbow"], "units": ["rad", "rad"]}
                    )
                    self.assertEqual(meta["calibration"], self.mapping["calibration"])
                    self.assertEqual(meta["control_mode"], "position")
                    ep = f["episodes/000000"]
                    self.assertEqual(ep.attrs["source_episode"], 7)
                    np.testing.assert_array_equal(ep["source_frame"][:], np.arange(6))
                    for field in ("state", "action", "timestamp", "state_timestamp"):
                        source = raw[self.mapping[field]]
                        self.assertEqual(ep[field].dtype, source.dtype)
                        np.testing.assert_array_equal(ep[field][:], source[:])
                    for key, indices in ((UP, slice(offset, None, 2)), (SIDE, slice(None))):
                        for field, path in self.mapping["cameras"][key].items():
                            np.testing.assert_array_equal(
                                ep[f"cameras/{key}/{field}"][:], raw[path][indices]
                            )

    @unittest.skipUnless(find_spec("PIL"), "Requires Pillow to draw the source videos")
    def test_replay_uses_per_camera_clip_offsets(self):
        import av
        from examples.make_replay_demo import make_replay_demo
        from robodatakit.replay import build_replay

        make_replay_demo(self.robot)
        self.assert_verified(convert(self.robot, self.native, to="hdf5"), 2, 40)
        # Episode one begins at 2 s, after 5 additional pre-roll frames in the side video.
        path = next((self.robot / "videos" / SIDE).rglob("*.mp4"))
        with av.open(str(path)) as stream, h5py.File(self.native) as f:
            first = next(frame for i, frame in enumerate(stream.decode(video=0)) if i == 25)
            rgb = f[f"episodes/000001/cameras/{SIDE}/rgb"][0]
            np.testing.assert_array_equal(rgb, first.to_ndarray(format="rgb24"))
        rebuilt = self.root / "rebuilt"
        self.assert_verified(convert(self.native, rebuilt, to="lerobot"), 2, 40)
        replay = build_replay(rebuilt, 1, review_config={})
        self.assertEqual(replay["frames"], list(range(20)))
        self.assertEqual([cam["missing"] for cam in replay["cameras"]], [0, 0])

    def test_cli_conversion_and_independent_pixel_check(self):
        self.recording()
        report = self.root / "report.json"
        args = [
            str(self.source),
            "--mapping",
            str(self.spec),
            "--alignment",
            "nearest",
            "--max-skew-ms",
            "21",
        ]
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            code = main(
                [
                    "convert",
                    *args,
                    "--to",
                    "lerobot",
                    "--output",
                    str(self.robot),
                    "--report",
                    str(report),
                ]
            )
            self.assertEqual(code, 0)
            self.assert_verified(json.loads(report.read_text()), 1, 6)
            self.assertEqual(
                main(["verify-conversion", str(self.source), str(self.robot), *args[1:]]), 0
            )
        convert(self.robot, self.native, to="hdf5", alignment="nearest")
        with h5py.File(self.native, "r+") as f:
            f[f"episodes/000000/cameras/{SIDE}/rgb"][5, 0, 0, 0] ^= 1
        with self.assertRaises(ValueError):
            verify_conversion(self.robot, self.native, alignment="nearest")

    def test_video_playback_metadata_and_statistics_are_verified(self):
        self.recording()
        convert(self.source, self.robot, to="lerobot", mapping=self.mapping)
        path = self.robot / "meta/info.json"
        original = path.read_text()
        for field in ("video.fps", "video.width", "video.height", "video.channels"):
            info = json.loads(original)
            info["features"][UP]["info"][field] = 0
            path.write_text(json.dumps(info))
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_conversion(self.source, self.robot, mapping=self.mapping)
        path.write_text(original)
        path = self.robot / "meta/stats.json"
        stats = json.loads(path.read_text())
        stats["action"]["mean"][0] += 0.001
        path.write_text(json.dumps(stats))
        with self.assertRaisesRegex(ValueError, "statistics"):
            verify_conversion(self.source, self.robot, mapping=self.mapping)

    def test_reject_indirect_hdf5_fields(self):
        self.recording()
        with h5py.File(self.source, "r+") as raw:
            raw["alias"] = h5py.SoftLink("/observations")
            raw["other"] = h5py.ExternalLink("source.h5", "/observations")
        for group in ("alias", "other"):
            mapping = dict(self.mapping, state=f"/{group}/qpos")
            with self.subTest(group=group), self.assertRaisesRegex(ValueError, "link"):
                convert(self.source, self.robot, to="lerobot", mapping=mapping)
            self.assertFalse(self.robot.exists())

    def test_millisecond_state_clock_and_nearest_tie(self):
        # Two states bracket each target exactly. A tie goes to the earlier state.
        with h5py.File(self.native, "x") as f:
            f["x"] = np.arange(8, dtype=np.float32).reshape(4, 2)
            f["u"] = np.zeros((2, 1), dtype=np.float32)
            f["tu"] = [5000, 5100]
            f["tx"] = [4990, 5010, 5090, 5110]
        spec = dict(
            state="/x",
            action="/u",
            fps=10,
            task="move",
            time_unit="ms",
            timestamp="/tu",
            state_timestamp="/tx",
        )
        convert(self.native, self.robot, mapping=spec, to="lerobot", alignment="nearest")
        self.assertEqual(
            pq.read_table(self.robot / DATA)["observation.state"].to_pylist(), [[0, 1], [4, 5]]
        )
        np.testing.assert_allclose(pq.read_table(self.robot / MAP)["state_time"], [4.99, 5.09])

    def test_bad_clocks_fail_even_for_unused_images(self):
        self.recording()
        for key, pos, value in [
            ("timestamp", 3, 5.32),  # Irregular control grid.
            ("state_time", 2, 5.09),  # Duplicate.
            ("state_time", 1, 5.11),  # Would reuse state 0 at 5.1 s.
            ("time/top", 11, np.nan),  # Unselected tail after the last control tick.
            ("time/side", 1, 5.101),  # Would reuse image 0.
        ]:
            with self.subTest(key=key, pos=pos, value=value):
                with h5py.File(self.source, "r+") as f:
                    original = f[key][pos]
                    f[key][pos] = value
                with self.assertRaises(ValueError):
                    convert(self.source, self.robot, to="lerobot", mapping=self.mapping, max_skew_ms=200)
                self.assertFalse(self.robot.exists())
                with h5py.File(self.source, "r+") as f:
                    f[key][pos] = original

    def test_verify_checks_capture_clocks_and_frame_identity(self):
        self.recording()
        convert(self.source, self.robot, to="lerobot", mapping=self.mapping)
        path = self.robot / MAP
        lineage = pq.read_table(path)
        for column, delta in (("state_time", 0.001), ("source_frame", 1), (f"{UP}/skew_ms", 1.0)):
            with self.subTest(column=column):
                rows = lineage.to_pylist()
                rows[-1][column] += delta
                pq.write_table(pa.Table.from_pylist(rows, schema=lineage.schema), path)
                with self.assertRaises(ValueError):
                    verify_conversion(self.source, self.robot, mapping=self.mapping)
        path.unlink()
        with self.assertRaises(ValueError):
            verify_conversion(self.source, self.robot, mapping=self.mapping)

    def test_reject_ambiguous_mapping_and_invalid_policy(self):
        self.recording()
        for updates in [
            {"mapping": None},
            {"mapping": dict(self.mapping, state="/missing")},
            {"mapping": dict(self.mapping, action_units=["rad"])},
            {"mapping": dict(self.mapping, state_names=["a", "a"])},
            {"mapping": dict(self.mapping, unknown="extra")},
            {"mapping": dict(self.mapping, cameras={UP: {"rgb": "/action"}})},
            {"max_skew_ms": -1},
            {"max_skew_ms": 15},
            {"alignment": "linear"},
        ]:
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                convert(self.source, self.robot, to="lerobot", **{"mapping": self.mapping, **updates})
            self.assertFalse(self.robot.exists())

    def test_reject_extra_columns_and_protect_existing_files(self):
        make_numeric(self.robot)
        self.native.write_bytes(b"existing")
        for path in (self.native, self.robot / "inside.h5"):
            with self.assertRaises((FileExistsError, ValueError)):
                convert(self.robot, path, to="hdf5")
        self.assertEqual(self.native.read_bytes(), b"existing")
        self.assertFalse((self.robot / "inside.h5").exists())
        info = self.robot / "meta/info.json"
        meta = json.loads(info.read_text())
        meta["features"]["next.done"] = {"shape": [1], "dtype": "bool"}
        info.write_text(json.dumps(meta))
        with self.assertRaises(ValueError):
            convert(self.robot, self.root / "extra.h5", to="hdf5")
