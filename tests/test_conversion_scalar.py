"""LeRobot represents a one-channel feature as an Arrow scalar."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

if any(find_spec(k) is None for k in ("h5py", "pandas")):
    raise unittest.SkipTest("Requires pip install '.[convert]'")

import h5py

from robodatakit import check
from robodatakit.clean_tables import DATA, MAP
from robodatakit.conversion import convert
from robodatakit.convert_lerobot import META, read_lerobot
from robodatakit.quality_data import inspect_rows, manifest, read_shards
from robodatakit.replay import _traces

N = 322


class ScalarConversion(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.robot = self.root / "robot"
        src = self.root / "single.h5"
        with h5py.File(src, "x") as f:
            f["q"] = np.arange(N, dtype=np.float64)[:, None]
            f["u"] = np.arange(N, dtype=np.float32)[:, None]
        mapping = dict(state="q", action="u", fps=10, task="close")
        convert(src, self.robot, to="lerobot", mapping=mapping)

    def test_scalar_and_legacy_list_keep_single_channel(self):
        path = self.robot / DATA
        table = pq.read_table(path)
        for key, dtype in (("observation.state", pa.float64()), ("action", pa.float32())):
            self.assertEqual(table[key].type, dtype)
            values = pa.FixedSizeListArray.from_arrays(table[key].combine_chunks(), 1)
            table = table.set_column(table.schema.get_field_index(key), key, values)
        for fmt in ("scalar", "legacy"):
            with self.subTest(fmt=fmt):
                if fmt == "legacy":
                    pq.write_table(table, path)
                self.assertEqual(check(self.robot, trajectory={})["status"], "PASS")
                native = self.root / f"{fmt}.h5"
                convert(self.robot, native, to="hdf5")
                with h5py.File(native) as f:
                    for key in ("state", "action"):
                        np.testing.assert_array_equal(
                            f[f"episodes/000000/{key}"][:], np.arange(N)[:, None]
                        )

    def test_replay_and_quality_keep_channel_axis(self):
        info, meta, files = manifest(self.robot, 0.2)
        traces = _traces(self.robot, info, meta[0], 0.2, review_config={})
        self.assertEqual(traces["q"][5], [5.0])
        self.assertEqual(traces["u"][5], [5.0])
        _, rows, error = next(read_shards(self.robot, info, files, [0]))
        self.assertIsNone(error)
        valid, _, _, report = inspect_rows(rows, info, meta[0], 0.2)
        self.assertEqual(report["invalid"], 0)
        self.assertEqual(valid[5]["action"], [5.0])

    def test_float32_grid_recovery_preserves_measured_jitter(self):
        # Simulate raw LeRobot with only the float32 playback clock.
        (self.robot / META).unlink()
        (self.robot / MAP).unlink()
        raw = read_lerobot(self.robot).episodes[0]
        grid = np.arange(N) / 10
        np.testing.assert_array_equal(raw.time, grid)
        np.testing.assert_array_equal(raw.state_time, grid)
        path = self.robot / DATA
        table = pq.read_table(path)
        times = table["timestamp"].to_numpy().copy()
        self.assertGreater(grid[321] - float(times[321]), 1e-6)
        times[20] += 0.0001
        pq.write_table(
            table.set_column(table.schema.get_field_index("timestamp"), "timestamp", pa.array(times)),
            path,
        )
        raw = read_lerobot(self.robot).episodes[0]
        np.testing.assert_array_equal(raw.time, times.astype(np.float64))

    def test_scalar_cannot_fill_two_channels(self):
        path = self.robot / "meta/info.json"
        info = json.loads(path.read_text())
        info["features"]["action"]["shape"] = [2]
        path.write_text(json.dumps(info))
        report = check(self.robot)
        self.assertEqual(report["counts"]["vector_type"], 1)
        self.assertEqual(report["counts"]["vector_shape"], N)
