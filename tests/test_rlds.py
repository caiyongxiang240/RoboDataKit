"""RLDS stores one more observation than there are usable commands."""

import base64
from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if any(find_spec(k) is None for k in ("tensorflow", "tensorflow_datasets", "importlib_resources")):
    raise unittest.SkipTest("Requires pip install '.[rlds]'")

from examples.make_rlds_demo import make_rlds_demo
from robodatakit import verify_conversion
from robodatakit.conversion_model import Dataset, align, validate
from robodatakit.convert_rlds import META, _episode, _native, read_rlds, write_rlds

UP = "observation.images.up"


class RLDS(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.source = Path(make_rlds_demo(cls.root / "external"))
        cls.mapping = json.loads((cls.root / "external/mapping.json").read_text(encoding="utf-8"))
        cls.diagnostics = {}
        cls.data, _ = align(read_rlds(cls.source, cls.mapping, cls.diagnostics))

    def test_real_tfds_splits_and_final_observations(self):
        import tensorflow_datasets as tfds

        self.assertEqual(self.diagnostics["unmapped_fields"], ["observation/ambient"])
        self.assertEqual(self.data.meta["splits"], {"train": "0:1", "validation": "1:2"})
        train, val = self.data.episodes
        self.assertEqual(train.events["end"], "terminal")
        self.assertEqual(val.events["end"], "truncated")
        self.assertEqual(train.events["reward"], [0] * 5 + [1])
        self.assertEqual(train.events["discount"], [1] * 5 + [0])
        self.assertEqual(train.action.shape, (6, 2))
        self.assertTrue((train.action < 999).all())
        self.assertEqual(train.state.dtype, np.float64)
        self.assertEqual(train.state[3, 0], 0.1 * 3)
        self.assertEqual(train.state_time[0], 4.99)
        self.assertEqual(train.events["final"]["time"], 5.6)
        frame = train.events["final"]["cameras"][UP]
        self.assertEqual(frame["time"], 5.57)
        rgb = np.frombuffer(base64.b64decode(frame["rgb"]), dtype=np.uint8).reshape(48, 64, 3)
        np.testing.assert_array_equal(rgb[18, 52], [248, 96, 74])

        output = self.root / "round_trip"
        write_rlds(output, self.data)
        report = verify_conversion(self.source, output, mapping=self.mapping)
        self.assertEqual(
            (report["frames"], report["images_checked"], report["final_images_checked"]), (12, 24, 4)
        )
        # Exercise the public TFDS API with no RoboDataKit decoder.
        builder = tfds.builder_from_directory(str(output))
        row = next(iter(tfds.as_numpy(builder.as_dataset(split="train"))))
        steps = list(row["steps"])
        self.assertEqual(len(steps), 7)
        self.assertTrue(row["has_final_observation"] and row["ending_known"])
        self.assertEqual([s["is_last"] for s in steps], [False] * 6 + [True])
        self.assertTrue(steps[-1]["is_terminal"])
        np.testing.assert_array_equal(steps[-1]["observation"]["images"][UP], rgb)
        self.assertEqual(steps[3]["observation"]["state"][0], train.state[3, 0])
        with self.assertRaises(FileExistsError):
            write_rlds(output, self.data)

    def test_unknown_end_has_no_invented_terminal_or_training_row(self):
        import tensorflow_datasets as tfds

        # These values cannot round-trip through TFRecord FloatList.
        labels = {"reward": [i / 7 for i in range(6)], "discount": [1 - i / 13 for i in range(6)]}
        first = replace(self.data.episodes[0], events=labels, cameras={})
        numeric = Dataset(dict(self.data.meta, splits={"train": "0:1"}), [first])
        output = self.root / "numeric"
        write_rlds(output, numeric)
        builder = tfds.builder_from_directory(str(output))
        example = next(iter(tfds.as_numpy(builder.as_dataset(split="train"))))
        steps = list(example["steps"])
        self.assertFalse(example["has_final_observation"] or example["ending_known"])
        self.assertTrue(steps[-1]["is_last"])
        self.assertFalse(steps[-1]["is_terminal"])
        restored = read_rlds(output)
        validate(restored)
        self.assertEqual(restored.episodes[0].events, labels)
        np.testing.assert_array_equal(restored.episodes[0].action, first.action)
        path = output / META
        marker = json.loads(path.read_text())
        spec = _native(marker)
        for changes in [
            {"is_terminal": True},
            {"task_index": 0},
            {"reward": 0.1},
            {"action": np.ones(2)},
            {"observation": {"state": np.full(2, 100.0)}},
        ]:
            broken = {**example, "steps": [*steps[:-1], {**steps[-1], **changes}]}
            with self.subTest(change=changes), self.assertRaises(ValueError):
                _episode(broken, 0, spec, 10, True, set())
        marker["meta"]["splits"]["train"] = "0:2"
        path.write_text(json.dumps(marker))
        with self.assertRaisesRegex(ValueError, "counts"):
            read_rlds(output)

    def test_unknown_signals_are_not_zero_reward_measurements(self):
        from robodatakit.convert_rlds import _examples

        first = replace(self.data.episodes[0], events={}, cameras={})
        numeric = Dataset(dict(self.data.meta, splits={"train": "0:1"}), [first])
        _, item = next(_examples(numeric, "0:1"))
        self.assertFalse(item["has_reward"] or item["has_discount"])
        spec = dict(
            state="observation/state",
            action="action",
            timestamp="timestamp",
            state_timestamp="state_timestamp",
        )
        restored = _episode(item, 0, spec, 10, True, set())
        self.assertEqual(restored.events, {})

    def test_foreign_mapping_and_boundaries(self):
        for bad in [None, dict(self.mapping, action="missing"), dict(self.mapping, unknown=1)]:
            with self.subTest(mapping=bad), self.assertRaises(ValueError):
                read_rlds(self.source, bad)
        spec = dict(state="observation", action="action")

        def step(first, last, terminal):
            return dict(
                is_first=first,
                is_last=last,
                is_terminal=terminal,
                observation=np.zeros(1),
                action=np.ones(1),
                reward=np.nan if last else 0.25,
            )

        start, end = step(True, False, False), step(False, True, False)
        for records in [
            [start],
            [end],
            [start, start, end],
            [start, end, end],
            [step(True, False, True), end],
            [step(True, True, True)],
        ]:
            with self.subTest(records=records), self.assertRaises(ValueError):
                _episode({"steps": records}, 0, spec, 10, False, set())
        with self.assertRaisesRegex(ValueError, "invalid"):
            _episode({"invalid": True, "steps": [start, end]}, 0, spec, 10, False, set())
        ep = _episode({"steps": [start, end]}, 0, spec, 10, False, set())
        self.assertEqual(ep.events["reward"], [0.25])
        self.assertEqual(ep.events["end"], "truncated")
        self.assertEqual(ep.events["final"]["time"], 0.1)
