"""Repacking a converted demonstration must not make a future observation causal."""

from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pyarrow.parquet as pq

if any(find_spec(k) is None for k in ("av", "PIL", "h5py", "pandas")):
    raise unittest.SkipTest("Requires pip install '.[convert]'")

from examples.make_conversion_demo import make_demo
from robodatakit.audit import load_info
from robodatakit.clean import clean_dataset
from robodatakit.clean_tables import MAP
from robodatakit.conversion import convert
from robodatakit.conversion_model import Dataset, align
from robodatakit.convert_hdf5 import read_hdf5
from robodatakit.convert_lerobot import META, read_lerobot, write_lerobot
from robodatakit.curate_export import export_subsets
from robodatakit.replay import build_replay

UP = "observation.images.up"


class ConversionLineage(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        folder = self.root / "lab"
        make_demo(folder)
        self.source = self.root / "converted"
        mapping = json.loads((folder / "mapping.json").read_text(encoding="utf-8"))
        recording = read_hdf5(folder / "source.h5", mapping)
        ep = replace(
            recording.episodes[0], events={"end": "terminal", "reward": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]}
        )
        second = replace(ep, source_episode=9, action=ep.action + 1)
        meta = dict(recording.meta, splits={"train": "0:2"})
        dataset, _ = align(Dataset(meta, [ep, second]), "nearest")
        write_lerobot(self.source, dataset)
        self.plan = dict(
            leakage={"passed": True},
            episodes=[dict(episode=i, group=i) for i in range(2)],
            train_ids=[0],
            validation_ids=[1],
        )

    def test_trim_then_split_preserves_acquisition_times_and_origins(self):
        replay = build_replay(self.source, 0, review_config={})
        doc = dict(replay["review"], schema="robodatakit.review/1", episode=0)
        for event in doc["events"]:
            event["review"] = dict(status="dismissed", note="")
        doc["events"].append(
            dict(
                id=f"{doc['run_id']}:0:0:1:manual:0",
                episode=0,
                rule="manual",
                frame=0,
                end_frame=1,
                slot=0,
                end_slot=1,
                axes=[0],
                axis_names=[replay["axes"][0]],
                start_s=replay["times"][0],
                end_s=replay["times"][1],
                values=[],
                limits=[],
                review=dict(status="confirmed", note="trim first two frames"),
            )
        )
        review = self.root / "review.json"
        review.write_text(json.dumps(doc))
        cleaned, subsets = self.root / "cleaned", self.root / "splits"
        clean_dataset(self.source, review, cleaned, unreviewed="keep")
        export_subsets(cleaned, subsets, self.plan)
        train = subsets / "train"
        self.assertEqual(
            read_lerobot(train).episodes[0].events, {"end": "terminal", "reward": [2.0, 3.0, 4.0, 5.0]}
        )
        rows = pq.read_table(train / MAP)
        self.assertEqual(rows["source_frame"].to_pylist(), [0, 1, 2, 3])
        self.assertEqual(rows["origin_frame"].to_pylist(), [2, 3, 4, 5])
        self.assertEqual(rows["origin_episode"].to_pylist(), [7] * 4)
        np.testing.assert_allclose(rows["source_timestamp"], [5.2, 5.3, 5.4, 5.5])
        np.testing.assert_allclose(rows["state_time"], [5.19, 5.29, 5.39, 5.49])
        np.testing.assert_allclose(rows[f"{UP}/source_pts_s"], [5.22, 5.32, 5.42, 5.52])
        np.testing.assert_allclose(rows[f"{UP}/skew_ms"], 20)
        data = read_lerobot(subsets / "validation")
        self.assertEqual(data.episodes[0].source_episode, 9)
        self.assertEqual(data.meta["splits"], {"validation": "0:1"})
        self.assertEqual(data.meta["control_mode"], "position")
        self.assertEqual(data.meta["calibration"], load_info(self.source)["calibration"])
        with self.assertRaises(ValueError):
            convert(train, self.root / "causal.h5", to="hdf5")
        report = convert(train, self.root / "nearest.h5", to="hdf5", alignment="nearest")
        self.assertEqual(report["details"][0]["cameras"][UP]["future_frames"], 4)

    def test_missing_marker_cannot_erase_original_clock(self):
        (self.source / META).unlink()
        out = self.root / "subsets"
        with self.assertRaisesRegex(ValueError, "conversion metadata"):
            export_subsets(self.source, out, self.plan)
        self.assertFalse(out.exists())
