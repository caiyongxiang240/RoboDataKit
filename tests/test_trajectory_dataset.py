"""Exercise delayed inputs and negative controls through the published LeRobot files."""

from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from robodatakit.clean_tables import DATA, save_json
from robodatakit.cli import main
from robodatakit.scenario import ACTIONS, Scenario
from robodatakit.scenario_async import run_latency
from robodatakit.scenario_sensor import motion_csv
from robodatakit.scenario_timing import Timing
from robodatakit.trajectory_alignment import FRONT, STATE
from robodatakit.trajectory_dataset import SIDECAR, build_trajectories, open_trajectories

EXTRAS = all(find_spec(name) for name in ("av", "pandas", "PIL"))


@unittest.skipUnless(EXTRAS, "install the convert extra for LeRobot video")
class TrajectoryDatasetTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.plan = self.root / "sources.json"
        self.out = self.root / "dataset"
        self.sidecar = self.out / SIDECAR
        self.timing = Timing(
            rgb_hz=30,
            depth_hz=10,
            rgb_delay_ms=25,
            depth_delay_ms=75,
            inference_ms=100,
            command_ms=40,
            arrival_overrides=[("rgb", 3, 175)],
        )
        self.sources = []
        for i, distance in enumerate((2.8, 3.2, 3.6)):
            scene = Scenario(distance=distance, duration=0.8, outages=((0.2, 0.4, "rgb"),))
            trace = run_latency(scene, self.timing)
            save_json(self.root / f"t{i}.json", trace)
            self.sources.append(dict(trace=f"t{i}.json", session=f"room-{i}"))
        save_json(self.plan, dict(sources=self.sources))

    def read(self, name):
        return json.loads((self.sidecar / name).read_text(encoding="utf-8"))

    def test_cli_round_trip_and_training_boundary(self):
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(
                main(
                    [
                        "trajectory-build",
                        str(self.plan),
                        "--output",
                        str(self.out),
                        "--history",
                        "2",
                        "--horizon",
                        "3",
                    ]
                ),
                0,
            )
        summary = json.loads(output.getvalue())
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(
                main(["trajectory-verify", str(self.out), "--version", summary["version"]]), 0
            )
        self.assertEqual(summary, json.loads(output.getvalue()))
        self.assertGreater(summary["alignment"]["rgb"]["capture_only_unavailable"], 0)
        self.assertEqual(summary["alignment"]["rgb"]["unavailable"], 0)
        self.assertGreater(summary["commands"]["pending"], 0)
        with self.assertRaisesRegex(ValueError, "version"):
            open_trajectories(self.out, version="0" * 64)
        data = open_trajectories(self.out)
        train = list(data.samples())
        self.assertEqual(len(train), summary["splits"]["train"]["windows"])
        self.assertEqual(len(list(data.samples("validation"))), summary["windows"] - len(train))
        self.assertEqual(train[0][FRONT].shape, (2, 3, 120, 160))
        self.assertEqual(train[0]["action"].shape, (3, 3))
        self.assertEqual(data.dataset.meta["action"]["names"], list(ACTIONS))
        self.assertEqual(data.dataset.meta["state"]["names"], list(STATE))
        stats = data.train_stats["observation.state"]
        self.assertEqual(stats["count"], [len(train)])
        states = np.stack([s["observation.state"][-1] for s in train]).astype(float)
        np.testing.assert_allclose(stats["mean"], states.mean(0), atol=1e-12)
        self.assertNotEqual(
            stats["mean"],
            json.loads((self.out / "meta/stats.json").read_text())["observation.state"]["mean"],
        )

    def test_clock_and_values_follow_actual_decisions(self):
        build_trajectories(self.plan, self.out)
        data = open_trajectories(self.out)
        episode = data.dataset.episodes[0]
        ledger = pq.read_table(self.sidecar / "frames.parquet").to_pylist()[: len(episode.time)]
        first = self.read("manifest.json")["sources"][0]
        source = next(r["trace"] for r in self.sources if r["session"] == first["session"])
        trace = json.loads((self.root / source).read_text())
        self.assertEqual(ledger[0]["rgb"], 1)
        self.assertIsNone(ledger[0]["depth"])
        self.assertEqual(ledger[0]["start"], 200)
        self.assertEqual(ledger[1]["start"], 600)
        self.assertEqual(ledger[1]["rgb"], 5)
        self.assertEqual(ledger[1]["depth"], 1)
        self.assertAlmostEqual(episode.time[1], 1 / 15)
        self.assertAlmostEqual(episode.state[1, -1], 2 / 15)
        self.assertEqual(ledger[1]["depth_available"], 525)
        self.assertEqual(ledger[1]["apply"], 1020)
        # RGB is masked at decision 2. The new depth reading can still sustain the track.
        self.assertEqual(ledger[2]["rgb_status"], "masked")
        self.assertFalse(list(episode.cameras[FRONT].frames())[2][1].any())
        self.assertEqual(episode.state[2, list(STATE).index("rgb_present")], 0)
        self.assertEqual(episode.state[2, list(STATE).index("depth_valid")], 1)
        for i, row in enumerate(ledger):
            self.assertEqual(ACTIONS[episode.action[i].argmax()], trace["decisions"][i]["action"])
            for channel in ("rgb", "depth"):
                if row[channel] is not None:
                    self.assertLessEqual(row[channel + "_capture"], row[channel + "_available"])
                    self.assertLessEqual(row[channel + "_available"], row["start"])

    def test_changing_future_actions_cannot_change_the_input_prefix(self):
        # The policies agree through decision 1. Later commands change the trajectory.
        outputs = []
        for index, activity in enumerate(("wait", "wander")):

            def choose(obs, history):
                return "approach" if len(history) < 2 else activity

            trace = run_latency(Scenario(distance=2.8, duration=0.8), self.timing, policy=choose)
            save_json(self.root / "t0.json", trace)
            path = self.root / f"alternate-{index}"
            build_trajectories(self.plan, path)
            records = json.loads((path / SIDECAR / "manifest.json").read_text())["sources"]
            split = next(r["split"] for r in records if r["session"] == "room-0")
            outputs.append(next(open_trajectories(path).samples(split)))
        a, b = outputs
        for key in (FRONT, "observation.state", "observation_mask"):
            np.testing.assert_array_equal(a[key], b[key])
        self.assertFalse(np.array_equal(a["action"], b["action"]))

    def test_damaged_trace_and_changed_session_fail_verification(self):
        build_trajectories(self.plan, self.out)
        path = self.sidecar / "000000.json.gz"
        raw = path.read_bytes()
        path.write_bytes(raw[:-8])
        with self.assertRaisesRegex(ValueError, "damaged"):
            open_trajectories(self.out)
        path.write_bytes(raw)
        manifest = self.read("manifest.json")
        manifest["sources"][0]["session"] = "renamed"
        save_json(self.sidecar / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "version"):
            open_trajectories(self.out)

    def test_future_packet_and_duplicate_rejected_before_publication(self):
        path = self.root / "t0.json"
        trace = json.loads(path.read_text())
        trace["decisions"][0]["rgb"] = 2  # Captured at start, delivered later.
        save_json(self.root / "future.json", trace)
        for extra, message in [("future.json", "unavailable"), ("copy.json", "duplicate")]:
            (self.root / "copy.json").write_bytes(path.read_bytes())
            save_json(self.plan, dict(sources=[*self.sources, dict(trace=extra, session="other")]))
            with self.assertRaisesRegex(ValueError, message):
                build_trajectories(self.plan, self.out)
            self.assertFalse(self.out.exists())

    def test_changes_to_future_indices_clocks_and_training_values_fail(self):
        build_trajectories(self.plan, self.out)
        for path, key, message in [
            (self.sidecar / "windows.parquet", "history", "history"),
            (self.sidecar / "frames.parquet", "rgb_available", "timing"),
            (self.out / DATA, "observation.state", "statistics|mismatch"),
        ]:
            with self.subTest(key=key):
                original = pq.read_table(path)
                rows = original.to_pylist()
                if key == "history":
                    rows[0][key][-1] = 1
                elif key == "rgb_available":
                    rows[0][key] = rows[0]["start"] + 1
                else:
                    rows[0][key][2] = rows[1][key][2] + 1
                pq.write_table(pa.Table.from_pylist(rows, schema=original.schema), path)
                with self.assertRaisesRegex(ValueError, message):
                    open_trajectories(self.out)
                pq.write_table(original, path)
        stats = self.read("train_stats.json")
        stats["action"]["mean"][0] += 1
        save_json(self.sidecar / "train_stats.json", stats)
        with self.assertRaisesRegex(ValueError, "training statistics"):
            open_trajectories(self.out)

    def test_measured_gait_can_be_replayed_without_original_paths(self):
        csv = self.root / "motion.csv"
        csv.write_text(
            "gx,gy,gz,nj1,nj2,head_joint\n" + "".join(f"0,0,-1,0,0,{i * 0.001}\n" for i in range(25))
        )
        trace = run_latency(Scenario(distance=2.8, duration=0.8), motion=motion_csv(csv))
        save_json(self.root / "t0.json", trace)
        self.sources[0]["motion"] = csv.name
        save_json(self.plan, dict(sources=self.sources))
        result = build_trajectories(self.plan, self.out)
        csv.unlink()
        self.assertEqual(open_trajectories(self.out).summary, result)
        path = next(self.sidecar.glob("*.npy"))
        np.save(path, np.zeros((25, 5)))
        with self.assertRaisesRegex(ValueError, "motion_sha256"):
            open_trajectories(self.out)

    def test_failed_readback_never_publishes_or_replaces_files(self):
        with patch(
            "robodatakit.trajectory_dataset.open_trajectories", side_effect=ValueError("readback")
        ):
            with self.assertRaisesRegex(ValueError, "readback"):
                build_trajectories(self.plan, self.out)
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.root.glob(".robodatakit-*")))
        self.out.write_text("keep")
        with self.assertRaises(FileExistsError):
            build_trajectories(self.plan, self.out)
        self.assertEqual(self.out.read_text(), "keep")

    @unittest.skipUnless(
        find_spec("lerobot") and find_spec("datasets"), "requires the LeRobot dataset reader"
    )
    def test_native_lerobot_opens_both_splits(self):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        summary = build_trajectories(self.plan, self.out)
        native = LeRobotDataset(
            "robodatakit/trajectories", root=self.out, video_backend="pyav", return_uint8=True
        )
        data = open_trajectories(self.out)
        self.assertEqual(len(native), summary["windows"])
        offset = 0
        for i, ep in enumerate(data.dataset.episodes):
            for j, (_, rgb) in enumerate(ep.cameras[FRONT].frames()):
                row = native[offset + j]
                self.assertEqual((int(row["episode_index"]), int(row["frame_index"])), (i, j))
                np.testing.assert_array_equal(ep.state[j], row["observation.state"].numpy())
                np.testing.assert_array_equal(ep.action[j], row["action"].numpy())
                np.testing.assert_array_equal(rgb.transpose(2, 0, 1), row[FRONT].numpy())
            offset += len(ep.time)
