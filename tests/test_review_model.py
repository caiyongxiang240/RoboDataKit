"""Review event mapping and content identity, independent of video codecs."""

from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from robodatakit.review import prepare_review
from robodatakit.trajectory import TrajectoryMonitor


def replay():
    return dict(
        episode=3,
        fps=10,
        tolerance=0.2,
        frames=[0, 2, 3, 4, 5],
        times=[0.0, 0.2, 0.3, 0.4, 0.5],
        axes=["arm", "wrist"],
        action_axes=["x", "y", "grip"],
        q=[[0, 0], [1, 0], [2, 0], [3, 0], [3, 0]],
        u=[[0, 0, 0], [0, 0, 0], [0, 0, -1], [0, 0, -1], [0, 0, -1]],
        v=[None, None, [10, 0], [10, 0], [0, 0]],
        a=[None, None, [0, 0], [-100, 0], None],
        du=[None, None, [0, 0, -1], [0, 0, 0], [0, 0, 0]],
    )


def flag(**changes):
    result = dict(
        rule="joint_speed", detail="speed", episode=3, frame=3, slot=2, axes=[0], values=[10], limits=[5]
    )
    result.update(changes)
    return result


class ReviewModel(unittest.TestCase):
    def test_monitor_flags_chronology_after_gap_and_idle_flush(self):
        data = replay()
        config = dict(
            max_speed=5,
            max_acceleration=50,
            max_action_step=0.5,
            idle_speed=[None, 0.1],
            idle_range=[None, 0.05],
            idle_seconds=0.25,
        )
        info = {"fps": 10, "features": {"observation.state": {"shape": [2]}, "action": {"shape": [3]}}}
        flags = []

        def collect(rule, detail, **payload):
            flags.append(dict(rule=rule, detail=detail, **payload))

        monitor = TrajectoryMonitor(config, info, 0.2, collect)
        for i, frame in enumerate(data["frames"]):
            monitor.push(
                {
                    "observation.state": data["q"][i],
                    "action": data["u"][i],
                    "timestamp": data["times"][i],
                },
                dict(file="fixture", episode=3, frame=frame, slot=i),
            )
        monitor.reset()
        result = prepare_review(data, config, flags)
        json.dumps(result, allow_nan=False)
        events = result["events"]
        self.assertEqual([e["frame"] for e in events], [2, 3, 3, 4, 4])
        self.assertEqual(len({e["id"] for e in events}), 5)
        idle = events[0]  # Reported last by the monitor but started first.
        self.assertEqual(idle["rule"], "stationary_segment")
        self.assertEqual((idle["slot"], idle["end_slot"], idle["end_frame"]), (1, 4, 5))
        self.assertEqual((idle["start_s"], idle["end_s"]), (0.2, 0.5))
        self.assertEqual((idle["axis_names"], idle["values"], idle["limits"]), (["wrist"], [0], [0.05]))
        jump = next(e for e in events if e["rule"] == "action_jump")
        self.assertEqual((jump["axes"], jump["axis_names"], jump["values"]), ([2], ["grip"], [-1]))
        acc = next(e for e in events if e["rule"] == "joint_acceleration")
        self.assertEqual((acc["frame"], acc["end_frame"], acc["slot"], acc["end_slot"]), (4, 4, 3, 3))
        self.assertAlmostEqual(acc["values"][0], -100)
        self.assertEqual(prepare_review(data, config, reversed(flags)), result)

    def test_group_axes_but_keep_neighboring_frames_and_rules_separate(self):
        flags = [flag(axes=[1], values=[-7], limits=[6]), flag(), flag(frame=4, slot=3)]
        cfg = dict(max_speed=[5, 6])
        result = prepare_review(replay(), cfg, flags)
        first, second = result["events"]
        self.assertEqual((first["axes"], first["axis_names"]), ([0, 1], ["arm", "wrist"]))
        self.assertEqual((first["values"], first["limits"]), ([10, -7], [5, 6]))
        self.assertNotEqual(first["id"], second["id"])
        self.assertEqual(result, prepare_review(replay(), cfg, flags[::-1]))
        with self.assertRaises(ValueError):
            prepare_review(replay(), cfg, [flag(), flag(values=[-10])])

    def test_stationary_scalar_limit_and_inclusive_endpoints(self):
        idle = dict(
            rule="stationary_segment",
            episode=3,
            frame=4,
            slot=3,
            end_frame=5,
            axes=[0, 1],
            span=[0.02, 0],
        )
        config = dict(idle_speed=1, idle_range=0.04, idle_seconds=0.1)
        (event,) = prepare_review(replay(), config, [idle])["events"]
        self.assertEqual(event["values"], [0.02, 0])
        self.assertEqual(event["limits"], [0.04, 0.04])
        self.assertEqual((event["start_s"], event["end_s"]), (0.4, 0.5))

    def test_no_silent_retargeting_of_missing_or_misidentified_frames(self):
        for bad in [
            flag(slot=3),
            flag(slot=2.0),
            flag(frame=1),
            flag(episode=2),
            flag(axes=[2]),
            flag(rule="stationary_segment", frame=0, slot=0, end_frame=2, span=[0]),
            flag(rule="stationary_segment", end_frame=8, span=[0]),
            flag(rule="stationary_segment", end_frame=2, span=[0]),
        ]:
            with self.subTest(flag=bad), self.assertRaises(ValueError):
                prepare_review(replay(), {"idle_range": 1}, [bad])
        data = replay()
        data["frames"][1] = data["frames"][2]
        with self.assertRaises(ValueError):
            prepare_review(data, {}, [])

    def test_identity_excludes_display_and_follows_data_and_video(self):
        data = replay()
        data["cameras"] = [
            dict(
                key=name,
                start=0,
                stop=1,
                source_id=name + "-file",
                pts=data["times"].copy(),
                images=["jpeg"] * 5,
            )
            for name in ("up", "side")
        ]
        cfg = dict(max_speed=5, max_action_step=0.5)
        original = deepcopy(data)
        result = prepare_review(data, cfg, [flag()])
        self.assertEqual(data, original)
        self.assertRegex(result["run_id"], r"^[0-9a-f]{64}$")
        with patch("robodatakit.review.RULE_VERSION", "next-rule-version"):
            self.assertNotEqual(prepare_review(data, cfg, [flag()])["run_id"], result["run_id"])
        data["width"] = 720
        data["cameras"].reverse()
        data["cameras"][0]["images"] = ["resized"] * 5
        self.assertEqual(prepare_review(data, dict(reversed(list(cfg.items()))), [flag()]), result)
        for key, value in (("q", 5), ("u", 1), ("v", 11), ("a", 3), ("du", 2)):
            changed = deepcopy(data)
            changed[key][2][0] = value
            with self.subTest(field=key):
                self.assertNotEqual(prepare_review(changed, cfg, [flag()])["run_id"], result["run_id"])
        for key, value in (
            ("key", "front"),
            ("source_id", "replacement"),
            ("start", 0.1),
            ("stop", 1.1),
            ("pts", [0.0, 0.2, None, 0.4, 0.5]),
        ):
            changed = deepcopy(data)
            changed["cameras"][0][key] = value
            with self.subTest(camera_field=key):
                self.assertNotEqual(prepare_review(changed, cfg, [flag()])["run_id"], result["run_id"])
        cfg["max_speed"] = 4
        updated = prepare_review(data, cfg, [flag(limits=[4])])
        self.assertNotEqual(updated["run_id"], result["run_id"])
        self.assertNotEqual(updated["events"][0]["id"], result["events"][0]["id"])
        self.assertEqual(result["config"]["max_speed"], 5)
        del data["cameras"][0]["source_id"]
        with self.assertRaises(ValueError):
            prepare_review(data, cfg, [])

    def test_no_ten_example_truncation(self):
        data = replay()
        data.update(frames=list(range(25)), times=[i / 10 for i in range(25)])
        for field in ("q", "u", "v", "a", "du"):
            data[field] = data[field] * 5
        flags = [flag(frame=i, slot=i) for i in range(1, 25)]
        review = prepare_review(data, {"max_speed": 5}, flags)
        self.assertEqual([e["frame"] for e in review["events"]], list(range(1, 25)))
        self.assertEqual(prepare_review(data, {}, [])["events"], [])
