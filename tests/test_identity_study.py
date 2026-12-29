"""Regress target enrollment, post-occlusion selection, independent scoring and replay."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
import gzip
from importlib.util import find_spec
from io import StringIO
import json
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from robodatakit.cli import main
from robodatakit.identity_policy import Follower, METHODS
from robodatakit.identity_replay import approach, outcome, score
from robodatakit.identity_scene import Crossing, detect_people, render
from robodatakit.identity_study import FORMAT, study, verify

REFERENCE = Path(__file__).resolve().parents[1] / "reference"
LEFT = [4, 5, 20, 32]


def detection(left, color=0, distance=2.0):
    return dict(
        box=[left, 5, left + 16, 32],
        score=0.8,
        feature=np.eye(2)[color],
        bearing_rad=0.1,
        range_m=distance,
    )


def event(t, actor):
    return dict(
        applied_s=t, actor=actor, correct=actor == 1, gap_m=1.1, action="approach" if actor else "wait"
    )


class TargetTests(unittest.TestCase):
    def test_reference_must_identify_one_person_once(self):
        policy = Follower("appearance")
        for objects in ([], [detection(45)], [detection(4), detection(5)]):
            with self.assertRaises(ValueError):
                policy.step(0, objects, reference_box=LEFT)
        choice, _ = policy.step(0, [detection(44, 1), detection(4)], reference_box=LEFT)
        self.assertEqual(choice.observation.track_id, 2)
        self.assertEqual(choice.state, "start")
        with self.assertRaises(ValueError):
            policy.step(1, [], reference_box=LEFT)
        with self.assertRaises(ValueError):
            Follower("oracle")

    def test_rebind_after_track_expiry_uses_the_reference(self):
        policy = Follower("appearance")
        policy.step(0, [detection(4), detection(60, 1)], reference_box=LEFT)
        for time, state, action in [(0.4, "lost", "wait"), (0.5, "search", "wander")]:
            choice, _ = policy.step(
                time,
                [detection(58, 1)],
            )
            self.assertEqual((choice.state, choice.action), (state, action))
        choice, boxes = policy.step(4, [detection(4, 1), detection(60)])
        self.assertEqual(choice.action, "approach")
        self.assertEqual(choice.observation.track_id, boxes[1]["track"])
        self.assertGreater(choice.observation.track_id, 2)

    def test_equal_reference_candidates_produce_no_approach(self):
        policy = Follower("appearance")
        policy.step(0, [detection(4), detection(60, 1)], reference_box=LEFT)
        choice, _ = policy.step(1, [detection(4), detection(60)])
        self.assertIsNone(choice.observation.track_id)

    def test_an_ambiguous_reference_cannot_replace_a_retired_track(self):
        policy = Follower("appearance")
        policy.step(0, [detection(4), detection(60)], reference_box=LEFT)
        choice, _ = policy.step(4, [detection(4)])
        self.assertIsNone(choice.observation.track_id)

    def test_switches_span_gaps_and_recovery_uses_an_inclusive_boundary(self):
        rows = [
            event(0, 1),
            event(0.5, None),
            event(1, 2),
            event(3.5, 1),
            event(4, None),
            event(7.001, 1),
            event(8, None),
        ]
        totals, changes, losses = score(rows)
        self.assertEqual([c["frame"] for c in changes], [2, 3])
        self.assertEqual([e["recovered"] for e in losses], [3, 5, None])
        self.assertEqual(totals["recovered"], 1)
        self.assertEqual(totals["unresolved"], 1)
        self.assertAlmostEqual(totals["recovery_rate"], 1 / 3)
        self.assertAlmostEqual(totals["band_s"], 1.999)
        self.assertIsNone(score([event(0, 1)])[0]["recovery_rate"])

    def test_one_wrong_identity_invalidates_an_otherwise_perfect_stop(self):
        good = event(0, 1)
        self.assertEqual(outcome([good] * 6), "verified")
        self.assertEqual(outcome([good] * 5 + [event(0, 2)]), "wrong_person")
        self.assertEqual(outcome([good] * 5 + [dict(good, gap_m=1.21)]), "false_stop")
        self.assertEqual(outcome([good] * 5), "timeout")

    def test_delay_matches_the_v26_calibration_and_all_counts_close(self):
        camera = json.loads((REFERENCE / "camera-detection.json").read_text())
        study = json.loads((REFERENCE / "identity-study.json").read_text())
        delay = ceil(camera["calibration"]["timing"]["p95_ms"])
        self.assertEqual(
            [r["value"] for r in study["comparisons"] if r["factor"] == "delay_ms"], [0, delay]
        )
        for row in study["methods"]:
            self.assertEqual(row["trials"], 48)
            self.assertEqual(
                sum(row[k] for k in ("verified", "wrong_person", "false_stop", "timeout")), 48
            )
        self.assertEqual([r["trials"] for r in study["returning_or_visible"]], [40] * 3)
        self.assertEqual([r["verified"] for r in study["departure"]], [0] * 3)

    def test_invalid_settings_and_failed_runs_do_not_publish(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "lab"
            for values in [[], [-1], [67], [1, 1], [False]]:
                with self.assertRaises(ValueError):
                    study(dest, delays=values)
            with patch("robodatakit.identity_study.approach", side_effect=ValueError("interrupted")):
                with self.assertRaisesRegex(ValueError, "interrupted"):
                    study(dest)
            self.assertEqual(list(Path(tmp).iterdir()), [])
            with self.assertRaises(FileExistsError):
                study(tmp)

    def test_video_command_attaches_labels_after_tracking_and_rejects_truncation(self):
        rgb = np.zeros((40, 64, 3), dtype=np.uint8)

        def model(image):
            self.assertIs(image, rgb)
            return [dict(box=LEFT, score=0.2)]

        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            root = Path(tmp)
            labels = root / "labels.json"
            out = root / "tracked.json"
            args = [
                "identity-track",
                "video.mp4",
                "--weights",
                "local.pth",
                "--labels",
                str(labels),
                "--output",
                str(out),
                "--hz",
                "25",
            ]
            mock_images = patch("robodatakit.identity_cli._images", return_value=[rgb, rgb])
            with mock_images, patch("robodatakit.perception_camera.SSDLite", return_value=model):
                labels.write_text("[[]]")
                self.assertEqual(main(args), 2)
                self.assertFalse(out.exists())
                truth = [[dict(id=i, box=LEFT)] for i in (91, 92)]
                labels.write_text(json.dumps(truth))
                self.assertEqual(main(args), 0)
                rows = json.loads(out.read_text())
                self.assertEqual([r["truth"] for r in rows], truth)
                self.assertEqual([r["predictions"][0]["track_id"] for r in rows], [1, 1])

    def test_score_command_preserves_its_input_and_existing_output(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            path, output = Path(tmp) / "frame.json", Path(tmp) / "score.json"
            data = [
                dict(
                    frame=i,
                    sequence="s",
                    truth=[dict(id=1, box=LEFT)],
                    predictions=[dict(box=LEFT, score=0.2, track_id=i + 1)],
                )
                for i in range(2)
            ]
            path.write_text(json.dumps(data))
            args = ["identity-score", str(path), "--hz", "25", "--output", str(output)]
            self.assertEqual(main(args), 0)
            self.assertEqual(json.loads(output.read_text())["summary"]["switches"], 1)
            self.assertEqual(main(args), 2)
            self.assertEqual(json.loads(path.read_text()), data)


@unittest.skipUnless(find_spec("PIL"), "requires Pillow")
class CrossingTests(unittest.TestCase):
    def test_foreground_distractor_remains_during_the_screen(self):
        scene = Crossing()
        self.assertEqual(len(detect_people(*render(scene, (0, 0, 0), 0)[:2])), 2)
        rgb, depth, owners = render(scene, (0, 0, 0), 2)
        self.assertEqual(len(detect_people(rgb, depth)), 1)
        self.assertEqual(set(np.unique(owners)), {0, 2})
        self.assertEqual(detect_people(rgb, np.zeros_like(depth)), [])

    def test_the_same_policy_cannot_read_the_scoring_mask(self):
        baseline = approach(Crossing(), "appearance")

        def relabel(*args):
            rgb, depth, labels = render(*args)
            return rgb, depth, np.where(labels, 3 - labels, 0)

        with patch("robodatakit.identity_replay.render", side_effect=relabel):
            changed = approach(Crossing(), "appearance")
        for key in ("sha256", "pose", "selected", "action", "control"):
            self.assertEqual([r[key] for r in baseline["frames"]], [r[key] for r in changed["frames"]])
        self.assertEqual(baseline["outcome"], "verified")
        self.assertEqual(changed["outcome"], "wrong_person")

    def test_departure_rejects_the_surviving_distractor(self):
        nearest, motion, appearance = [approach(Crossing("departure"), m) for m in METHODS]
        self.assertEqual(nearest["outcome"], "wrong_person")
        self.assertAlmostEqual(nearest["frames"][-1]["other_gap_m"], 1.1, delta=0.1)
        for run in (motion, appearance):
            self.assertEqual(run["outcome"], "timeout")
            self.assertEqual(run["summary"]["unresolved"], 1)
            self.assertTrue(all(r["selected"] is None for r in run["frames"][30:]))

    def test_screen_alone_changes_an_action_even_with_the_same_final_result(self):
        control = approach(Crossing("parallel"), "nearest")
        screen = approach(Crossing("partition"), "nearest")
        self.assertEqual(control["frames"][:30], screen["frames"][:30])
        self.assertEqual(screen["summary"]["wrong_commands"], 12)
        self.assertEqual([e["frame"] for e in screen["switches"]], [30, 42])
        self.assertEqual(control["outcome"], screen["outcome"])
        self.assertEqual(screen["outcome"], "verified")
        self.assertIsNone(control["summary"]["recovery_rate"])

    def test_physical_identity_can_survive_a_new_track_number(self):
        run = approach(Crossing("crossing"), "appearance")
        self.assertNotEqual(run["frames"][0]["selected"], run["frames"][-1]["selected"])
        self.assertFalse(run["switches"])
        self.assertEqual(run["summary"]["recovered"], 1)

    def test_delayed_steering_changes_the_next_view_and_replay_detects_changes(self):
        scene = Crossing("brief", side=-1)
        a, b = [approach(scene, "motion", delay_ms=d) for d in (0, 32)]
        self.assertEqual(a["frames"][0]["sha256"], b["frames"][0]["sha256"])
        self.assertNotEqual(a["frames"][2]["applied_pose"], b["frames"][2]["applied_pose"])
        for r in b["frames"]:
            self.assertAlmostEqual(r["applied_s"] - r["t"], 0.032)
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            path = Path(tmp) / "run.json.gz"
            record = dict(format=FORMAT, scene=asdict(scene), **b)
            path.write_bytes(gzip.compress(json.dumps(record).encode()))
            self.assertEqual(main(["identity-verify", str(path)]), 0)
            record["frames"][0]["selected"] = True
            path.write_bytes(gzip.compress(json.dumps(record).encode()))
            with self.assertRaisesRegex(ValueError, "differs"):
                verify(path)
