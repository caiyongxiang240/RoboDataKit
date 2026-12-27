"""Check rolling distributions, incident boundaries, reviews and release transitions."""

from contextlib import closing, redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from robodatakit.batch_store import atomic_json, digest
from robodatakit.cli import main
from robodatakit.deployment import signature
from robodatakit.feedback import iterate, load_monitor
from robodatakit.feedback_capture import read_capture, review, reviewed
from robodatakit.feedback_drift import FORMAT, Window, channels, fit, psi, read_profile

A = "a" * 64
B = "b" * 64
SCHEMA = dict(cameras=["side"], rgb_shape=[1, 3, 1, 2], history=2, state_dim=1, horizon=2, action_dim=1)


def reference(version=A):
    fields = {key: fit([0] * 6, 3) for key in channels(SCHEMA)}
    result = dict(
        format=FORMAT, release=version, stream_id="f" * 64, backend="onnx", samples=6, channels=fields
    )
    return dict(result, id=digest(result))


def release(version=A, model="mlp"):
    data = dict(schema=SCHEMA, id=version, stream_id="f" * 64, model=model)
    inputs, output = signature(data)
    return SimpleNamespace(
        manifest=data,
        inputs=inputs,
        output=output,
        predict=Mock(side_effect=lambda d: np.repeat(d["state"][:, -1:], 2, axis=1)),
    )


class Distribution(unittest.TestCase):
    def test_reference_cuts_and_zero_counts(self):
        self.assertEqual(fit([0, 0, 0, 0, 0, 1], 3)["counts"], [5, 1])
        self.assertEqual(fit([1, 2, 3, 4], 2), dict(edges=[2.5], counts=[2, 2]))
        self.assertEqual(psi([0, 6, 0], [0, 6, 0]), 0)
        self.assertAlmostEqual(psi([0, 24, 0], [0, 0, 6]), 5.652408192866332)
        with self.assertRaises(ValueError):
            fit([0, np.nan], 2)

    def test_sliding_counts_persistence_and_rearming(self):
        window = Window(reference(), SCHEMA, size=2, threshold=1, persistence=2)
        normal = [0, 0, 0]
        shift = [0, 0, 10]
        self.assertEqual(window.update(normal), ({}, []))
        self.assertEqual(window.update(normal)[1], [])
        self.assertEqual(window.update(shift)[1], [])
        self.assertEqual(window.update(shift)[1], ["brightness_0"])
        self.assertEqual(window.update(shift)[1], [])
        window.update(normal)
        window.update(normal)
        self.assertEqual(window.update(shift)[1], [])
        self.assertEqual(window.update(shift)[1], ["brightness_0"])
        window.reset()
        self.assertEqual(window.update(shift), ({}, []))

    def test_release_specific_reference_cannot_be_swapped_or_edited(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "profile.json"
            atomic_json(path, reference())
            for version, backend in ((B, "onnx"), (A, "tensorrt")):
                with self.assertRaises(ValueError):
                    read_profile(path, release(version).manifest, backend)
            atomic_json(path, dict(reference(), samples=999))
            with self.assertRaises(ValueError):
                read_profile(path, release().manifest, "onnx")


@unittest.skipUnless(find_spec("prometheus_client"), "Requires the feedback extra")
class Monitoring(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.inbox = self.root / "inbox"
        self.profile = self.root / "profile.json"
        atomic_json(self.profile, reference())
        self.a, self.b = release(), release(B)
        loader = patch(
            "robodatakit.feedback.load_release", side_effect=lambda _, v, **kw: {A: self.a, B: self.b}[v]
        )
        loader.start()
        self.addCleanup(loader.stop)

    def monitor(self, **options):
        return load_monitor(self.root, A, self.profile, self.inbox, session="session-1", **options)

    def send(self, monitor, t, value=0, bright=0):
        image = np.full((1, 2, 3), bright, np.uint8)
        result = monitor.observe(
            t, np.asarray([value], np.float32), {"side": image}, camera_stamps={"side": t - 1}
        )
        image.fill(255)
        return result

    def capture(self):
        with closing(self.monitor(jump=1, before=1, after=2)) as monitor:
            for i, x in enumerate([0, 0, 0, 2, 4, 4, 4], 1):
                self.send(monitor, i, x)
        (folder,) = list(self.inbox.iterdir())
        return folder.name

    def test_recovered_window_merges_triggers_and_owns_sensor_bytes(self):
        record, arrays = read_capture(self.inbox, self.capture())
        self.assertEqual(record["trigger"], 1)
        self.assertEqual(record["additional"], [[2, "action_jump"]])
        self.assertEqual(record["end"], "complete")
        self.assertEqual(arrays["stamps"].tolist(), [3, 4, 5, 6])
        self.assertEqual(arrays["camera_stamps"].ravel().tolist(), [2, 3, 4, 5])
        self.assertFalse(arrays["rgb"].any())
        self.assertNotIn("action", arrays)
        self.assertEqual(arrays["state"][:, 0, 0].tolist(), [0, 0, 2, 4])

    def test_one_stable_excursion_produces_one_clip(self):
        with closing(self.monitor(window=3, persistence=2, threshold=1, before=2, after=1)) as monitor:
            for i in range(1, 14):
                self.send(monitor, i, bright=64)
        (folder,) = list(self.inbox.iterdir())
        event, arrays = read_capture(self.inbox, folder.name)
        self.assertEqual(event["drift"], ["brightness_0"])
        self.assertEqual(arrays["stamps"].tolist(), [3, 4, 5, 6])

    def test_invalid_or_failed_decisions_clear_history_and_close_the_clip(self):
        with closing(self.monitor(latency_ms=5)) as monitor:
            self.assertIsNone(self.send(monitor, 1))
            with patch("robodatakit.feedback.perf_counter_ns", side_effect=[0, 6_000_000]):
                self.assertIsNotNone(self.send(monitor, 2))
            self.assertIsNone(self.send(monitor, 2))
            self.assertIsNone(self.send(monitor, 3))
            self.assertIsNone(self.send(monitor, 4, np.nan))
            self.assertIsNone(self.send(monitor, 5))
            self.a.predict.side_effect = RuntimeError("backend stopped")
            self.assertIsNone(self.send(monitor, 6))
            for reason in ("out_of_order", "invalid", "inference"):
                self.assertEqual(
                    monitor.metrics.registry.get_sample_value(
                        "robodatakit_rejections_total", {"reason": reason}
                    ),
                    1,
                )
        (folder,) = list(self.inbox.iterdir())
        event, arrays = read_capture(self.inbox, folder.name)
        self.assertEqual(event["end"], "out_of_order")
        self.assertEqual(event["reason"], "latency")
        self.assertEqual(len(arrays["stamps"]), 1)

    def test_activation_failure_preserves_policy_and_success_resets_history(self):
        profile = self.root / "another.json"
        atomic_json(profile, reference(B))
        with closing(self.monitor()) as monitor:
            self.send(monitor, 1)
            with self.assertRaises(ValueError):
                monitor.switch(B, self.profile, expected_version=A)
            self.assertEqual(self.send(monitor, 2)["version"], A)
            monitor.switch(B, profile, expected_version=A)
            with self.assertRaisesRegex(ValueError, "inactive"):
                monitor.switch(A, self.profile, expected_version=A)
            self.assertIsNone(self.send(monitor, 3))
            self.assertEqual(self.send(monitor, 4)["version"], B)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.send(monitor, 5)

    def test_only_aligned_expert_commands_can_be_used_and_receipts_are_immutable(self):
        key = self.capture()
        approval = dict(
            capture=key,
            decision="approve",
            reviewer="reviewer",
            split="train",
            stamps=[3, 4, 5, 6],
            action=[[1], [2], [3], [4]],
        )
        self.assertEqual(list(reviewed(self.inbox, self.a.manifest)), [])
        for invalid in (
            dict(stamps=[3, 4, 5, 7]),
            dict(action=[[1]]),
            dict(action=[[float("nan")]] * 4),
            dict(split="test"),
            dict(reviewer=" "),
        ):
            with self.assertRaises(ValueError):
                review(self.inbox, dict(approval, **invalid))
        receipt = review(self.inbox, approval)
        with self.assertRaises(FileExistsError):
            review(self.inbox, approval)
        (clip,) = list(reviewed(self.inbox, self.a.manifest))
        self.assertEqual(clip["review_id"], receipt["id"])
        np.testing.assert_array_equal(clip["action"], approval["action"])
        self.assertNotIn("prediction", clip)
        self.assertEqual(list(reviewed(self.inbox, self.b.manifest)), [])
        atomic_json(self.inbox / key / "review.json", dict(receipt, id=B))
        with self.assertRaisesRegex(ValueError, "review digest"):
            list(reviewed(self.inbox, self.a.manifest))

    def test_cli_inspection_and_rejection_and_payload_corruption(self):
        key = self.capture()
        decision = self.root / "decision.json"
        atomic_json(decision, dict(capture=key, decision="reject", reviewer="tester"))
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(["feedback-inspect", str(self.inbox), key]), 0)
        self.assertEqual(json.loads(output.getvalue())["stamps"], [3, 4, 5, 6])
        with redirect_stdout(StringIO()):
            self.assertEqual(main(["feedback-review", str(self.inbox), str(decision)]), 0)
        self.assertEqual(list(reviewed(self.inbox, self.a.manifest)), [])
        (self.inbox / key / "trajectory.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "trajectory changed"):
            read_capture(self.inbox, key)
        with self.assertRaises(ValueError):
            read_capture(self.inbox, "../incident")

    def test_full_queue_does_not_block_predictions_or_hide_a_lost_clip(self):
        started, finish = Event(), Event()

        def block(*args):
            started.set()
            finish.wait(5)

        with patch("robodatakit.feedback_capture._save", side_effect=block):
            monitor = self.monitor(jump=1, before=0, after=0)
            try:
                for i in range(1, 4):
                    self.send(monitor, i, i * 2)
                self.assertTrue(started.wait(3))
                for i in range(4, 7):
                    self.assertIsNotNone(self.send(monitor, i, i * 2))
            finally:
                finish.set()
                with self.assertRaisesRegex(RuntimeError, "incidents"):
                    monitor.close()
            self.assertEqual(
                monitor.metrics.registry.get_sample_value(
                    "robodatakit_rejections_total", {"reason": "capture_error"}
                ),
                1,
            )

    def test_rejected_candidate_is_never_exported(self):
        key = self.capture()
        review(self.inbox, dict(capture=key, decision="reject", reviewer="tester"))
        report = dict(id=B, parent_mae=0.5, candidate_mae=0.7, accepted=False)
        output = self.root / "rejected"
        output.mkdir()
        with (
            patch("robodatakit.feedback_train.adapt", return_value=report),
            patch("robodatakit.deploy_export.export_release") as export,
        ):
            decision = iterate(
                self.root / "store", A, source="run", stream="stream", inbox=self.inbox, output=output
            )
            export.assert_not_called()
        self.assertFalse(decision["accepted"])
        self.assertIsNone(decision["candidate"])
