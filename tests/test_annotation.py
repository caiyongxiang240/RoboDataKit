"""Exercise the proposal, evidence, signed-off labels and source checks independently."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from robodatakit.annotation import annotate, finalize, summarize
from robodatakit.annotation_labels import observations, propose, validate_labels
from robodatakit.clean_tables import MAP
from robodatakit.cli import main


def _row(i, phase="hold", y=430, obj="held", anomaly="none"):
    return dict(
        frame=i,
        phase=phase,
        box=[200, 100, 400, y] if y else None,
        object=obj,
        anomaly=anomaly,
        note="cue",
    )


class Evidence(unittest.TestCase):
    def setUp(self):
        self.rows = [_row(0, "approach", 800, "supported"), _row(1, "lift"), _row(2), _row(3)]
        self.times = [0, 0.1, 0.2, 0.3]

    def test_dense_observations_preserve_hold_duration(self):
        labels = propose("cube", self.rows, self.times, {})
        self.assertEqual(labels["outcome"], "success")
        self.assertEqual(labels["evidence"], [0, 1, 3])
        for change in [
            dict(box=None),
            dict(object="obscured"),
            dict(anomaly="collision"),
            dict(phase="release"),
        ]:
            rows = deepcopy(self.rows)
            rows[2].update(change)
            self.assertEqual(propose("cube", rows, self.times, {})["outcome"], "unknown")
        self.assertEqual(propose("cube", self.rows, [0, 0.1, 0.12, 0.17], {})["outcome"], "unknown")
        self.assertEqual(propose("cube", self.rows[:1], [0], {})["outcome"], "unknown")

    def test_release_between_keyframes_is_not_a_slip(self):
        rows = self.rows[:2] + [_row(4, y=790), _row(7, y=790)]
        times = [i / 10 for i in range(8)]
        result = propose("cube", rows, times, {})
        self.assertEqual(result["outcome"], "failure")
        flag = result["anomalies"][0]
        self.assertEqual((flag["kind"], flag["start"], flag["end"]), ("slip", 1, 4))
        result = propose("cube", rows, times, {3: "release"})
        self.assertEqual(result["outcome"], "unknown")
        self.assertEqual(result["anomalies"], [])
        rows[2:] = [_row(4), _row(7)]
        self.assertEqual(propose("cube", rows, times, {5: "release"})["outcome"], "unknown")

    def test_consecutive_anomalies_and_missed_grasp(self):
        rows = [
            _row(i, y=800, obj="supported", anomaly=k)
            for i, k in enumerate(("none", "stall", "stall", "miss"))
        ]
        flags = propose("cube", rows, [0, 0.3, 0.6, 0.9], {})
        self.assertEqual(flags["outcome"], "failure")
        self.assertEqual(
            [(x["kind"], x["start"], x["end"]) for x in flags["anomalies"]],
            [("stall", 1, 2), ("miss", 3, 3)],
        )
        validate_labels(flags, 4)

    def test_invalid_evidence_never_becomes_a_proposal(self):
        answer = dict(
            task="lift",
            target="object",
            F0=dict(phase="lift", object="held", anomaly="none", note="cue"),
        )
        keys = [{"frame": 0}]
        for box in ([1, 2, 1, 4], [1, 2, 8, 1001], [0, 0, 1, True], [0, 0, float("nan"), 3], {}):
            with self.assertRaises(ValueError):
                observations(answer, keys, [box])
        for bad in (dict(answer, F1=answer["F0"]), dict(answer, F0=dict(answer["F0"], phase="fly"))):
            with self.assertRaises(ValueError):
                observations(bad, keys, [None])


@unittest.skipUnless(all(find_spec(k) for k in ("av", "PIL", "pandas")), "requires convert extras")
class Annotation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from examples.make_annotation_demo import make_annotation_demo

        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name) / "demo"
        make_annotation_demo(cls.folder)
        cls.robot = cls.folder / "robot"
        cls.path = cls.folder / "slip/draft.json"
        with patch("robodatakit.vlm.infer", side_effect=AssertionError("unexpected model call")):
            cls.draft = annotate(cls.robot, cls.path.parent, episode=1, fixture=True)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.review = self.tmp / "review.json"
        self.result = self.tmp / "result.json"
        self.doc = dict(
            schema="robodatakit.annotation-review/1",
            draft_id=self.draft["id"],
            reviewer="tester",
            note="",
            decision="accepted",
            labels=deepcopy(self.draft["labels"]),
        )

    def save(self, **changes):
        self.review.write_text(json.dumps(dict(self.doc, **changes)))

    def test_fixture_and_final_cli(self):
        self.assertEqual(self.draft["backend"], "fixture")
        self.assertEqual(self.draft["labels"]["outcome"], "failure")
        self.assertEqual([r["frame"] for r in self.draft["keyframes"]], [0, 4, 7, 14, 20, 29, 34, 39])
        self.assertEqual(self.draft["source"]["origin_episode"], [1] * 40)
        self.assertIn("application/json", (self.path.parent / "review.html").read_text())
        self.save()
        args = [
            "finalize-annotation",
            str(self.robot),
            "--draft",
            str(self.path),
            "--review",
            str(self.review),
            "--output",
            str(self.result),
        ]
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            self.assertEqual(main(args), 0)
            self.assertEqual(main(args), 2)
        self.assertEqual(summarize([self.result])["accepted"], 1)
        with self.assertRaises(ValueError):
            summarize([self.result, self.result])

    def test_edit_boundaries_and_compare(self):
        for p, start in zip(self.doc["labels"]["phases"], [0, 10, 16, 26]):
            p["start"] = start
        self.save(decision="edited", note="timing")
        result = finalize(self.path, self.review, self.result, dataset=self.robot)
        self.assertEqual(result["comparison"]["matching_frames"], 37)
        self.assertAlmostEqual(result["comparison"]["boundary_mae_s"], 0.1, places=6)
        self.assertEqual(summarize([self.result])["edit_fraction"], 1)

    def test_rejection_has_no_label(self):
        self.save(decision="rejected", note="occluded")
        doc = finalize(self.path, self.review, self.result, dataset=self.robot)
        self.assertIsNone(doc["labels"])
        self.assertIsNone(doc["comparison"])
        self.assertIsNone(summarize([self.result])["outcome_agreement"])

    def test_stale_or_dishonest_review_is_rejected(self):
        orig = self.doc["labels"]
        for change in [
            dict(decision="pending"),
            dict(reviewer=""),
            dict(decision="rejected"),
            dict(decision="edited", note="no changes"),
            dict(draft_id="wrong"),
            dict(labels=dict(orig, task="different")),
        ]:
            self.save(**change)
            with self.assertRaises(ValueError):
                finalize(self.path, self.review, self.result)
        for change in [
            dict(evidence=[0, 40]),
            dict(evidence=[0, True]),
            dict(phases=[]),
            dict(anomalies=orig["anomalies"] * 2),
            dict(phases=[dict(start=1, phase="close")]),
        ]:
            self.save(decision="edited", note="edit", labels=dict(orig, **change))
            with self.assertRaises(ValueError):
                finalize(self.path, self.review, self.result)
        self.save()
        changed = self.tmp / "draft.json"
        changed.write_text(json.dumps(dict(self.draft, model="other")))
        with self.assertRaises(ValueError):
            finalize(changed, self.review, self.result)
        self.assertFalse(self.result.exists())

    def test_source_recheck_and_renumbered_demo(self):
        from shutil import copytree

        root = copytree(self.robot, self.tmp / "data")
        table = pq.read_table(root / MAP)
        table = table.set_column(
            table.schema.get_field_index("source_episode"), "source_episode", pa.array([0] * 80)
        )
        pq.write_table(table, root / MAP)
        self.save()
        with self.assertRaisesRegex(ValueError, "source recording"):
            finalize(self.path, self.review, self.result, dataset=root)
        with self.assertRaisesRegex(ValueError, "fixture"):
            annotate(root, self.tmp / "draft", episode=1, fixture=True)

    def test_structured_model_path_and_safe_html(self):
        target = "</script><script>alert(1)</script>"
        answer = dict(task=target, target="cube")
        for k in self.draft["observations"]:
            answer[f"F{k['frame']}"] = {key: k[key] for key in ("object", "phase", "note", "anomaly")}
        dest = self.tmp / "draft"
        with patch("robodatakit.vlm.infer", return_value=(answer, "test")) as call:
            draft = annotate(self.robot, dest, episode=1, model="test")
            call.assert_called_once()
        self.assertEqual(draft["labels"]["outcome"], "unknown")
        self.assertEqual(draft["labels"]["task"], target)
        self.assertNotIn(target, (dest / "review.html").read_text())
        with patch(
            "robodatakit.vlm.infer", side_effect=[(answer, "test"), ({"bbox_2d": None}, "changed")]
        ):
            with self.assertRaisesRegex(ValueError, "model changed"):
                annotate(
                    self.robot,
                    self.tmp / "broken",
                    episode=1,
                    model="test",
                    side_camera=self.draft["side_camera"],
                )
        self.assertFalse((self.tmp / "broken").exists())
        with self.assertRaises(ValueError):
            annotate(self.robot, self.robot / "write", episode=0, fixture=True)
        with self.assertRaises(ValueError):
            annotate(self.robot, dest, episode=0, fixture=True)
