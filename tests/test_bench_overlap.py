"""Verify observation identity, compressed pair counts and the mobile corpus contract."""

from base64 import b64decode, b64encode
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
import unittest

import numpy as np

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow to index mobile observations")

from robodatakit.bench_analysis import window_id
from robodatakit.bench_engine import execute
from robodatakit.bench_overlap import Index
from robodatakit.bench_plan import jobs_for, load_plan
from robodatakit.scenario import ACTIONS
from robodatakit.vision_corpus import Corpus, _digest
from robodatakit.vla_scenario import APPROACH, CAMERA, STATES, SURVEY


def trace(*values, shift=0.0):
    frames, views = [], {}
    for i, value in enumerate(values):
        raw = np.broadcast_to(np.asarray(value, dtype=np.uint8), (48, 48, 3)).tobytes()
        key = sha256(raw).hexdigest()
        views[key] = b64encode(raw).decode("ascii")
        frames.append(dict(state=[1.0, 1.0, 2.0, 0.0], t=shift + i / 15, view_sha256=key, proposal=None))
    frames[-1]["proposal"] = "wait"
    return dict(job=dict(split="development", id="demo"), key="demo", frames=frames, views=views)


def corpus():
    m = dict(
        kind="scenario",
        size=48,
        fps=15,
        cameras=[CAMERA],
        actions=list(ACTIONS),
        scale=[1.0] * 3,
        states=STATES,
        train_ids=["A", "B"],
        validation_ids=["C"],
        instructions=dict(A=APPROACH, B=SURVEY, C=APPROACH),
    )
    ep = dict(q=np.tile(np.float32([1, 1, 2, 0, 1]), (2, 1)), u=np.tile(np.float32([0, 0, 1]), (2, 1)))
    rgb = np.zeros((2, 1, 48, 48, 3), np.uint8)
    rgb[1] = 1
    return Corpus(m, [ep, deepcopy(ep)], [deepcopy(ep)], np.concatenate((rgb, rgb)), rgb)


def compare(a, b):
    idx = Index()
    idx.add_run(a, "first")
    idx.add_run(b, "second")
    return idx.matches()[0]


class OverlapTests(unittest.TestCase):
    def test_every_call_uses_only_its_observation_prefix(self):
        run = trace(*range(47))
        for frame, status in ((0, "applied"), (15, "expired"), (45, "pending")):
            run["frames"][frame].update(proposal="wait", status=status)
        run["frames"][30]["status"] = "busy"
        rows = Index().add_run(run, "lab")
        self.assertEqual([r["frame"] for r in rows], [0, 15, 45, 46])
        self.assertEqual([r["length"] for r in rows], [1, 16, 31, 31])
        for row in rows:
            self.assertEqual(row["window"], window_id(run, row["frame"]))
            self.assertEqual(row["trace_key"], run["key"])
        changed = deepcopy(run)
        changed["frames"][15]["state"][2] = 5
        other = Index().add_run(changed, "lab")
        self.assertNotEqual(rows[2]["window"], other[2]["window"])
        self.assertEqual(rows[3], other[3])

    def test_blank_observations_remain_visible_and_counts_are_disjoint(self):
        def build(inputs):
            idx = Index()
            for dataset, shift in inputs:
                run = trace(0, 0, shift=shift)
                for f in run["frames"]:
                    f["state"] = [0.0] * 4
                self.assertTrue(idx.add_run(run, dataset)[0]["low_information"])
            return idx.matches()

        inputs = [("A", 0.0), ("A", 0.0), ("A", 1.0), ("B", 0.0), ("B", 2.0)]
        edges, summary = build(inputs)
        self.assertEqual((edges, summary), build(reversed(inputs)))
        self.assertEqual(summary["pairs"], dict(exact=2, relative=4, near=0))
        self.assertEqual(len(edges), 2)
        self.assertEqual(edges[0]["left_count"], 2)
        self.assertNotEqual(edges[1]["left_window"], edges[1]["right_window"])
        self.assertEqual(edges[1]["left_relative"], edges[1]["right_relative"])

    def test_each_aligned_image_and_state_must_pass(self):
        a = trace(0, 128, 255)
        b = trace(1, 127, 254, shift=2)
        b["frames"][1]["state"][2:] = [2.01, -0.005]
        (edge,) = compare(a, b)
        self.assertEqual((edge["kind"], edge["image_mae"]), ("near", 1.0))
        self.assertAlmostEqual(edge["range_m"], 0.01)
        for col, value in enumerate((0, 0, 2.021, 0.011)):
            changed = deepcopy(b)
            changed["frames"][1]["state"][col] = value
            self.assertEqual(compare(a, changed), [])
        b["frames"][1]["t"] += 0.001
        self.assertEqual(compare(a, b), [])
        self.assertEqual(compare(a, trace(255, 128, 0)), [])
        self.assertEqual(compare(a, trace(0, 130, 255)), [])
        # Both frames have identical total intensity. Only pixel verification rejects them.
        self.assertEqual(compare(trace([255, 0, 0]), trace([0, 255, 0])), [])

    def test_corpus_resets_history_and_preserves_the_instruction(self):
        c = corpus()
        idx = Index()
        rows = idx.add_corpus(c)
        self.assertEqual([r["length"] for r in rows], [1, 2] * 3)
        self.assertEqual((rows[3]["episode"], rows[3]["frame"]), ("B", 1))
        self.assertEqual(rows[1]["window"], window_id(trace(0, 1), 1))
        self.assertEqual(rows[1]["window"], rows[3]["window"])
        self.assertNotEqual(rows[1]["relative"], rows[3]["relative"])
        edges, summary = idx.matches()
        self.assertEqual(len(edges), 2)
        self.assertTrue(all(e["kind"] == "exact" and e["instruction"] == APPROACH for e in edges))
        self.assertEqual(summary["groups"][0]["windows"], 4)

    def test_invalid_input_cannot_contribute_matches(self):
        idx = Index()
        run = trace(2, 2)
        key = run["frames"][0]["view_sha256"]
        run["views"][key] = b64encode(bytes(48 * 48 * 3)).decode("ascii")
        with self.assertRaisesRegex(ValueError, "digest"):
            idx.add_run(run, "lab")
        for field, value in [
            ("state", [1.0, 1.0, float("nan"), 0.0]),
            ("t", 0.0),
            ("view_sha256", "missing"),
        ]:
            run = trace(1, 2)
            run["frames"][1][field] = value
            with self.assertRaises(ValueError):
                idx.add_run(run, "lab")
        c = corpus()
        c.validation[0]["u"][0] = 0
        with self.assertRaisesRegex(ValueError, "one-hot"):
            idx.add_corpus(c)
        c = corpus()
        c.digest = _digest(c.arrays())
        c.meta["instructions"]["B"] = APPROACH
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            idx.add_corpus(c)
        self.assertFalse(idx.matches()[1]["groups"])


class DevelopmentCalibrationTests(unittest.TestCase):
    """Bracket the alert thresholds on controlled changes to real development observations."""

    @classmethod
    def setUpClass(cls):
        plan = load_plan(Path(__file__).resolve().parents[1] / "examples/benchmark.json", all_seeds=True)
        jobs = jobs_for(plan, splits=("development",), arms=("baseline",))
        cls.runs = {job["id"]: execute(job) for job in jobs if job["policy"]["seed"] == 28}

    def test_labeled_perturbations_at_the_first_full_window(self):
        # One corrupt observation in a full window cannot hide behind 30 unchanged frames.
        for case in ("side-step", "screen-1", "screen-2"):
            source = self.runs[case]
            original = dict(source, frames=source["frames"][:31])
            for channel, small, large in (
                ("rgb", 1, 2),
                ("range", 0.019, 0.021),
                ("bearing", 0.009, 0.011),
            ):
                for change, expected in ((small, ["near"]), (large, [])):
                    with self.subTest(case=case, channel=channel, change=change):
                        altered = deepcopy(original)
                        frame = altered["frames"][20]
                        if channel == "rgb":
                            # XOR makes the absolute change uniform without clipping at 0 or 255.
                            raw = b64decode(altered["views"][frame["view_sha256"]])
                            new = bytes(v ^ change for v in raw)
                            key = sha256(new).hexdigest()
                            altered["views"][key] = b64encode(new).decode("ascii")
                            frame["view_sha256"] = key
                        else:
                            frame["state"][2 if channel == "range" else 3] += change
                        edges = compare(original, altered)
                        self.assertEqual([e["kind"] for e in edges if e["kind"] != "exact"], expected)
                        self.assertEqual(sum(e["kind"] == "exact" for e in edges), 2)

    def test_equal_inputs_do_not_identify_the_source_experiment(self):
        # Both jobs use the same route. An outage in just one changes later observations.
        step, mask = self.runs["side-step"], self.runs["side-mask"]
        self.assertNotEqual(step["key"], mask["key"])
        self.assertEqual(step["job"]["session"], mask["job"]["session"])
        exact = {e["left_window"] for e in compare(step, mask) if e["kind"] == "exact"}
        self.assertEqual(exact, {window_id(step, i) for i in range(0, 76, 15)})
        self.assertNotEqual(window_id(step, 90), window_id(mask, 90))
