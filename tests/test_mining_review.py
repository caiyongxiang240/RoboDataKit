"""Verify the source, observation boundary and review history of a training correction."""

from copy import deepcopy
import gzip
from importlib.util import find_spec
import json
import unittest

import numpy as np

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow for the simulation review")

from robodatakit import mining_review as review, mining_scene as scene
from robodatakit.batch_store import digest
from robodatakit.memory_replay import Rule


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs = scene.jobs_for(Rule(), "development")
        cls.job = cls.jobs[0]
        cls.raw = scene.simulate(cls.job)
        cls.trace = scene.unpack(cls.raw, digest(cls.job))
        cls.score = scene.score(cls.raw)

    def test_enroll_the_intended_person_on_both_sides(self):
        other = next(j for j in self.jobs if j["side"] != self.job["side"])
        for run in (self.trace, scene.execute(other)):
            first = run["frames"][0]
            self.assertTrue(first["correct"])
            self.assertEqual(first["actor"], 1)
            self.assertEqual(first["proposal"], "approach")

    def test_visibility_variants_stay_with_their_path(self):
        used = set()
        for split in ("development", "validation", "test"):
            jobs = scene.jobs_for(Rule(), split)
            for group in scene.sessions(split):
                self.assertNotIn(group["distance"], used)
                used.add(group["distance"])
                variants = [j for j in jobs if j["session"] == group["session"]]
                self.assertCountEqual([j["scene"] for j in variants], scene.SCENES)
                for job in variants:
                    self.assertEqual({k: job[k] for k in group}, group)
        for job in (
            dict(self.job, split="test"),
            dict(self.job, sensor={}),
            dict(self.job, simulator="stale"),
        ):
            with self.assertRaises(ValueError):
                scene.execute(job)

    def test_no_interventions_or_mining_on_held_out_runs(self):
        for split in ("validation", "test"):
            job = scene.jobs_for(Rule(), split)[0]
            with self.assertRaises(ValueError):
                scene.execute(job, override=(60, "wait"))
            held = dict(self.trace, job=job)
            for operation, args in (
                (review.locate, (held, self.score)),
                (review.example, (held, 60)),
                (review.suggest, (held, 60)),
            ):
                with self.assertRaises(ValueError):
                    operation(*args)

    def test_modified_jobs_or_images_fail_verification(self):
        with self.assertRaises(ValueError):
            scene.unpack(self.raw, digest(self.jobs[1]))
        modified = deepcopy(self.trace)
        modified["job"]["delay_ms"] = 600
        with self.assertRaises(ValueError):
            scene.unpack(gzip.compress(json.dumps(modified).encode()))
        key = modified["frames"][60]["view_sha256"]
        modified["views"][key] = modified["views"][modified["frames"][0]["view_sha256"]]
        with self.assertRaisesRegex(ValueError, "image"):
            review.example(modified, 60)

    def test_features_use_only_the_prefix_ending_at_the_reviewed_call(self):
        observed = review.example(self.trace, 60)
        np.testing.assert_array_equal(observed[-3:], [0, 0, 0])
        clip = deepcopy(self.trace)
        # Frames 30 through 60 form the entire two-second window.
        for f in clip["frames"][:30] + clip["frames"][61:]:
            f.update(view_sha256="unavailable", state=None)
        np.testing.assert_array_equal(review.example(clip, 60), observed)
        clip["frames"][30]["state"][0] = 1
        np.testing.assert_array_equal(review.example(clip, 60)[-3:], [0, 0, 1])
        for index in (-1, True, 61, len(self.trace["frames"])):
            with self.assertRaises(ValueError):
                review.example(self.trace, index)

    def test_first_search_and_verified_single_call_intervention(self):
        self.assertEqual(self.score["outcome"], "timeout")
        index = review.locate(self.trace, self.score)
        self.assertEqual(index, 60)
        item = review.event(self.trace, index, [self.trace["key"]])
        self.assertEqual((item["proposal"], item["alternative"]), ("wander", "wait"))
        self.assertEqual(item["counterfactual"], "verified")
        self.assertEqual(item["evidence"], review.evidence(self.trace, index))
        identity = item.pop("id")
        self.assertEqual(identity, digest(item))
        self.assertEqual(self.trace["frames"][index]["proposal"], "wander")

    def test_a_departure_timeout_is_a_successful_negative_control(self):
        raw = scene.simulate(next(j for j in self.jobs if j["scene"] == "departure"))
        score = scene.score(raw)
        self.assertEqual(score["outcome"], "timeout")
        self.assertTrue(score["departure"])
        self.assertFalse(score["failed"])
        run = scene.unpack(raw)
        with self.assertRaises(ValueError):
            review.locate(run, score)
        with self.assertRaises(ValueError):
            review.example(run, 60)
        with self.assertRaises(ValueError):
            review.suggest(run, 60)

    def test_verified_arrival_preserves_an_earlier_approach_to_the_wrong_person(self):
        changed = deepcopy(self.trace)
        changed["outcome"] = "verified"
        self.assertFalse(scene.failure(changed))
        changed["frames"][15].update(actor=2, correct=False)
        score = scene.score(gzip.compress(json.dumps(changed).encode()))
        self.assertTrue(score["failed"])
        self.assertEqual(score["wrong_commands"], 1)
        self.assertEqual(review.locate(changed, score), 15)

    def test_reject_spurious_or_off_cadence_search_claims(self):
        for index in (None, True, -1, 0, 30, 61, 60.0):
            changed = dict(self.score, first_search=index)
            if index is None:
                changed["failed"] = False
            with self.subTest(index=index), self.assertRaises(ValueError):
                review.locate(self.trace, changed)


class Decisions(unittest.TestCase):
    def setUp(self):
        self.batch = dict(
            batch="sample",
            events=[
                dict(id="a", proposal="wander", alternative="wait"),
                dict(id="b", proposal="approach", alternative=None),
            ],
        )
        self.human = dict(
            format=review.FORMAT,
            batch="sample",
            reviewer="Reviewer 1",
            origin="human",
            decisions=[
                dict(
                    id="a", decision="replace", label="wait", reason="The target returns while waiting."
                ),
                dict(id="b", decision="exclude", label=None, reason="The view is ambiguous."),
            ],
        )

    def test_exclude_removes_the_label_and_keep_preserves_the_proposal(self):
        self.assertEqual(review.validate(self.batch, self.human), {"a": "wait"})
        self.human["decisions"][0].update(decision="keep", label="wander")
        self.assertEqual(review.validate(self.batch, self.human), {"a": "wander"})

    def test_simulated_decisions_require_explicit_and_exact_reproduction(self):
        simulated = review.simulation_review(self.batch)
        with self.assertRaises(ValueError):
            review.validate(self.batch, simulated)
        self.assertEqual(review.validate(self.batch, simulated, simulated=True), {"a": "wait"})
        simulated["decisions"][0]["label"] = "approach"
        with self.assertRaises(ValueError):
            review.validate(self.batch, simulated, simulated=True)

    def test_reject_stale_incomplete_duplicate_and_invalid_reviews(self):
        a, b = self.human["decisions"]
        for change in (
            dict(format="legacy"),
            dict(batch="other"),
            dict(reviewer="  "),
            dict(reviewer="x" * 81),
            dict(origin="simulation"),
            dict(extra=True),
            dict(decisions=[a]),
            dict(decisions=[a, a, b]),
            dict(decisions=[dict(a, id="c"), b]),
            dict(decisions=[dict(a, decision="exclude", label=None), b]),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                review.validate(self.batch, dict(self.human, **change))
        for change in (
            dict(label="wander"),
            dict(label="invalid"),
            dict(reason=" "),
            dict(reason="x" * 501),
            dict(decision="keep"),
            dict(decision="exclude"),
            dict(decision="defer"),
            dict(extra=True),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                review.validate(self.batch, dict(self.human, decisions=[dict(a, **change), b]))
