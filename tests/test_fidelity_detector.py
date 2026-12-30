"""Check detector calibration, conditional perturbations and fixed-view comparisons."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import unittest

import numpy as np

from examples import fidelity_detector as study
from robodatakit.fidelity_detector import Detector, fit, validate
from robodatakit.perception_camera import WEIGHTS_SHA256

REFERENCE = Path(__file__).resolve().parents[1] / "reference" / "fidelity-detector.json"


def observation(index, *, shift=0, missing=False):
    return dict(
        sequence="test",
        frame=index,
        truth=[dict(id=21, box=[50, 10, 90, 210])],
        predictions=[] if missing else [dict(box=[50 + shift, 10, 90 + shift, 210], score=0.8)],
    )


def model():
    m, _ = fit([observation(0)])
    return m


class CalibrationTests(unittest.TestCase):
    def test_alignment_uses_only_the_last_exposed_source_frame(self):
        rows = [dict(frame=i, code=i) for i in range(11)]
        sampled = study.resample(rows)
        self.assertEqual([r["frame"] for r in sampled], list(range(7)))
        self.assertEqual([r["code"] for r in sampled], [0, 1, 3, 5, 6, 8, 10])
        self.assertEqual(rows[3]["frame"], 3)

    def test_crowding_is_relative_to_each_candidate_and_residuals_are_dimensionless(self):
        row = observation(0, shift=4)
        row["truth"].append(dict(id=42, box=[60, 20, 70, 50]))
        row["predictions"].extend(
            [dict(box=[50, 10, 90, 210], score=0.5), dict(box=[0, 0, 12, 12], score=0.3)]
        )
        m, s = fit([row])
        self.assertEqual(m["residuals"], [[0.1, 0, 1, 1, 0.8]])
        self.assertEqual((s["extra"], s["modeled_extra"]), (2, 1))
        self.assertEqual(s["cells"]["large"], dict(boxes=1, missed=0))
        self.assertEqual(s["cells"]["small_overlap"], dict(boxes=1, missed=1))
        self.assertAlmostEqual(m["miss"]["small_overlap"], 5 / 9)
        self.assertAlmostEqual(m["miss"]["large"], 4 / 9)

    def test_reject_a_gap_or_a_second_recording_in_training(self):
        for row in (observation(3), dict(observation(1), sequence="validation")):
            with self.assertRaisesRegex(ValueError, "consecutive"):
                fit([observation(0), row])
        with self.assertRaisesRegex(ValueError, "matched person"):
            fit([observation(0, missing=True)])

    def test_kernel_requires_valid_probabilities_and_consistent_pools(self):
        self.assertEqual(validate(dict(model=model(), evaluation={})), model())
        for changes in (
            dict(hz=25),
            dict(miss={}),
            dict(retain_box=True),
            dict(retain_miss=float("nan")),
            dict(extra_rate=0.1),
            dict(residuals=[[0, 0, 0, 1, 0.5]]),
            dict(residuals=[]),
            dict(incorrect=1),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate(dict(model(), **changes))

    def test_wasserstein_accounts_for_unequal_counts_ties_and_distribution_shape(self):
        self.assertAlmostEqual(study.wasserstein([0, 2], [1, 1, 1]), 1)
        self.assertAlmostEqual(study.wasserstein([1, 1, 4], [1, 4]), 0.5)
        with self.assertRaises(ValueError):
            study.wasserstein([], [1])

    def test_score_fixed_geometry_independently_of_detector_results(self):
        rows = [observation(i) for i in range(4)]
        m = model()
        before = deepcopy(m)
        controls = study.compare(rows, m, seeds=[0, 1])
        rows[1:3] = [observation(i, missing=True) for i in (1, 2)]
        changed = study.compare(rows, m, seeds=[0, 1])
        self.assertEqual(m, before)
        self.assertEqual(
            [r["simulated"] for r in controls["rows"]], [r["simulated"] for r in changed["rows"]]
        )
        observed = {r["metric"]: r["observed"] for r in changed["rows"]}
        self.assertEqual(observed["Missed people"], 50)
        self.assertAlmostEqual(observed["Consecutive misses"], 100 / 3, places=5)
        self.assertAlmostEqual(observed["Current miss streak"], 0.75)

    def test_profile_binds_fitted_errors_to_the_calibration_split(self):
        report = json.loads(REFERENCE.read_bytes())
        self.assertEqual(report["weights_sha256"], WEIGHTS_SHA256)
        self.assertEqual(report["reference_sha256"], sha256(study.REFERENCE.read_bytes()).hexdigest())
        self.assertEqual(report["input_sha256"], study.DATA)
        fit_stats = report["calibration"]
        held = report["evaluation"]
        self.assertEqual((fit_stats["sequence"], held["sequence"]), ("TUD-Campus", "TUD-Stadtmitte"))
        self.assertEqual((fit_stats["frames"], held["frames"]), (43, 108))
        self.assertEqual((fit_stats["boxes"], held["boxes"]), (218, 699))
        m = validate(report)
        self.assertEqual(len(m["residuals"]), fit_stats["matched"])
        self.assertEqual(len(m["extras"]), fit_stats["modeled_extra"])
        self.assertEqual(held["seeds"], list(study.SEEDS))
        for row, dist in zip(held["rows"], held["distances"]):
            self.assertEqual(row["metric"], dist["metric"])
            self.assertAlmostEqual(dist["ideal"], abs(row["observed"] - row["ideal"]))


class DetectorTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((120, 160, 3), dtype=np.uint8)
        self.depth = np.full((120, 160), 2000, dtype=np.uint16)
        self.box = dict(box=[70, 30, 90, 70], score=0.9)
        self.inputs = ([self.box], self.rgb, self.depth)

    def test_preserve_enrollment_then_remeasure_the_perturbed_crop(self):
        m = dict(model(), residuals=[[0.25, 0, 1, 1, 0.72]])
        detector = Detector(m, 4)
        self.assertEqual(detector.step(0, *self.inputs)[0], [self.box])
        self.depth[:, 75:95] = 2400
        self.depth[:, 75] = 0
        rows, counts = detector.step(1, *self.inputs)
        self.assertEqual(rows[0]["box"], [75, 30, 95, 70])
        self.assertLess(rows[0]["bearing_rad"], 0)
        self.assertAlmostEqual(sum(rows[0]["feature"]), 1)
        self.assertEqual((rows[0]["score"], rows[0]["range_m"]), (0.72, 2.4))
        self.assertEqual(counts, dict(inputs=1, missed=0, extra=0, invalid=0))

    def test_perturbation_does_not_use_scene_labels_or_detector_order(self):
        m = validate(json.loads(REFERENCE.read_bytes()))

        def probe(boxes):
            detector = Detector(m, 35)
            detector.step(0, *self.inputs)
            return [detector.step(i, boxes, self.rgb, self.depth) for i in range(1, 16)]

        other = dict(box=[12, 18, 52, 44])
        a = probe([dict(self.box, actor=1), dict(other, actor=2)])
        b = probe([dict(other, actor=1), dict(self.box, actor=2)])
        for (rows, x), (comparison, y) in zip(a, b):
            self.assertEqual(x, y)
            self.assertEqual(len(rows), x["inputs"] - x["missed"] + x["extra"] - x["invalid"])
            self.assertEqual([r["box"] for r in rows], [r["box"] for r in comparison])
            for row in rows:
                self.assertNotIn("actor", row)

    def test_persistence_keeps_latent_draws_only_across_adjacent_matches(self):
        m = model()
        m.update(retain_miss=1, retain_box=1, miss={k: 0.5 for k in m["miss"]})

        def misses(independent):
            detector = Detector(m, 7, independent=independent)
            detector.step(0, *self.inputs)
            return [detector.step(i, *self.inputs)[1]["missed"] for i in range(1, 24)]

        correlated = misses(False)
        independent = misses(True)
        self.assertEqual(correlated[0], independent[0])
        self.assertEqual(len(set(correlated)), 1)
        self.assertEqual(set(independent), {0, 1})
        detector = Detector(m, 7)
        detector.step(0, *self.inputs)
        detector.step(1, *self.inputs)
        detector.step(2, [], self.rgb, self.depth)
        self.assertEqual(detector.step(3, *self.inputs)[1]["missed"], independent[2])

    def test_extra_proposals_do_not_invent_a_range(self):
        m = dict(model(), extra_rate=1, extras=[[1, 0, 1, 1, 0.22]])
        detector = Detector(m, 4)
        detector.step(0, *self.inputs)
        self.depth[:, 90:] = 0
        rows, counts = detector.step(1, *self.inputs)
        self.assertEqual((len(rows), counts["extra"], counts["invalid"]), (1, 1, 1))
        self.assertEqual(rows[0]["box"], self.box["box"])

    def test_failed_validation_does_not_advance_the_detector(self):
        detector = Detector(model(), 4)
        for args in [
            (1, *self.inputs),
            (0, [dict(box=[5, 9, 2, 11])], self.rgb, self.depth),
            (0, [], self.rgb, self.depth.astype(float)),
        ]:
            with self.assertRaises(ValueError):
                detector.step(*args)
        detector.step(0, *self.inputs)
        with self.assertRaisesRegex(ValueError, "consecutive"):
            detector.step(0, *self.inputs)
