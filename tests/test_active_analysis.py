"""Test the study partitions, paired evidence and development selection rules."""

from copy import deepcopy
from importlib.util import find_spec
from itertools import product
from math import atan2, pi
from pathlib import Path
import unittest
from unittest.mock import patch

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow to exercise the active study")

from robodatakit import active_analysis as analysis, active_engine, active_plan, pair_plan, search_plan
from robodatakit.pair_world import HIDE_FRAME, rig
from robodatakit.scenario import SENSOR_HZ
from tests.test_pair_world import case

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class PanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = active_plan.load(EXAMPLES / "active.json")

    def test_reuse_only_released_development_cases_and_expand_balanced_validation(self):
        development, validation = active_plan.panels(self.record)
        old = pair_plan.public(pair_plan.read(EXAMPLES / "search.json")["design"])["cases"]
        self.assertEqual(development, search_plan.panel(old, "development"))
        self.assertEqual(len(development), 12)
        for key in ("id", "session", "distance"):
            self.assertTrue({c[key] for c, _ in validation}.isdisjoint(c[key] for c in old))
        self.assertEqual({(c["split"], c["family"]) for c, _ in validation}, {("validation", "pause")})
        cells = [(c["session"], c["side"], c["clear_frame"], seed) for c, seed in validation]
        sessions = [s["session"] for s in self.record["config"]["sessions"]]
        self.assertCountEqual(cells, product(sessions, (-1, 1), (60, 78, 96), (28, 29, 30)))
        diagnostic = active_plan.diagnostic(validation)
        self.assertEqual(
            diagnostic, [(c, s) for c, s in validation if c["clear_frame"] == 96 and s == 29]
        )
        self.assertCountEqual(
            [(c["delay_ms"], c["turn"], c["side"]) for c, _ in diagnostic],
            product((0, 60), (-1, 1), (-1, 1)),
        )
        self.assertEqual(sum(c["shirt"] == "blue" for c, _ in diagnostic), 4)

    def test_each_controller_runs_the_same_delay_conditions(self):
        profile = dict(Active=11, History=7)
        self.assertCountEqual(
            active_plan.CONDITIONS, product(("fixed", "pursuit"), ("zero", "profile", "stress"))
        )
        for arm, delay in profile.items():
            conditions = [active_plan.latency(k, profile, arm) for k in ("zero", "profile", "stress")]
            self.assertEqual(conditions, [0, delay, 80])

    def test_reject_prior_sources_pilot_distances_and_unbalanced_conditions(self):
        old = self.record["search"]["design"]["sources"]
        for change in (
            dict(session=old[0]["session"]),
            dict(distance=old[-1]["distance"]),
            dict(distance=3.22),
            dict(turn=1),
            dict(shirt="orange"),
            dict(delay_ms=False),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                record = deepcopy(self.record)
                record["config"]["sessions"][0].update(change)
                active_plan.panels(record)

    def test_reject_changes_to_the_frozen_protocol_and_catalog(self):
        for key, change in (("search", dict(slots=11)), ("benchmark", dict(policies={}))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                record = deepcopy(self.record)
                record[key].update(change)
                active_plan.panels(record)


def _row(**changes):
    row = dict(
        case="a",
        seed=29,
        session="east",
        family="pause",
        public_frame=67,
        decision_frame=None,
        return_outcome="timeout",
        departure_outcome="timeout",
        return_expired=0,
        departure_expired=0,
        clean=False,
        wrong_ticks=0,
        exposure_frames=0,
        transitions=1,
        early=True,
        rotation_rad=0.18,
        search_frames=30,
        direction=None,
        error_rad=None,
        forecasts=[],
        requested_frame=60,
        applied_frame=61,
        swept_frame=70,
        timely=True,
        latency_frames=40,
    )
    return dict(row, **changes)


class AnalysisTests(unittest.TestCase):
    def test_measure_uses_first_gap_and_exposure_pose_for_angular_error(self):
        trial = case(delay_ms=60)
        target = rig(trial, "return").crossing.actors(3)[0]
        # The estimate and true bearing straddle the angle boundary at the exposure pose.
        yaw = atan2(target[1], target[0]) + pi - 0.02
        memory = dict(
            visible=False,
            age_s=1,
            velocity_m_s=-0.4,
            return_probability=0.5,
            bearing_rad=pi - 0.08,
        )
        frames = [
            dict(t=i / SENSOR_HZ, pose=(0, 0, 0), action="wait", tracked=i < HIDE_FRAME, decision=None)
            for i in range(76)
        ]
        frames[44]["pose"] = (0, 0, yaw)
        frames[45].update(
            source=dict(rgb=dict(index=44)),
            target=target,
            pose=(0, 0, yaw + 0.006),
            decision=dict(memory=memory),
        )
        frames[60].update(action="wander", issued_frame=60)
        frames[61]["pose"] = (0, 0, -0.006)
        left = dict(scene="extended", frames=frames, job=dict(pair=trial, policy=dict(seed=29)))
        right = dict(scene="departure", frames=deepcopy(frames))
        frames[67]["tracked"] = True
        frames[75]["decision"] = dict(memory=dict(memory, return_probability=0.1))
        observed = dict(public_frame=67, decision_frame=75)
        metrics = dict(
            outcome="timeout",
            expired=0,
            failed=True,
            wrong_commands=0,
            wrong_seconds=0,
            requested_frame=60,
            applied_frame=60,
            swept_frame=None,
        )
        with (
            patch.object(active_engine, "compare", return_value=observed),
            patch.object(active_engine, "audit", return_value=metrics),
        ):
            row = analysis.measure(trial, 29, left, right)
        self.assertEqual((row["public_frame"], row["decision_frame"]), (67, 75))
        self.assertEqual(row["forecasts"], [(0.5, 1), (0.5, 0)])
        self.assertEqual((row["direction"], row["error_rad"]), (True, 0.1))
        self.assertTrue(row["early"])
        self.assertFalse(row["timely"])
        self.assertEqual((row["search_frames"], row["rotation_rad"]), (2, 0.012))

    def test_calibration_includes_endpoints_omits_empty_bins_and_weights_each_forecast(self):
        self.assertEqual(analysis.calibration([]), ([], None))
        bins, brier = analysis.calibration([(0, 0), (0.2, 1), (0.8, 0), (1, 1)])
        self.assertEqual(brier, 0.32)
        self.assertEqual([r["low"] for r in bins], [0, 0.2, 0.8])
        self.assertEqual(bins[-1], dict(low=0.8, high=1, count=2, probability=0.9, observed=0.5))

    def test_public_evidence_calls_and_physical_search_have_separate_denominators(self):
        rows = [
            _row(direction=False, error_rad=0.3),
            _row(
                seed=30,
                decision_frame=75,
                direction=True,
                error_rad=0.1,
                latency_frames=60,
                swept_frame=90,
                early=False,
            ),
            _row(
                case="b",
                public_frame=None,
                applied_frame=None,
                swept_frame=None,
                latency_frames=195,
                timely=False,
            ),
        ]
        hold = [dict(r, clean=r["seed"] == 30 or r["case"] == "b") for r in reversed(rows)]
        stats = analysis.score(rows, rows, hold)
        self.assertEqual(
            (stats["visible"], stats["informed"], stats["early"], stats["avoidable"]), (2, 1, 2, 1)
        )
        self.assertEqual((stats["requested"], stats["applied"], stats["swept"]), (3, 2, 2))
        self.assertEqual(stats["sweep_by_second"], [0, 0, 1, 2, 2])
        self.assertEqual((stats["rotation_rad"], stats["search_s"]), (0.09, 1))
        self.assertEqual((stats["direction_hits"], stats["direction_predictions"]), (1, 2))
        self.assertEqual(stats["bearing_mae_rad"], 0.2)
        unobserved = analysis.score([rows[-1]], [rows[-1]])
        for key in ("avoidable", "bearing_mae_rad", "brier"):
            self.assertIsNone(unobserved[key])

    def test_effect_matches_seeds_and_reports_gains_and_losses_per_session(self):
        baseline = [_row(), _row(seed=30, clean=True), _row(case="b", session="west")]
        rows = [dict(r, clean=not r["clean"]) for r in reversed(baseline)]
        self.assertEqual(
            analysis.paired_effect(rows, baseline),
            [
                dict(session="east", pairs=2, gains=1, losses=1, delta=0),
                dict(session="west", pairs=1, gains=1, losses=0, delta=1),
            ],
        )

    def test_controls_require_complete_unique_pairs_from_the_same_session(self):
        trial = [_row()]
        for control in (
            [],
            trial * 2,
            [_row(seed=30)],
            [_row(session="west")],
            trial + [_row(case="b")],
        ):
            keys = [(r["case"], r["seed"], r["session"]) for r in control]
            with self.subTest(control=keys):
                with self.assertRaises(ValueError):
                    analysis.score(trial, trial, control)
                with self.assertRaises(ValueError):
                    analysis.paired_effect(trial, control)
                with self.assertRaises(ValueError):
                    analysis.paired_effect(control, trial)

    def test_revised_tie_breaker_rewards_actual_calls_before_transition_count(self):
        first = dict(wait_calls=0, scan_calls=3, pause_calls=3)
        second = dict(first, scan_calls=1)
        grid = [(first, [_row()]), (second, [_row(decision_frame=75, transitions=9)])]
        selection = analysis.select([_row()], grid)
        self.assertEqual(selection["legacy"]["timer"], [0, 3, 3])
        self.assertEqual(selection["revised"]["timer"], [0, 1, 3])
        slower = _row(decision_frame=75, latency_frames=41, swept_frame=71)
        selection = analysis.select([_row()], [grid[0], (second, [slower])])
        self.assertEqual(selection["revised"]["timer"], [0, 3, 3])

    def test_higher_clean_rate_cannot_override_any_safety_constraint(self):
        timer = dict(wait_calls=0, scan_calls=1, pause_calls=2)
        for violation in (
            dict(timely=False, latency_frames=61, swept_frame=91),
            dict(return_expired=1),
            dict(departure_expired=1),
            dict(departure_outcome="false_stop"),
            dict(departure_outcome="wrong_person"),
            dict(exposure_frames=1),
        ):
            with self.subTest(violation=violation):
                improved = _row(clean=True, return_outcome="verified", decision_frame=75, **violation)
                safe = dict(timer, scan_calls=2)
                selected = analysis.select([_row()], [(timer, [improved]), (safe, [_row()])])
                for rule in ("legacy", "revised"):
                    self.assertEqual(selected[rule]["timer"], [0, 2, 2])
                with self.assertRaisesRegex(ValueError, "no feasible"):
                    analysis.select([_row()], [(timer, [improved])])

    def test_steering_stops_at_the_last_common_pose_in_either_termination_order(self):
        for longer in ("live", "replay"):
            with self.subTest(longer=longer):
                live = dict(
                    frames=[dict(decision={}, pose=(0, 0, 0)), dict(decision=None, pose=(3, 4, 0.2))]
                )
                counter = dict(frames=[dict(pose=(0, 0, 0)), dict(pose=(0, 0, -0.1))])
                extra = live if longer == "live" else counter
                extra["frames"].append(dict(decision={}, pose=(99, 99, 99)))
                with (
                    patch.object(active_engine, "replay", return_value=counter) as replay,
                    patch.object(active_engine, "audit") as audit,
                ):
                    result = analysis.steering(live)
                replay.assert_called_once_with(live, "pursuit")
                audit.assert_called_once_with(counter, source=live)
                self.assertEqual(result, dict(frames=2, calls=1, displacement_m=5.0, heading_rad=0.3))
