"""Check causal target estimation, actuator limits and policy control over a search."""

from dataclasses import replace
import json
from math import atan2, hypot, pi
from types import SimpleNamespace
import unittest

from robodatakit.scenario import GOAL, MOTION_HZ, Observation, Scenario, run_scenario
from robodatakit.scenario_control import Pursuit, PursuitConfig, _integrate

ORIGIN = (0.0, 0.0, 0.0)
# Only the actuator settings are available. Changes to the hidden scene cannot steer this controller.
DRIVE = SimpleNamespace(speed=0.15, approach_speed=0.3, turn=0.4)


def measured(time=0.0, bearing=0.0, distance=2.0, track=1):
    return Observation(time, bearing is not None, None, track, distance, bearing, ())


class SteeringTests(unittest.TestCase):
    def test_constant_turn_arc_and_straight_limit(self):
        for sign in (-1, 1):
            x, y, yaw = _integrate(*ORIGIN, 2, sign, pi / 2)
            self.assertAlmostEqual(x, 2)
            self.assertAlmostEqual(y, sign * 2)
            self.assertAlmostEqual(yaw, sign * pi / 2)
        self.assertEqual(_integrate(*ORIGIN, 2, 0, 0.5), (1, 0, 0))
        self.assertAlmostEqual(_integrate(*ORIGIN, 2, 1e-15, 0.5)[0], 1)

    def test_odometry_compensates_for_translation_and_angle_wrap(self):
        drive = Pursuit()
        # A stationary person at (-2, 0) first appears just left of the optical axis.
        drive.step(measured(bearing=0.02), "wait", (0, 0, pi - 0.02), DRIVE, 3)
        _, diag = drive.step(measured(0.1, -0.02, 1.8), "approach", (-0.2, 0, -pi + 0.02), DRIVE, 3)
        self.assertAlmostEqual(diag["bearing_error_rad"], -0.02)
        self.assertLess(diag["yaw_rate_rad_s"], 0)
        self.assertAlmostEqual(diag["estimate_age_s"], 0)

    def test_noisy_bearings_are_filtered_and_target_velocity_is_limited(self):
        drive = Pursuit()
        errors = []
        for i in range(30):
            _, diag = drive.step(measured(i / 15, (-1) ** i * 0.08), "wait", ORIGIN, DRIVE, 3)
            errors.append(abs(diag["bearing_error_rad"]))
        self.assertLess(max(errors[-10:]), 0.06)
        # A one-meter innovation in 0.1 s would otherwise produce a 10 m/s target estimate.
        drive = Pursuit(PursuitConfig(alpha=1, beta=1, lead_s=0.1, target_speed_m_s=2))
        drive.step(measured(), "wait", ORIGIN, DRIVE, 3)
        _, diag = drive.step(measured(0.1, atan2(1, 2), hypot(1, 2)), "approach", ORIGIN, DRIVE, 3)
        self.assertAlmostEqual(diag["bearing_error_rad"], atan2(1.2, 2))

    def test_prediction_only_rotates_and_cannot_outlive_a_track(self):
        drive = Pursuit()
        pose, _ = drive.step(measured(bearing=0.4), "approach", ORIGIN, DRIVE, 3)
        for i, distance in enumerate((None, 1.8), 1):
            previous = pose
            pose, diag = drive.step(measured(i / 15, None, distance), "approach", pose, DRIVE, 3)
            self.assertEqual(diag["steering"], "predict")
            self.assertAlmostEqual(diag["estimate_age_s"], i / 15)
            self.assertEqual(pose[:2], previous[:2])
            self.assertGreater(diag["yaw_rate_rad_s"], 0)
        stopped, diag = drive.step(measured(0.25, None), "approach", pose, DRIVE, 3)
        self.assertEqual(stopped, pose)
        self.assertIsNone(diag["bearing_error_rad"])
        self.assertEqual(diag["steering"], "hold")
        drive.step(measured(0.3, 0.4), "approach", pose, DRIVE, 3)
        _, diag = drive.step(measured(0.35, -0.4, track=2), "approach", pose, DRIVE, 3)
        self.assertAlmostEqual(diag["bearing_error_rad"], -0.4)

    def test_recovery_requires_a_wander_request_after_an_approach(self):
        for sign in (-1, 1):
            drive = Pursuit()
            pose, _ = drive.step(measured(bearing=sign * 0.35), "approach", ORIGIN, DRIVE, 3)
            lost = measured(0.1, None, None, None)
            for i, activity in enumerate(("approach", "wait"), 1):
                held, diag = drive.step(replace(lost, time=i / 10), activity, pose, DRIVE, 3)
                self.assertEqual(held, pose)
                self.assertEqual(diag["steering"], "hold")
            turned, diag = drive.step(replace(lost, time=0.3), "wander", pose, DRIVE, 3)
            self.assertEqual(turned[:2], pose[:2])
            self.assertEqual(diag["steering"], "search")
            self.assertGreater(diag["yaw_rate_rad_s"] * sign, 0)
            survey = Pursuit()
            survey.step(measured(), "wander", ORIGIN, DRIVE, 3)
            _, diag = survey.step(lost, "wander", pose, DRIVE, 3)
            self.assertEqual(diag["steering"], "wander")
            self.assertEqual(diag["speed_m_s"], DRIVE.speed)

    def test_yaw_slew_rate_speed_and_stop(self):
        settings = PursuitConfig(alpha=1, beta=0)
        drive = Pursuit(settings)
        pose, rate = ORIGIN, 0
        for i in range(32):
            obs = measured(i / MOTION_HZ, 0.9 if i < 16 else -0.9)
            pose, diag = drive.step(obs, "approach", pose, DRIVE, 1)
            self.assertLessEqual(abs(diag["yaw_rate_rad_s"]), settings.max_yaw_rad_s)
            self.assertLessEqual(
                abs(diag["yaw_rate_rad_s"] - rate), settings.max_yaw_accel_rad_s2 / MOTION_HZ + 1e-9
            )
            self.assertLessEqual(diag["speed_m_s"], DRIVE.approach_speed)
            rate = diag["yaw_rate_rad_s"]
        self.assertLess(rate, 0)
        stopped, diag = drive.step(measured(1, distance=GOAL), "approach", pose, DRIVE, 3)
        self.assertEqual(stopped[:2], pose[:2])
        self.assertEqual(diag["speed_m_s"], 0)
        self.assertLessEqual(
            Pursuit().step(measured(distance=GOAL + 0.001), "approach", ORIGIN, DRIVE, 4)[0][0], 0.0061
        )
        terminal, diag = drive.step(measured(1.1), "wander", stopped, DRIVE, 0)
        self.assertEqual(terminal, stopped)
        self.assertEqual((diag["speed_m_s"], diag["yaw_rate_rad_s"]), (0, 0))
        json.dumps(diag, allow_nan=False)

    def test_invalid_settings_and_inputs(self):
        for override in [
            dict(alpha=0),
            dict(beta=2),
            dict(max_gap_s=-1),
            dict(lead_s=float("nan")),
            dict(max_yaw_rad_s=0),
            dict(yaw_gain=True),
        ]:
            with self.assertRaises(ValueError):
                PursuitConfig(**override)
        for obs in [measured(-1), measured(bearing=float("inf")), measured(distance=0)]:
            with self.assertRaises(ValueError):
                Pursuit().step(obs, "approach", ORIGIN, DRIVE, 3)
        drive = Pursuit()
        drive.step(measured(), "wait", ORIGIN, DRIVE, 3)
        with self.assertRaisesRegex(ValueError, "increasing"):
            drive.step(measured(), "wait", ORIGIN, DRIVE, 3)

    def test_signed_target_motion_and_recovery(self):
        for lateral in (-2, 2):
            scene = Scenario("approach_side", lateral=lateral)
            baseline = run_scenario(scene)["summary"]
            dynamic = run_scenario(scene, controller="pursuit")["summary"]
            self.assertGreater(baseline["losses"], 0)
            self.assertTrue(dynamic["success"])
            self.assertLess(dynamic["elapsed_s"], baseline["elapsed_s"])
            self.assertEqual(dynamic["losses"], 0)
            self.assertAlmostEqual(dynamic["distance_m"], GOAL, delta=0.05)
        fast = run_scenario(Scenario("approach_side", move_for=0.3), controller="pursuit")
        self.assertEqual((fast["summary"]["losses"], fast["summary"]["recoveries"]), (1, 1))
        self.assertTrue(fast["summary"]["success"])

    def test_reversal_is_causal_in_both_directions(self):
        for sign in (-1, 1):
            shared = ((3, 3, 0), (4, 3, 1.5 * sign))
            scene = Scenario(waypoints=(*shared, (5, 3, -1.5 * sign)))
            reversal = run_scenario(scene, controller="pursuit")
            stop = run_scenario(Scenario(waypoints=shared), controller="pursuit")
            # No command through the turning point may anticipate the next waypoint.
            self.assertEqual(
                [r for r in reversal["frames"] if r["time"] <= 4],
                [r for r in stop["frames"] if r["time"] <= 4],
            )
            self.assertTrue(reversal["summary"]["success"])
            self.assertEqual(reversal["summary"]["losses"], 0)
            self.assertTrue(
                any(
                    sign * row["control"]["yaw_rate_rad_s"] < -0.5
                    for row in reversal["frames"]
                    if row["time"] > 4
                )
            )

    def test_pursuit_stops_during_color_outage_even_if_depth_is_available(self):
        trace = run_scenario(
            Scenario("approach_center", outages=((1.0, 1.6, "rgb"),)), controller="pursuit"
        )
        gap = [row for row in trace["frames"] if row["rgb_masked"]]
        self.assertEqual({row["control"]["steering"] for row in gap}, {"predict", "hold"})
        self.assertTrue(all(row["depth"] is not None and row["track_id"] == 1 for row in gap))
        self.assertTrue(all(row["control"]["speed_m_s"] == 0.0 for row in gap))
        self.assertTrue(trace["summary"]["success"])
