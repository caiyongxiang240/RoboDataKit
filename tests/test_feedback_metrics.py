"""Verify public telemetry, bounded labels and consistency across activations."""

from importlib.util import find_spec
import json
from pathlib import Path
import re
import unittest
from unittest.mock import patch
from urllib.request import ProxyHandler, build_opener

from robodatakit.feedback_metrics import Metrics


@unittest.skipUnless(find_spec("prometheus_client"), "Requires the Prometheus client")
class Telemetry(unittest.TestCase):
    def test_real_scrape_exposes_only_this_monitor(self):
        other = Metrics()
        other.prediction(9.0)
        metrics = Metrics()
        metrics.activate("a" * 64)
        metrics.prediction(0.02)
        metrics.prediction(0.06)
        metrics.capture("action_jump")
        metrics.reject("missing_camera")
        server, thread = metrics.start(port=0)
        try:
            opener = build_opener(ProxyHandler({}))
            with opener.open(f"http://127.0.0.1:{server.server_port}/metrics", timeout=5) as response:
                self.assertEqual(response.read(), metrics.render())
        finally:
            server.shutdown()
            server.server_close()
            thread.join(5)
        self.assertFalse(thread.is_alive())
        get = metrics.registry.get_sample_value
        self.assertEqual(get("robodatakit_predictions_total"), 2)
        self.assertEqual(get("robodatakit_prediction_seconds_count"), 2)
        self.assertAlmostEqual(get("robodatakit_prediction_seconds_sum"), 0.08)
        self.assertEqual(get("robodatakit_prediction_seconds_bucket", {"le": "0.05"}), 1)
        self.assertEqual(get("robodatakit_captures_total", {"reason": "action_jump"}), 1)
        self.assertEqual(get("robodatakit_rejections_total", {"reason": "missing_camera"}), 1)
        self.assertGreater(get("robodatakit_last_prediction_timestamp_seconds"), 0)
        self.assertNotIn(b"process_cpu_seconds", metrics.render())

    def test_labels_exclude_identifiers_and_unexpected_reasons(self):
        metrics = Metrics()
        for i in range(100):
            unknown = f"unknown-{i}"
            metrics.activate(unknown)
            metrics.capture(unknown)
            metrics.reject(unknown)
        self.assertNotIn(b"unknown-", metrics.render())
        get = metrics.registry.get_sample_value
        self.assertEqual(get("robodatakit_rejections_total", {"reason": "other"}), 100)
        self.assertEqual(get("robodatakit_captures_total", {"reason": "other"}), 100)
        self.assertEqual(get("robodatakit_release_changes_total"), 99)

    def test_reset_and_release_change_withdraw_drift_until_next_full_window(self):
        metrics = Metrics(["shoulder", "elbow"])
        get = metrics.registry.get_sample_value
        with patch("robodatakit.feedback_metrics.time.time", return_value=100):
            metrics.activate("first")
            scores = {"elbow": 0.01, "shoulder": 0.21}
            metrics.drift(scores, 0.2)
        scores["shoulder"] = 30.0
        metrics.activate("first")
        self.assertEqual(get("robodatakit_last_activation_timestamp_seconds"), 100)
        self.assertEqual(get("robodatakit_last_drift_timestamp_seconds"), 100)
        self.assertEqual(get("robodatakit_drift_psi", {"channel": "shoulder"}), 0.21)
        self.assertEqual(get("robodatakit_drift_threshold"), 0.2)
        window = metrics.collect()
        next(window)
        metrics.activate("second")
        # A scrape in progress still sees the threshold and timestamp of its original window.
        self.assertEqual([family.samples[0].value for family in window], [0.2, 100])
        self.assertEqual(list(metrics.collect()), [])
        metrics.drift(scores, 0.3)
        metrics.clear_drift()
        self.assertEqual(list(metrics.collect()), [])
        metrics.activate("first")
        self.assertEqual(get("robodatakit_release_changes_total"), 2)

    def test_invalid_values_cannot_partially_replace_a_window(self):
        metrics = Metrics()
        metrics.drift({"joint": 0.3}, 0.2)
        baseline = metrics.render()
        for bad in (-1, float("inf"), float("nan"), True):
            with self.assertRaises(ValueError):
                metrics.prediction(bad)
            with self.assertRaises(ValueError):
                metrics.drift({"joint": bad}, 0.2)
        for scores, limit in (({}, 0.2), ({"another": 0.2}, 0.3), ({"joint": 0.5}, 0)):
            with self.assertRaises(ValueError):
                metrics.drift(scores, limit)
        self.assertEqual(metrics.render(), baseline)

    def test_dashboard_queries_use_exported_metrics(self):
        from prometheus_client.parser import text_string_to_metric_families

        metrics = Metrics(["state_0"])
        metrics.drift({"state_0": 0.1}, 0.2)
        samples = {
            sample.name
            for family in text_string_to_metric_families(metrics.render().decode())
            for sample in family.samples
        }
        path = Path(__file__).resolve().parents[1] / "monitoring" / "dashboard.json"
        dashboard = json.loads(path.read_text(encoding="utf-8"))
        self.assertTrue(dashboard["panels"])
        for panel in dashboard["panels"]:
            for target in panel["targets"]:
                self.assertEqual(target["datasource"]["uid"], "robodatakit-prometheus")
                for name in re.findall(r"robodatakit_\w+", target["expr"]):
                    self.assertIn(name, samples)
