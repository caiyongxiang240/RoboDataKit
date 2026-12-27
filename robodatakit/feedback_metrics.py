"""Expose aggregate policy telemetry through one independent Prometheus registry."""

import math
from numbers import Real
from threading import Lock
import time

_REJECTIONS = (
    "invalid",
    "stale",
    "gap",
    "inference",
    "version",
    "missing_camera",
    "out_of_order",
    "capture_error",
    "other",
)
_CAPTURES = ("drift", "action_jump", "latency", "manual", "other")


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        raise ValueError("expected a nonnegative finite measurement")
    return float(value)


def _channels(names):
    if isinstance(names, str):
        raise ValueError("supply a collection of channel names")
    names = tuple(names)
    if (
        not names
        or not all(isinstance(name, str) and name for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("expected distinct, nonempty channel names")
    return frozenset(names)


class Metrics:
    """Count events without turning release identifiers or request data into labels."""

    def __init__(self, channels=None):
        from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

        self.registry = CollectorRegistry()
        self._lock = Lock()
        self._channels = _channels(channels) if channels is not None else None
        self._version = None
        options = dict(namespace="robodatakit", registry=self.registry)
        self._predictions = Counter("predictions", "Completed policy predictions.", **options)
        self._latency = Histogram(
            "prediction_seconds",
            "Elapsed time for a successful policy prediction.",
            buckets=(
                0.0001,
                0.00025,
                0.0005,
                0.001,
                0.0025,
                0.005,
                0.01,
                0.025,
                0.05,
                0.1,
                0.25,
                0.5,
                1,
                2,
                5,
            ),
            **options,
        )
        self._last = Gauge(
            "last_prediction_timestamp_seconds",
            "Unix time of the last successful prediction, or zero before the first.",
            **options,
        )
        self._changes = Counter(
            "release_changes", "Release changes after initial activation.", **options
        )
        self._activated = Gauge(
            "last_activation_timestamp_seconds", "Unix time of the latest release activation.", **options
        )
        self._rejections = Counter("rejections", "Rejected events by reason.", ["reason"], **options)
        self._captures = Counter("captures", "Saved trajectory clips by trigger.", ["reason"], **options)
        # Start counters at zero so the first observed event contributes to a rate.
        for reason in _REJECTIONS:
            self._rejections.labels(reason)
        for reason in _CAPTURES:
            self._captures.labels(reason)
        self._window = None
        self.registry.register(self)

    def prediction(self, seconds):
        self._latency.observe(_number(seconds))
        self._predictions.inc()
        self._last.set_to_current_time()

    def reject(self, reason):
        self._rejections.labels(reason if reason in _REJECTIONS else "other").inc()

    def capture(self, reason):
        self._captures.labels(reason if reason in _CAPTURES else "other").inc()

    def activate(self, version):
        """A repeated acknowledgment of the same release leaves all measurements intact."""
        if not isinstance(version, str) or not version:
            raise ValueError("expected a release identifier")
        with self._lock:
            if version != self._version:
                if self._version is not None:
                    self._changes.inc()
                self._version = version
                self._activated.set_to_current_time()
                self._window = None

    def clear_drift(self):
        """Withdraw the previous window while a new history accumulates."""
        with self._lock:
            self._window = None

    def drift(self, scores, threshold):
        """Replace the complete population stability index window in one operation."""
        channels = _channels(scores)
        values = {key: _number(value) for key, value in scores.items()}
        threshold = _number(threshold)
        if threshold == 0:
            raise ValueError("the drift threshold must be positive")
        with self._lock:
            if self._channels is None:
                self._channels = channels
            elif channels != self._channels:
                raise ValueError("drift channels differ from the configured schema")
            self._window = (values, threshold, time.time())

    def collect(self):
        """Give each scrape a consistent set of scores, threshold and measurement time."""
        from prometheus_client.core import GaugeMetricFamily

        with self._lock:
            window = self._window
        if window is None:
            return
        values, threshold, stamp = window
        scores = GaugeMetricFamily(
            "robodatakit_drift_psi",
            "Population stability index by monitored channel.",
            labels=["channel"],
        )
        for name, value in values.items():
            scores.add_metric([name], value)
        yield scores
        yield GaugeMetricFamily(
            "robodatakit_drift_threshold", "Population stability index threshold.", value=threshold
        )
        yield GaugeMetricFamily(
            "robodatakit_last_drift_timestamp_seconds",
            "Unix time of the last drift window.",
            value=stamp,
        )

    def render(self):
        from prometheus_client import generate_latest

        return generate_latest(self.registry)

    def start(self, host="127.0.0.1", port=9108):
        """Return the HTTP server and thread so the caller can stop both on shutdown."""
        from prometheus_client import start_http_server

        return start_http_server(port, addr=host, registry=self.registry)
