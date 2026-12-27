"""Run one policy beside a controller and retain reviewable evidence of sustained changes."""

from collections import deque
from pathlib import Path
import secrets
from threading import RLock
from time import perf_counter_ns

import numpy as np

from .batch_store import atomic_json, digest
from .deployment import check_tensor, load_release
from .feedback_capture import Recorder, reviewed
from .feedback_drift import Window, build_profile, channels, features, initial_noise, read_profile
from .feedback_metrics import Metrics


def _limit(value, name):
    if value is not None and (type(value) not in (int, float) or not np.isfinite(value) or value <= 0):
        raise ValueError(f"{name} must be finite and positive")
    return value


def _stamp(value):
    return type(value) is int and 0 <= value < 2**63


class Monitor:
    """Serialize observations, reset incomplete windows on gaps and switch only verified releases."""

    def __init__(
        self,
        store,
        version,
        profile,
        inbox,
        *,
        backend="onnx",
        session=None,
        metrics=None,
        window=64,
        threshold=0.25,
        persistence=3,
        before=8,
        after=8,
        jump=None,
        latency_ms=None,
    ):
        self.store = Path(store)
        self.backend = backend
        self.lock = RLock()
        self.closed = False
        if session is not None and (not isinstance(session, str) or not session.strip()):
            raise ValueError("supply a nonempty session name")
        self.session = digest(session or secrets.token_hex(32))
        self.settings = dict(size=window, threshold=threshold, persistence=persistence)
        self.jump = _limit(jump, "jump")
        self.latency_ms = _limit(latency_ms, "latency_ms")
        self.release, self.profile, self.window = self._prepare(version, profile)
        self.schema = self.release.manifest["schema"]
        self.metrics = metrics or Metrics(channels(self.schema))
        self.metrics.activate(version)
        self.metrics.clear_drift()
        self.states = deque(maxlen=self.schema["history"])
        self.last_stamp = self.previous = None
        self.recorder = Recorder(inbox, self.metrics, before=before, after=after)

    @property
    def version(self):
        return self.release.manifest["id"]

    def _prepare(self, version, path):
        release = load_release(self.store, version, backend=self.backend)
        profile = read_profile(path, release.manifest, self.backend)
        return release, profile, Window(profile, release.manifest["schema"], **self.settings)

    def switch(self, version, profile, *, expected_version):
        with self.lock:
            original = self.release
            if self.closed or self.version != expected_version:
                raise ValueError("inactive release")
        candidate, reference, window = self._prepare(version, profile)
        if (
            original.manifest["schema"] != candidate.manifest["schema"]
            or candidate.inputs != original.inputs
        ):
            raise ValueError("incompatible observation or action contract")
        with self.lock:
            if self.closed or original is not self.release:
                raise ValueError("release changed during verification")
            self.reset("switch")
            self.release, self.profile, self.window = candidate, reference, window
            self.metrics.activate(version)

    def reject(self, reason):
        self.metrics.reject(reason)

    def reset(self, reason):
        with self.lock:
            self.recorder.reset(reason)
            self.last_stamp = self.previous = None
            self.states.clear()
            self.window.reset()
            self.metrics.clear_drift()

    def _inputs(self, stamp_ns, state, rgb, clocks):
        check_tensor("state", state, (np.dtype("float32"), (self.schema["state_dim"],)))
        cameras = self.schema["cameras"]
        if (
            not isinstance(rgb, dict)
            or not isinstance(clocks, dict)
            or set(rgb) != set(cameras)
            or set(clocks) != set(cameras)
        ):
            raise ValueError("expected every configured camera")
        inputs = {}
        if cameras:
            _, _, h, w = self.schema["rgb_shape"]
            for name in cameras:
                check_tensor("frame", rgb[name], (np.dtype("uint8"), (h, w, 3)))
                if not _stamp(clocks[name]) or clocks[name] > stamp_ns:
                    raise ValueError("invalid camera timestamp")
            inputs["rgb"] = np.stack([rgb[k].transpose(2, 0, 1) for k in cameras])[None]
        if "noise" in self.release.inputs:
            inputs["noise"] = initial_noise(self.schema, stamp_ns)
        self.states.append(state.copy())
        self.last_stamp = stamp_ns
        if len(self.states) < self.states.maxlen:
            return None
        inputs["state"] = np.stack(self.states)[None]
        return inputs

    def observe(self, stamp_ns, state, rgb, *, camera_stamps=None):
        """Consume a single aligned decision. A missing history produces no command."""
        with self.lock:
            if self.closed:
                raise RuntimeError("monitor is closed")
            if not _stamp(stamp_ns) or (self.last_stamp is not None and stamp_ns <= self.last_stamp):
                self.reject("out_of_order")
                self.reset("out_of_order")
                return None
            clocks = (
                camera_stamps
                if camera_stamps is not None
                else {k: stamp_ns for k in self.schema["cameras"]}
            )
            try:
                inputs = self._inputs(stamp_ns, state, rgb, clocks)
            except (ValueError, TypeError, KeyError, IndexError):
                self.reject("invalid")
                self.reset("invalid")
                return None
            if inputs is None:
                return None
            start = perf_counter_ns()
            try:
                action = self.release.predict(inputs)
                check_tensor("prediction", action, self.release.output)
            except Exception:
                self.reject("inference")
                self.reset("inference")
                return None
            elapsed = (perf_counter_ns() - start) / 1e9
            self.metrics.prediction(elapsed)
            scores, drift = self.window.update(features(inputs, action))
            if scores:
                self.metrics.drift(scores, self.window.threshold)
            delta = (
                0.0
                if self.previous is None
                else float(np.max(np.abs(action[0, 0].astype(np.float64) - self.previous)))
            )
            self.previous = action[0, 0].copy()
            reason = None
            if drift:
                reason = "drift"
            elif self.jump and delta > self.jump:
                reason = "action_jump"
            elif self.latency_ms and elapsed * 1000 > self.latency_ms:
                reason = "latency"
            event = None
            if reason:
                event = dict(
                    reason=reason,
                    session=self.session,
                    release=self.version,
                    backend=self.backend,
                    profile=self.profile["id"],
                    model=self.release.manifest["model"],
                    schema=self.schema,
                    scores=scores,
                    drift=drift,
                    max_jump=delta,
                    window=self.settings,
                    jump_limit=self.jump,
                    latency_limit_ms=self.latency_ms,
                )
            frame = {k: v[0] for k, v in inputs.items()}
            frame.update(
                stamps=np.int64(stamp_ns),
                prediction=action[0],
                seconds=elapsed,
                camera_stamps=np.asarray([clocks[k] for k in self.schema["cameras"]], dtype=np.int64),
            )
            self.recorder.push(frame, event)
            return dict(version=self.version, stamp_ns=stamp_ns, action=action[0].tolist())

    def close(self):
        with self.lock:
            if not self.closed:
                self.closed = True
                self.recorder.close()


def load_monitor(store, version, profile, inbox, **kwargs):
    return Monitor(store, version, profile, inbox, **kwargs)


def iterate(store, version, *, source, stream, inbox, output, mlflow=None, **settings):
    """Offer an ONNX candidate for explicit activation only after held-out and parity checks."""
    from .deploy_export import export_release, verify_release
    from .feedback_train import adapt

    release = load_release(store, version)
    output = Path(output)
    if any(output.resolve().is_relative_to(Path(root).resolve()) for root in (store, inbox)):
        raise ValueError("write the training run outside the release store and incident inbox")
    report = adapt(
        source,
        stream=stream,
        mlflow=mlflow,
        release=release.manifest,
        clips=list(reviewed(inbox, release.manifest)),
        output=output,
        **settings,
    )
    result = dict(
        format="robodatakit.iteration/1",
        parent=version,
        adaptation=report["id"],
        parent_mae=report["parent_mae"],
        candidate_mae=report["candidate_mae"],
        accepted=report["accepted"],
        candidate=None,
    )
    if report["accepted"]:
        run = output / "run"
        data = output / "stream"
        n = sum(r["decisions"] for r in report["training"]) + len(report["replay_indices"])
        candidate = export_release(run, store=store, stream=data, samples=n)
        if (
            candidate["checkpoint_sha256"] != report["candidate_checkpoint"]
            or candidate["weights_sha256"] != report["candidate_weights_sha256"]
            or candidate["stream_id"] != report["stream_id"]
        ):
            raise ValueError("candidate changed after evaluation")
        verified = verify_release(store, candidate["id"], source=run, stream=data, samples=n)
        if verified["verification"]["decisions"] != n:
            raise ValueError("incomplete candidate verification")
        profile = build_profile(
            store, candidate["id"], stream=data, output=output / "profile.json", bins=min(n, 4)
        )
        result.update(
            candidate=candidate["id"], profile=profile["id"], verification=verified["verification"]
        )
    result["id"] = digest(result)
    atomic_json(output / "iteration.json", result)
    return result
