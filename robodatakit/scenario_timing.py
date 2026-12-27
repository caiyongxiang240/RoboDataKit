"""Schedule asynchronous camera readings and make causal selections on an integer clock."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from heapq import heappop, heappush
from math import isfinite, lcm

from .scenario import MOTION_HZ, SENSOR_HZ

_CHANNELS = ("rgb", "depth")
_ORDER = ("rgb", "depth", "rgb_ready", "depth_ready", "decision")


def _nonnegative(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _packet(channel, index):
    if channel not in _CHANNELS:
        raise ValueError("choose the rgb or depth channel")
    _nonnegative(index, "packet index")


@dataclass(frozen=True)
class Timing:
    """Define acquisition rates, transport delays and decision budgets for one run.

    Each override replaces the channel delay for one zero-based packet index.
    Physical offsets apply to the simulated sensors at capture time.
    """

    rgb_hz: int = SENSOR_HZ
    depth_hz: int = SENSOR_HZ
    decision_hz: int = SENSOR_HZ
    rgb_delay_ms: int = 0
    depth_delay_ms: int = 0
    inference_ms: int = 0
    command_ms: int = 0
    deadline_ms: int = 100
    ttl_ms: int = 500
    max_age_ms: int = 250
    max_skew_ms: int = 100
    arrival_overrides: tuple[tuple[str, int, int], ...] = ()
    mount_pitch_rad: float = 0.0
    gait_phase_ticks: int = 0
    depth_bias_m: float = 0.0

    def __post_init__(self):
        for name, value in vars(self).items():
            if name.endswith("_hz") and (type(value) is not int or not 1 <= value <= 240):
                raise ValueError(f"{name} must be an integer rate from 1 to 240 Hz")
            if name.endswith("_ms"):
                _nonnegative(value, name)
        if type(self.gait_phase_ticks) is not int:
            raise ValueError("gait_phase_ticks must be an integer")
        for value in (self.mount_pitch_rad, self.depth_bias_m):
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError("mount pitch and depth bias must be finite numbers")

        if not isinstance(self.arrival_overrides, (list, tuple)):
            raise ValueError("expected a sequence of arrival overrides")
        overrides = {}
        for item in self.arrival_overrides:
            if not isinstance(item, (list, tuple)) or len(item) != 3:
                raise ValueError("each arrival override needs a channel, packet index and delay in ms")
            channel, index, delay = item
            _packet(channel, index)
            _nonnegative(delay, "packet delay")
            if (channel, index) in overrides:
                raise ValueError("specify only one delay per packet")
            overrides[channel, index] = delay
        entries = tuple((c, i, overrides[c, i]) for c, i in sorted(overrides))
        object.__setattr__(self, "arrival_overrides", entries)

    @property
    def hz(self) -> int:
        """Use the smallest clock that represents every sample period and millisecond exactly."""
        return lcm(1000, MOTION_HZ, SENSOR_HZ, self.rgb_hz, self.depth_hz, self.decision_hz)

    def ticks(self, ms: int) -> int:
        _nonnegative(ms, "duration in milliseconds")
        return ms * (self.hz // 1000)

    def delay(self, channel: str, index: int) -> int:
        """Return the effective transport delay in simulation ticks."""
        _packet(channel, index)
        key = (channel, index)
        i = bisect_left(self.arrival_overrides, key)
        if i < len(self.arrival_overrides) and self.arrival_overrides[i][:2] == key:
            return self.ticks(self.arrival_overrides[i][2])
        return self.ticks(self.rgb_delay_ms if channel == "rgb" else self.depth_delay_ms)

    def horizon(self, duration_s: float) -> int:
        """Include exact decimal boundaries even when a product rounds down by one tick."""
        if type(duration_s) not in (int, float) or not isfinite(duration_s) or duration_s < 0:
            raise ValueError("duration_s must be finite and nonnegative")
        end = int(duration_s * self.hz)
        if end / self.hz > duration_s:
            return end - 1
        return end + int((end + 1) / self.hz <= duration_s)

    def events(self, duration_s: float):
        """Yield (tick, kind, index) through the inclusive horizon, starting at tick zero.

        Captures precede deliveries at the same tick. Decisions see every delivery at that
        instant. The packet index breaks ties between simultaneous arrivals on one channel.
        """
        hz = self.hz
        end = self.horizon(duration_s)
        periods = {
            "rgb": hz // self.rgb_hz,
            "depth": hz // self.depth_hz,
            "decision": hz // self.decision_hz,
        }
        # Only the next periodic events and packets in transit occupy the queue.
        queue = [(0, priority, 0) for priority, kind in enumerate(_ORDER) if kind in periods]
        while queue:
            tick, priority, index = heappop(queue)
            kind = _ORDER[priority]
            yield tick, kind, index
            if kind in periods and tick + periods[kind] <= end:
                heappush(queue, (tick + periods[kind], priority, index + 1))
            if kind in _CHANNELS:
                ready = tick + self.delay(kind, index)
                if ready <= end:
                    heappush(queue, (ready, _ORDER.index(kind + "_ready"), index))


class Inbox:
    """Keep the newest delivered capture on each channel for one forward simulation."""

    def __init__(self, timing: Timing):
        if not isinstance(timing, Timing):
            raise ValueError("expected a Timing configuration")
        self._age = timing.ticks(timing.max_age_ms)
        self._skew = timing.ticks(timing.max_skew_ms)
        self._latest = {}
        self._now = 0

    def _advance(self, tick):
        _nonnegative(tick, "clock tick")
        if tick < self._now:
            raise ValueError("delivery and selection times must be nondecreasing")
        self._now = tick

    def deliver(self, channel: str, index: int, capture_tick: int, available_tick: int) -> bool:
        """Accept only a strictly newer capture, even if an older packet arrives later."""
        _packet(channel, index)
        _nonnegative(capture_tick, "capture tick")
        _nonnegative(available_tick, "availability tick")
        if capture_tick > available_tick:
            raise ValueError("a packet cannot arrive before capture")
        self._advance(available_tick)
        if channel in self._latest and capture_tick <= self._latest[channel][0]:
            return False
        self._latest[channel] = capture_tick, index
        return True

    def select(self, now_tick: int) -> dict[str, int | None]:
        """Measure age and intersensor skew from capture times. Boundaries are inclusive."""
        self._advance(now_tick)
        selected = {"rgb": None, "depth": None}
        for channel, (capture, index) in self._latest.items():
            if now_tick - capture <= self._age:
                selected[channel] = index
        if None not in selected.values():
            rgb, depth = (self._latest[c][0] for c in _CHANNELS)
            if abs(rgb - depth) > self._skew:
                selected["rgb" if rgb < depth else "depth"] = None
        return selected
