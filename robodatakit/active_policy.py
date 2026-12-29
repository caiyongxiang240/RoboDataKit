"""Factor recovery into the first scan time and the direction of each scan."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from .active_memory import Memory
from .batch_store import digest
from .bench_engine import policy_for
from .search_policy import make_policy, validate_timer
from .vla_scenario import APPROACH

ARMS = (
    "History",
    "Wait once",
    "Hold",
    "Legacy timer",
    "Selected timer",
    "Timing only",
    "Direction only",
    "Masked",
    "Active",
    "GRU",
)
ADAPTIVE = ("Timing only", "Active", "Masked", "GRU")
DIRECTED = ("Direction only", "Active", "GRU")
SOURCE = digest(
    {
        name: sha256(Path(__file__).with_name(name + ".py").read_bytes()).hexdigest()
        for name in ("active_policy", "active_memory", "search_policy", "bench_probe")
    }
)


def command(arm, memory, requested, phase):
    """Change the start condition once. Keep the selected scan and pause cadence."""
    if phase is None:
        if arm in ADAPTIVE:
            age = memory["age_s"]
            edge = abs(memory["bearing_rad"]) + memory["sigma_rad"]
            if age >= min(2.6, 1.0 + 3.0 * memory["return_probability"]):
                reason = "The gap exceeded the probability-based wait"
            elif age >= 1.0 and arm != "Masked" and edge >= 0.37:
                reason = "The forecast reached the edge of the central view"
            else:
                return "wait", 0, None, "Wait for evidence"
        elif requested == "wander":
            reason = "History requested a search"
        else:
            return requested, 0, None, "Follow History"
        phase = 0
    else:
        reason = "Repeat the selected scan cycle"
    return "wander", 0, phase, reason


class Policy:
    """The controller receives a signed turn only with a delivered search request."""

    def __init__(self, arm, base, memory=None, timer=None):
        self.arm = arm
        self.base = base
        self.memory = memory
        self.timer = timer

    def reset(self):
        self.base.reset()
        if self.memory:
            self.memory.reset()
        self.phase = None
        self.seen = False

    def decide(self, images, states, times, odometry, captures):
        action = self.base.predict(images, states, times, APPROACH)
        turn = 0
        state = None
        reason = "Follow the comparison policy"
        if self.arm == "Hold":
            if states[-1, 0]:
                self.seen = True
            elif self.seen:
                action, reason = "wait", "Hold after losing the track"
        if self.memory:
            state = self.memory.update(states, times, odometry, captures)
            if states[-1, 0]:
                self.phase = None
                self.seen = True
                reason = "Follow the visible track"
            elif self.seen and state is not None:
                action, turn, phase, reason = command(self.arm, state, action, self.phase)
                if phase is not None:
                    scan = self.timer["scan_calls"]
                    offset = phase - self.timer["wait_calls"]
                    self.phase = phase + 1
                    if offset < 0 or offset % (scan + self.timer["pause_calls"]) >= scan:
                        action, reason = "wait", "Pause between scans"
                    elif self.arm in DIRECTED and abs(state["bearing_rad"]) >= 0.04:
                        turn = 1 if state["bearing_rad"] > 0 else -1
        return dict(action=action, turn=turn, memory=state, reason=reason)


def build(arm, models, seed, *, timers=None, model=None):
    """Construct an isolated policy from a benchmark checkpoint and frozen development estimates."""
    if isinstance(arm, dict) or arm in (
        "History",
        "Wait once",
        "Hold",
        "Legacy timer",
        "Selected timer",
    ):
        candidate = "History" if arm == "Hold" else arm
        if arm in ("Legacy timer", "Selected timer"):
            candidate = timers["legacy" if arm == "Legacy timer" else "revised"]
        spec, custom = make_policy(candidate, models, seed)
        return dict(spec, source34=SOURCE, strategy=arm), Policy(arm, custom or policy_for(spec))
    if arm not in ARMS:
        raise ValueError("unknown recovery policy")
    base, _ = make_policy("History", models, seed)
    timer = validate_timer(timers["revised"])
    spec = dict(
        mode="active", arm=arm, seed=seed, base=base, model=digest(model), timer=timer, source34=SOURCE
    )
    memory = Memory(model, recurrent=arm == "GRU", masked=arm == "Masked")
    return spec, Policy(arm, policy_for(base), memory, timer)
