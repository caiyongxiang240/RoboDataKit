"""Teach a policy to choose a mobile activity from the same scene under two instructions."""

import numpy as np
from PIL import Image, ImageOps

from .scenario import ACTIONS, SENSOR_HZ, Scenario, recover, run_scenario, survey
from .vision_corpus import Corpus, write_corpus

APPROACH = "Find the person and approach."
SURVEY = "Continue the survey."
STATES = ["tracked", "measured", "range_m", "bearing_rad", "seconds_since_track"]
CAMERA = "front"


def _observe(obs, history, size):
    last = next((p.time for p, _ in reversed(history) if p.track_id is not None), None)
    elapsed = 0.0 if obs.track_id is not None else (obs.time - last if last is not None else -1.0)
    state = np.append(obs.state(), np.float32(elapsed))
    view = ImageOps.pad(Image.fromarray(obs.image()), (size, size))
    return np.array(view)[None], state


def scenario_demo(output, *, size=48):
    """Keep each pair of instructions for a given starting distance in the same split."""
    if type(size) is not int or not 16 <= size <= 512:
        raise ValueError("use an image size between 16 and 512")
    episodes, images, ids, prompts = [], [], [], {}
    for distance in (2.9, 3.1, 3.0):
        spec = Scenario("approach_side", distance=distance)
        for text, teacher in ((APPROACH, recover), (SURVEY, survey)):
            states, actions = [], []

            def record(obs, history):
                action = teacher(obs, history)
                pixels, state = _observe(obs, history, size)
                images.append(pixels)
                states.append(state)
                actions.append([float(a == action) for a in ACTIONS])
                return action

            run_scenario(spec, record)
            ident = f"{distance:.1f}-{teacher.__name__}"
            ids.append(ident)
            prompts[ident] = text
            episodes.append(dict(q=np.stack(states), u=np.array(actions, dtype=np.float32)))
    meta = dict(
        kind="scenario",
        fps=SENSOR_HZ,
        size=size,
        cameras=[CAMERA],
        states=STATES,
        actions=list(ACTIONS),
        scale=[1.0] * len(ACTIONS),
        train_ids=ids[:4],
        validation_ids=ids[4:],
        instructions=prompts,
    )
    boundary = sum(len(ep["u"]) for ep in episodes[:4])
    return write_corpus(
        Corpus(
            meta, episodes[:4], episodes[4:], np.stack(images[:boundary]), np.stack(images[boundary:])
        ),
        output,
    )


def run_mobile(
    policy,
    instruction,
    scenario,
    *,
    motion=None,
    camera=None,
    controller="fixed",
    tuning=None,
    decision_stride=1,
):
    """Hold an activity across sensor updates while the low-level controller keeps observing."""
    if type(decision_stride) is not int or decision_stride < 1:
        raise ValueError("decision_stride must be a positive integer")
    spec = policy.spec
    if (
        spec["kind"] != "scenario"
        or spec["states"] != STATES
        or spec["cameras"] != [CAMERA]
        or spec["actions"] != list(ACTIONS)
        or spec["fps"] != SENSOR_HZ
    ):
        raise ValueError("expected an activity policy trained on the scenario corpus")

    proposals = []

    def decide(obs, history):
        if len(history) % decision_stride:
            proposals.append(None)
            return history[-1][1]
        images, state = _observe(obs, history, spec["size"])
        scores = np.asarray(policy.predict(images, state, instruction)[0], dtype=float)
        if scores.shape != (len(ACTIONS),) or not np.isfinite(scores).all():
            raise ValueError("expected one finite score per mobile activity")
        proposals.append(scores.tolist())
        return ACTIONS[int(scores.argmax())]

    policy.reset()
    trace = run_scenario(
        scenario, decide, motion=motion, camera=camera, controller=controller, tuning=tuning
    )
    for row, proposal in zip(trace["frames"], proposals):
        row["scores"] = proposal
    trace["policy"] = dict(
        instruction=instruction,
        version=policy.report["version"],
        decision_stride=decision_stride,
        actions=list(ACTIONS),
    )
    return trace
