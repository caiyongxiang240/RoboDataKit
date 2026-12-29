"""Track the same person detections twice and score identity only after association."""

from collections import defaultdict

from .audit import finite, natural
from .identity_tracker import Tracker, describe
from .perception_camera import _check_rgb
from .perception_metrics import _objects, evaluate_frames

METHODS = ("motion", "appearance")
HORIZON_S = 3.0


def _check_rate(hz):
    if not finite(hz) or hz <= 0:
        raise ValueError("expected a positive frame rate")


def track_sequence(detector, images, *, score_threshold=0.5, hz=25):
    """Yield both assignments for each consecutive RGB frame, without annotations.

    Each method has a private track history. The detector runs once per frame.
    Only the box, score and image descriptor cross the association boundary.
    """
    _check_rate(hz)
    if not finite(score_threshold) or not 0 <= score_threshold <= 1:
        raise ValueError("expected a score threshold in [0, 1]")
    trackers = {m: Tracker(method=m, max_gap_s=HORIZON_S) for m in METHODS}
    for index, image in enumerate(images):
        _check_rgb(image)
        detections = detector(image)
        _objects(detections, predictions=True)
        inputs = [
            dict(box=list(p["box"]), score=p["score"], feature=describe(image, p["box"]))
            for p in detections
            if p["score"] >= score_threshold
        ]
        result = {}
        for method, tracker in trackers.items():
            ids = tracker.update(index / hz, inputs)
            result[method] = [
                dict(box=p["box"], score=p["score"], track_id=ids[i]) for i, p in enumerate(inputs)
            ]
        yield result


def _histories(frames, scores, threshold):
    histories = defaultdict(list)
    assigned = set()
    tracks = set()
    for frame, row in zip(frames, scores["frames"]):
        sequence, number = frame["sequence"], frame["frame"]
        ids = [p.get("track_id") for p in frame["predictions"]]
        if any(not natural(t) or t == 0 for t in ids) or len(set(ids)) != len(ids):
            raise ValueError("expected distinct positive integer track IDs within each frame")
        for prediction in frame["predictions"]:
            if prediction["score"] >= threshold:
                tracks.add((sequence, prediction["track_id"]))
        matched = {m["truth"]: ids[m["prediction"]] for m in row["matches"]}
        for i, truth in enumerate(frame["truth"]):
            track = matched.get(i)
            histories[sequence, truth["id"]].append((number, track))
            if track is not None:
                assigned.add((sequence, number, track))
    return histories, assigned, len(tracks)


def evaluate_tracks(frames, *, score_threshold=0.5, iou_threshold=0.5, hz=25):
    """Compare consecutive matches for each annotated person on the original frame clock.

    A changed assignment counts as a switch even after a gap. A fragmentation
    is a gap of at least one missed annotation between matches while the
    person remains labeled, regardless of whether the track number changes.
    A return within three seconds of the last match is correct only if the
    same track returns without having matched a different person in between.
    """
    _check_rate(hz)
    scores = evaluate_frames(frames, score_threshold=score_threshold, iou_threshold=iou_threshold)
    histories, assigned, tracks = _histories(frames, scores, score_threshold)
    switches, returns = [], []
    transitions = 0
    for (sequence, identity), history in sorted(histories.items()):
        last = None
        for index, (number, track) in enumerate(sorted(history)):
            if track is None:
                continue
            if last is not None:
                previous_index, previous_frame, previous_track = last
                transitions += 1
                elapsed = number - previous_frame
                event = dict(
                    sequence=sequence,
                    id=identity,
                    previous_frame=previous_frame,
                    frame=number,
                    previous_track=previous_track,
                    track_id=track,
                    gap_frames=elapsed - 1,
                )
                if track != previous_track:
                    switches.append(event)
                # The annotation list advances once per labeled frame. Any missing
                # annotation breaks the evidence for continuous visibility.
                if elapsed > 1 and elapsed == index - previous_index:
                    eligible = elapsed <= HORIZON_S * hz
                    borrowed = any(
                        (sequence, f, previous_track) in assigned
                        for f in range(previous_frame + 1, number)
                    )
                    correct = track == previous_track and not borrowed
                    returns.append(
                        dict(
                            event,
                            eligible=eligible,
                            borrowed=borrowed,
                            correct=correct if eligible else None,
                        )
                    )
            last = index, number, track

    adjacent = sum(e["gap_frames"] == 0 for e in switches)
    eligible = sum(e["eligible"] for e in returns)
    same = sum(e["eligible"] and e["previous_track"] == e["track_id"] for e in returns)
    correct = sum(e["correct"] is True for e in returns)
    detection = scores["summary"]
    summary = {k: detection[k] for k in ("frames", "tp", "fp", "fn", "precision", "recall")}
    summary.update(
        identities=len(histories),
        tracks=tracks,
        transitions=transitions,
        switches=len(switches),
        adjacent_switches=adjacent,
        gap_switches=len(switches) - adjacent,
        fragmentations=len(returns),
        eligible_returns=eligible,
        changed_returns=eligible - same,
        borrowed_returns=same - correct,
        correct_returns=correct,
        return_rate=correct / eligible if eligible else None,
    )
    return dict(summary=summary, switches=switches, returns=returns)
