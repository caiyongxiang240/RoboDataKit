"""Evaluate Higher Order Tracking Accuracy on annotated camera recordings.

The definitions follow Luiten et al. (https://arxiv.org/abs/2009.07736) and the
global alignment procedure in https://github.com/JonathonLuiten/TrackEval.
"""

from collections import Counter, defaultdict
from math import fsum, sqrt
from sys import float_info

from .audit import finite, natural
from .identity_tracker import _assign
from .perception_metrics import _iou, _objects

THRESHOLDS = tuple(i / 20 for i in range(1, 20))


def _observations(frames, threshold):
    """Namespace both identity streams by recording and retain the detector cutoff."""
    seen = set()
    for frame in frames:
        sequence = frame.get("sequence") if isinstance(frame, dict) else None
        if not isinstance(sequence, str) or not sequence.strip() or not natural(frame.get("frame")):
            raise ValueError("expected a sequence name and a nonnegative integer frame number")
        key = sequence, frame["frame"]
        if key in seen:
            raise ValueError(f"duplicate frame {key}")
        seen.add(key)

        truth, predictions = frame.get("truth"), frame.get("predictions")
        _objects(truth, predictions=False)
        _objects(predictions, predictions=True)
        tracks = [p.get("track_id") for p in predictions]
        if any(not natural(t) or not t for t in tracks) or len(set(tracks)) != len(tracks):
            raise ValueError("expected distinct positive integer track IDs within each frame")
        kept = [p for p in predictions if p["score"] >= threshold]
        people = [(sequence, t["id"]) for t in truth]
        labels = [(sequence, p["track_id"]) for p in kept]
        overlap = [[_iou(t["box"], p["box"]) for p in kept] for t in truth]
        yield people, labels, overlap


def _align(observations):
    """Reward repeated evidence for a pairing while discounting competing overlaps."""
    truth, predictions, support = Counter(), Counter(), Counter()
    for people, labels, overlap in observations:
        truth.update(people)
        predictions.update(labels)
        columns = [fsum(column) for column in zip(*overlap)]
        for person, row in zip(people, overlap):
            total = fsum(row)
            for label, value, column in zip(labels, row, columns):
                union = total + column - value
                if union > float_info.epsilon:
                    support[person, label] += value / union
    alignment = {
        (person, label): weight / (truth[person] + predictions[label] - weight)
        for (person, label), weight in support.items()
    }
    return (truth, predictions), alignment


def _pairings(observations, alignment):
    """Choose one assignment per frame before testing the nineteen overlap thresholds."""
    pairings = defaultdict(list)
    for people, labels, overlap in observations:
        if not people or not labels:
            continue
        # Negative rewards make every real edge cheaper than the solver's unit-cost
        # dummy edges. This maximizes the weighted overlap on a rectangular matrix.
        costs = [
            [-alignment.get((person, label), 0.0) * value for label, value in zip(labels, row)]
            for person, row in zip(people, overlap)
        ]
        for i, j in enumerate(_assign(costs)):
            if j is not None and overlap[i][j] > 0:
                pairings[people[i], labels[j]].append(overlap[i][j])
    return pairings


def _score(threshold, lengths, pairings):
    truth, predictions = lengths
    contributions = []
    tp = 0
    for (person, label), overlaps in pairings.items():
        n = sum(v >= threshold - float_info.epsilon for v in overlaps)
        tp += n
        # Each of the n matching detections contributes its trajectory Jaccard score.
        contributions.append(n * n / (truth[person] + predictions[label] - n))
    fn = sum(truth.values()) - tp
    fp = sum(predictions.values()) - tp
    detection = tp / max(1, tp + fp + fn)
    association = fsum(contributions) / max(1, tp)
    return dict(
        alpha=threshold,
        tp=tp,
        fp=fp,
        fn=fn,
        DetA=detection,
        AssA=association,
        HOTA=sqrt(detection * association),
    )


def evaluate_hota(frames, *, score_threshold=0.5):
    """Pool matched detections across sequences and average each metric over thresholds.

    This offline metric uses the entire recording to assign boxes. It never supplies
    observations or identities to the online tracker.
    """
    if not finite(score_threshold) or not 0 <= score_threshold <= 1:
        raise ValueError("expected a score threshold in [0, 1]")
    if not isinstance(frames, list):
        raise ValueError("expected a list of annotated frames")
    observations = list(_observations(frames, score_threshold))
    lengths, alignment = _align(observations)
    pairings = _pairings(observations, alignment)
    rows = [_score(t, lengths, pairings) for t in THRESHOLDS]
    means = {k: fsum(r[k] for r in rows) / len(rows) for k in ("DetA", "AssA", "HOTA")}
    return dict(**means, thresholds=rows)
