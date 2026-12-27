"""Propose frame-addressed labels and publish a separate human decision."""

from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq

from . import vlm
from .annotation_labels import fields, observations, pose_phases, propose, text, validate_labels
from .annotation_metrics import compare_labels, review_summary
from .audit import load_info, natural
from .clean_review import _unique
from .clean_tables import MAP, save_json
from .keyframes import select_keyframes
from .replay import build_replay

SCHEMA = "robodatakit.annotation/1"
FINAL = "robodatakit.annotation-final/1"
SIDE = "observation.images.side"


def _read(path):
    doc = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if not isinstance(doc, dict):
        raise ValueError("expected a JSON object")
    json.dumps(doc, allow_nan=False)
    return doc


def _digest(doc):
    blob = json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return sha256(blob.encode()).hexdigest()


def _source(root, data):
    """Bind even manually added evidence to original rows when a cut has lineage."""
    cameras = {c["key"]: c["pts"] for c in data["cameras"]}
    source = dict(run_id=data["review"]["run_id"], global_start=data["global_start"], camera_pts=cameras)
    if (root / MAP).exists():
        table = pq.read_table(root / MAP, filters=[("episode_index", "=", data["episode"])])
        if table["frame_index"].to_pylist() != data["frames"] or table["index"].to_pylist() != [
            data["global_start"] + i for i in data["frames"]
        ]:
            raise ValueError("lineage does not match the episode")
        prefix = "origin" if "origin_episode" in table.column_names else "source"
        for field in ("episode", "frame"):
            values = table[f"{prefix}_{field}"].to_pylist()
            if not all(natural(i) for i in values):
                raise ValueError("expected integer lineage IDs")
            source[f"origin_{field}"] = values
    return source


def _fixture(root, data, keys, axes, side, source):
    recorded = json.loads(files("robodatakit").joinpath("annotation_fixture.json").read_text())
    info = load_info(root)
    if (
        info.get("robot_type") != "robodatakit_annotation_demo"
        or info["total_episodes"] != 2
        or info["total_frames"] != 80
        or source.get("origin_episode") != [data["episode"]] * 40
        or source.get("origin_frame") != list(range(40))
        or data["episode"] not in (0, 1)
        or len(data["frames"]) != 40
        or list(axes) != ["z_mm", "gap_mm"]
        or side != SIDE
        or [c["key"] for c in data["cameras"]] != [SIDE, "observation.images.up"]
        or [k["frame"] for k in keys] != [0, 4, 7, 14, 20, 29, 34, 39]
    ):
        raise ValueError("--fixture only replays the bundled two-camera example with default settings")
    return recorded["answer"], recorded["boxes"][data["episode"]], recorded["model"]


def _predict(data, keys, model, port, side):
    answer, reported = vlm.infer(vlm.request_body(data, keys, model), port)
    text(reported)
    boxes = [None] * len(keys)
    observations(answer, keys, boxes)
    if side:
        images = next(c["images"] for c in data["cameras"] if c["key"] == side)
        for j, k in enumerate(keys):
            body = vlm.locate_body(images[k["frame"]], answer["target"], model)
            reply, name = vlm.infer(body, port)
            if name != reported or not isinstance(reply, dict) or "bbox_2d" not in reply:
                raise ValueError("model changed or localization response is incomplete")
            boxes[j] = reply["bbox_2d"]
    return answer, boxes, reported


def annotate(
    dataset,
    output,
    *,
    episode,
    model=None,
    fixture=False,
    port=8080,
    budget=8,
    side_camera=None,
    axes=None,
    cameras=None,
):
    """Save an unapproved draft and all replay images in a new local directory."""
    root = Path(dataset).resolve(strict=True)
    dest = Path(output).absolute()
    if dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(root):
        raise ValueError("choose a new annotation folder outside the dataset")
    if fixture == (model is not None):
        raise ValueError("choose either a local model name or the example fixture")
    if fixture:
        axes = ["z_mm", "gap_mm"] if axes is None else axes
        side_camera = SIDE if side_camera is None else side_camera
    else:
        text(model)
    data = build_replay(root, episode, review_config={}, cameras=cameras)
    keys = select_keyframes(data, budget)
    if side_camera is not None and side_camera not in [c["key"] for c in data["cameras"]]:
        raise ValueError("the fixed side camera must be one of the selected cameras")
    hints = pose_phases(data, axes)
    source = _source(root, data)
    if fixture:
        answer, boxes, reported = _fixture(root, data, keys, axes, side_camera, source)
    else:
        answer, boxes, reported = _predict(data, keys, model, port, side_camera)
    rows = observations(answer, keys, boxes)
    labels = propose(answer["task"], rows, data["times"], hints)
    validate_labels(labels, len(data["frames"]))
    draft = dict(
        schema=SCHEMA,
        episode=episode,
        source=source,
        times=data["times"],
        backend="fixture" if fixture else "local",
        model=reported,
        target=answer["target"],
        prompt_version="lift-and-hold/1",
        budget=budget,
        side_camera=side_camera,
        axes=axes,
        keyframes=keys,
        observations=rows,
        labels=labels,
    )
    draft["id"] = _digest(draft)
    template = files("robodatakit").joinpath("annotation.html").read_text(encoding="utf-8")
    payload = json.dumps(
        dict(replay=data, draft=draft), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "annotation"
        stage.mkdir()
        save_json(stage / "draft.json", draft)
        (stage / "review.html").write_text(
            template.replace("___ANNOTATION_PAYLOAD___", payload), encoding="utf-8"
        )
        stage.rename(dest)
    return draft


def finalize(draft_path, review_path, output, *, dataset=None):
    """Reject stale, malformed or contradictory reviews. A rejection never supplies a label."""
    draft = _read(draft_path)
    identity = draft.pop("id", None)
    if draft.get("schema") != SCHEMA or identity != _digest(draft):
        raise ValueError("draft changed or has an unknown version")
    review = _read(review_path)
    fields(review, "schema draft_id reviewer decision note labels")
    if review["schema"] != "robodatakit.annotation-review/1" or review["draft_id"] != identity:
        raise ValueError("review belongs to another draft")
    decision = review["decision"]
    if decision not in ("accepted", "edited", "rejected"):
        raise ValueError("expected a final review decision")
    text(review["reviewer"])
    text(review["note"], allow_empty=decision == "accepted")
    labels = review["labels"]
    validate_labels(draft["labels"], len(draft["times"]))
    validate_labels(labels, len(draft["times"]))
    if (labels != draft["labels"]) != (decision == "edited"):
        raise ValueError("review decision disagrees with the changes")
    dest = Path(output)
    if dataset is not None:
        root = Path(dataset).resolve(strict=True)
        if dest.resolve().is_relative_to(root):
            raise ValueError("write the decision outside the source")
        data = build_replay(
            root, draft["episode"], review_config={}, cameras=list(draft["source"]["camera_pts"])
        )
        if draft["source"] != _source(root, data):
            raise ValueError("source recording changed since annotation")
    if dest.suffix.lower() != ".json" or dest.is_symlink():
        raise ValueError("choose a new .json file")
    approved = decision != "rejected"
    result = dict(
        review,
        schema=FINAL,
        episode=draft["episode"],
        source=draft["source"],
        times=draft["times"],
        backend=draft["backend"],
        model=draft["model"],
        labels=labels if approved else None,
        comparison=compare_labels(draft["labels"], labels, draft["times"]) if approved else None,
    )
    result["id"] = _digest(result)
    with dest.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")
    return result


def summarize(paths):
    records = []
    for path in paths:
        doc = _read(path)
        identity = doc.pop("id", None)
        if doc.get("schema") != FINAL or identity != _digest(doc):
            raise ValueError("expected an intact finalized annotation")
        records.append(doc)
    return review_summary(records)


COMMANDS = ("annotate", "finalize-annotation", "annotation-stats")


def register(commands):
    cmd = commands.add_parser("annotate", help="Propose video labels for local human review")
    cmd.add_argument("dataset", type=Path)
    cmd.add_argument("--episode", type=int, required=True)
    cmd.add_argument("--output", type=Path, required=True)
    backend = cmd.add_mutually_exclusive_group(required=True)
    backend.add_argument("--model", help="Local llama-server model alias")
    backend.add_argument("--fixture", action="store_true", help="Replay recorded demo responses offline")
    cmd.add_argument("--port", type=int, default=8080, help="Local HTTP port on 127.0.0.1")
    cmd.add_argument("--budget", type=int, default=8)
    cmd.add_argument("--camera", dest="cameras", action="append")
    cmd.add_argument("--side-camera", help="Fixed side view for object localization and lift assessment")
    cmd.add_argument(
        "--axes", nargs=2, metavar=("HEIGHT", "GAP"), help="Measured height and opening axis names"
    )
    final = commands.add_parser(
        "finalize-annotation", help="Bind one review to a verified draft and dataset"
    )
    final.add_argument("dataset", type=Path)
    final.add_argument("--draft", dest="draft_path", type=Path, required=True)
    final.add_argument("--review", dest="review_path", type=Path, required=True)
    final.add_argument("--output", type=Path, required=True)
    stats = commands.add_parser("annotation-stats", help="Pool agreement across finalized annotations")
    stats.add_argument("paths", type=Path, nargs="+")


def dispatch(args):
    params = vars(args).copy()
    command = params.pop("command")
    if command == "annotate":
        doc = annotate(**params)
        print(f"pending · {doc['backend']} · {doc['labels']['outcome']} · {args.output / 'review.html'}")
    elif command == "finalize-annotation":
        doc = finalize(**params)
        print(f"{doc['decision']} · {args.output}")
    else:
        print(json.dumps(summarize(args.paths), indent=2, allow_nan=False))
    return 0
