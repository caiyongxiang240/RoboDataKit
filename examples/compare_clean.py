"""Build a self-contained visual comparison of one source episode and its exported pieces."""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from robodatakit.replay import build_replay


def _view(root, episode, keys, skew=None):
    # Decode each dataset independently, so we can see the actual re-encoded output.
    data = build_replay(root, episode=episode, width=384, cameras=keys, max_skew_ms=skew)
    if data["frames"] != list(range(len(data["times"]))):
        raise ValueError("comparison requires dense source and output frame numbers")
    return dict(
        episode=episode,
        start=data["global_start"],
        times=data["times"],
        images=[c["images"] for c in data["cameras"]],
        pts=[c["pts"] for c in data["cameras"]],
    )


def compare_clean(source, cleaned, episode, output):
    source, cleaned, output = map(Path, (source, cleaned, output))
    if output.suffix.lower() != ".html" or any(
        output.resolve().is_relative_to(root.resolve()) for root in (source, cleaned)
    ):
        raise ValueError("choose a new HTML file outside both datasets")
    if output.exists():
        raise FileExistsError(output)
    audit = cleaned / "robodatakit"
    report = json.loads((audit / "report.json").read_text(encoding="utf-8"))
    keys = report["policy"]["exported_cameras"]
    plans = [p for p in report["plans"] if p["source_episode"] == episode]
    if len(plans) != 1 or not keys:
        raise ValueError("choose an episode listed in the cleaning plan with exported cameras")
    plan = plans[0]
    before = _view(source, episode, keys, report["policy"]["max_skew_ms"])
    after = {}
    n = len(before["times"])
    if n != plan["length"]:
        raise ValueError("source length disagrees with the report")
    # A gap is explicit. In particular, never show a retained neighbour for a removed frame.
    mapping = [None] * n
    for seg in report["segments"]:
        if seg["source_episode"] != episode:
            continue
        out = seg["episode_index"]
        after[out] = _view(cleaned, out, keys)
        if len(after[out]["times"]) != seg["source_to"] - seg["source_from"]:
            raise ValueError("output segment length disagrees with the report")
        for j, f in enumerate(range(seg["source_from"], seg["source_to"])):
            mapping[f] = [out, j]

    lineage = pq.read_table(audit / "lineage.parquet", filters=[("source_episode", "=", episode)])
    seen = set()
    for row in lineage.to_pylist():
        f, ep, j = row["source_frame"], row["episode_index"], row["frame_index"]
        if (
            not 0 <= f < n
            or f in seen
            or mapping[f] != [ep, j]
            or row["source_index"] != before["start"] + f
            or row["index"] != after[ep]["start"] + j
            or abs(before["times"][f] - row["source_timestamp"]) > 1e-6
            or abs(after[ep]["times"][j] - row["timestamp"]) > 1e-6
        ):
            raise ValueError(f"frame mapping disagrees with lineage at source frame {f}")
        seen.add(f)
        for k, key in enumerate(keys):
            for actual, expected in (
                (before["pts"][k][f], row[key + "/source_pts_s"]),
                (after[ep]["pts"][k][j], row["output_pts_s"]),
            ):
                if actual is None or abs(actual - expected) > 1e-6:
                    raise ValueError(f"{key}: PTS mismatch at source frame {f}")
    if len(seen) != plan["kept_frames"] or len(seen) != sum(m is not None for m in mapping):
        raise ValueError("incomplete lineage")
    data = dict(keys=keys, before=before, after=after, mapping=mapping, retained=len(seen))
    payload = json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    with output.open("x", encoding="utf-8") as dst:
        dst.write(template.replace("__DATA__", payload))
    print(f"Episode {episode}: {n} source frames -> {len(seen)} across {len(after)} episodes. {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("cleaned", type=Path)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        compare_clean(args.source, args.cleaned, args.episode, args.output)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.error(str(exc))
