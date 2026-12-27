"""Carry original acquisition times through cuts and physical train/validation exports."""

import numpy as np
import pyarrow.parquet as pq

from .audit import load_info
from .clean_tables import MAP, save_json, source_tasks
from .conversion_events import select_events, write_events
from .conversion_model import EPS, validate
from .convert_lerobot import META, _metadata, read_lerobot


def preserve_conversion(root, out):
    """Join on the immediate input row, keeping the new playback grid and local IDs."""
    if not (root / META).exists():
        if (root / MAP).exists() and "state_time" in pq.read_schema(root / MAP).names:
            raise ValueError("missing conversion metadata for acquisition clocks")
        return
    parent = read_lerobot(root)
    validate(parent)
    child = pq.read_table(out / MAP)
    previous = pq.read_table(root / MAP).take(child["source_index"])
    for field in ("index", "task_index"):
        if not previous[field].equals(child[f"source_{field}"]):
            raise ValueError(f"conversion lineage mismatch for {field}")
    for field in ("episode", "frame"):
        if not previous[f"{field}_index"].equals(child[f"source_{field}"]):
            raise ValueError(f"conversion lineage mismatch for {field}")

    # A camera can inherit a capture time only if the encoder selected that exact
    # input row's playback frame. A neighbouring frame would carry a different clock.
    clocks = ["source_timestamp", "state_time"]
    for key in parent.episodes[0].cameras:
        pts = f"{key}/source_pts_s"
        if not np.allclose(child[pts], previous["output_pts_s"], rtol=0, atol=EPS):
            raise ValueError(f"{key}: selected video frame disagrees with conversion lineage")
        clocks.extend((pts, f"{key}/skew_ms"))
    for field in clocks:
        if field in child.column_names:
            child = child.set_column(child.schema.get_field_index(field), field, previous[field])
        else:
            child = child.append_column(field, previous[field])

    # Curation already follows origin links. Cleaning needs the same ancestry
    # when a cut turns one original episode into several local episodes.
    prefix = "origin" if "origin_episode" in previous.column_names else "source"
    for field in ("episode", "frame", "index"):
        name = f"origin_{field}"
        origin = previous[f"{prefix}_{field}"]
        if name not in child.column_names:
            child = child.append_column(name, origin)
        elif not child[name].equals(origin):
            raise ValueError(f"inconsistent {name} after export")
    pq.write_table(child, out / MAP)
    info = load_info(out)
    for field in ("control_mode", "calibration"):
        info[field] = parent.meta[field]
    events = []
    sizes = np.bincount(child["episode_index"].to_numpy(), minlength=info["total_episodes"])
    offset = 0
    for n in sizes:
        part = child.slice(offset, int(n))
        offset += int(n)
        episode = parent.episodes[part["source_episode"][0].as_py()]
        lo = part["source_frame"][0].as_py()
        hi = lo + len(part)
        if part["source_frame"].to_pylist() != list(range(lo, hi)):
            raise ValueError("discontinuous sequence in exported episode")
        events.append(select_events(episode.events, lo, hi, len(episode.time)))
    write_events(out, info, events)
    save_json(out / "meta/info.json", info)
    save_json(out / META, _metadata(info, source_tasks(out)))
    validate(read_lerobot(out))
