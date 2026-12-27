"""Draw the training window affected by the delayed color packet in the mixed pipeline."""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import pyarrow.parquet as pq

from robodatakit.batch_store import digest
from robodatakit.trajectory_windows import window_rows

SOURCE = "traces/p11-s08-f81-fixed-burst.json"
INK, MUTED, GRID = "#123345", "#496477", "#d6e3e9"
USED, LATE, TARGET = "#00756a", "#b3461c", "#364fa2"


def example(root):
    """Match the original run to its exported episode, then locate the first affected decision."""
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    source = next(row["trace"] for row in plan["sources"] if row["trace"] == SOURCE)
    trace = json.loads((root / source).read_text(encoding="utf-8"))
    folder = root / "dataset/robodatakit/trajectories"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    source_id = digest(trace)
    ids = [s["source_id"] for s in manifest["sources"]]
    episode = ids.index(source_id)

    def read(name):
        filters = [("episode_index", "=", episode)]
        return pq.read_table(folder / f"{name}.parquet", filters=filters).to_pylist()

    frames = read("frames")
    delayed = next(i for channel, i, _ in trace["timing"]["arrival_overrides"] if channel == "rgb")
    packet = trace["packets"]["rgb"][delayed]
    row = next(
        f
        for f in frames
        if f["rgb_status"] == f["depth_status"] == "valid"
        and f["rgb"] < delayed
        and packet["capture"] <= f["start"] < packet["available"]
    )
    window = read("windows")[row["frame_index"]]
    expected = window_rows([len(frames)], history=4, horizon=6)[row["frame_index"]]
    expected["episode_index"] = episode
    if window != expected or -1 in window["history"] + window["horizon"]:
        raise ValueError("the reference plot requires four observations and six targets")
    return trace, frames, row, window


def packets(trace, row):
    """Include both selected packets and every newer capture still in transit."""
    for channel, label in (("depth", "Depth"), ("rgb", "RGB")):
        chosen = row[channel]
        yield f"{label} {chosen}", row[channel + "_capture"], row[channel + "_available"]
        for i, packet in enumerate(trace["packets"][channel]):
            if i > chosen and packet["capture"] <= row["start"] < packet["available"]:
                yield f"{label} {i}", packet["capture"], packet["available"]


def render(root):
    trace, frames, row, window = example(root)
    timing = trace["timing"]
    anchor = row["frame_index"]
    now, hz = row["start"], row["hz"]
    history, horizon = window["history"], window["horizon"]
    svg = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width="1120",
        height="620",
        viewBox="0 0 1120 620",
        role="img",
        **{
            "aria-labelledby": "title desc",
            "font-family": "Arial, Helvetica, Liberation Sans, sans-serif",
        },
    )
    title = f"What the policy sees at {1000 * now / hz:,.1f} ms"
    ET.SubElement(svg, "title", id="title").text = title
    ET.SubElement(svg, "desc", id="desc").text = (
        f"Times are relative to decision {anchor}. RGB {row['rgb']} arrives "
        f"{1000 * (now - row['rgb_available']) / hz:.1f} ms before the decision. "
        f"Depth {row['depth']} arrives {1000 * (now - row['depth_available']) / hz:.1f} ms before it. "
        f"Newer captures arrive too late. Observations span decisions {history[0]} to {anchor}. "
        f"Action targets span decisions {anchor} to {horizon[-1]}."
    )

    def draw(tag, **kwargs):
        attrs = {k.replace("_", "-"): str(v) for k, v in kwargs.items()}
        return ET.SubElement(svg, tag, attrs)

    def text(x, y, value, color=MUTED, size=17, bold=False, align="start"):
        draw(
            "text",
            x=x,
            y=y,
            fill=color,
            font_size=size,
            font_weight=700 if bold else 400,
            text_anchor=align,
        ).text = str(value)

    def line(x1, y1, x2, y2, color=GRID, width=1, dash="none"):
        draw("line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=color, stroke_width=width, stroke_dasharray=dash)

    def marker(x, y, color, filled):
        draw("circle", cx=x, cy=y, r=6, stroke=color, stroke_width=3, fill=color if filled else "white")

    def relative(tick):
        return (tick - now) * 1000 / hz

    def clock(ms):
        return round(center + ms * 2.1, 2)

    def column(i):
        return center + (i - anchor) * 104

    center = 520
    draw("rect", width=1120, height=620, fill="#ffffff", rx=14)
    text(32, 45, title, INK, 29, True)
    rates = (
        f"Mixed pipeline   ·   Color (RGB) {timing['rgb_hz']} Hz   ·   "
        f"Depth {timing['depth_hz']} Hz   ·   Decisions {timing['decision_hz']} Hz"
    )
    text(32, 78, rates, size=18)
    text(1088, 43, f"Episode {row['episode_index']}   /   Decision {anchor}", INK, 19, True, "end")
    for x, label in ((887, "Capture"), (1010, "Arrival")):
        marker(x, 72, INK, label == "Arrival")
        text(x + 15, 78, label)
    line(32, 103, 1088, 103)

    text(32, 137, "Packet", INK, bold=True)
    text(957, 137, "Arrival", INK, bold=True, align="end")
    text(1088, 137, "At decision", INK, bold=True, align="end")
    for ms in range(-150, 151, 50):
        label = f"{ms:+}".replace("-", "−") if ms else "0 ms"
        text(clock(ms), 137, label, INK if not ms else MUTED, 17, not ms, "middle")
        line(clock(ms), 151, clock(ms), 392)
    line(center, 151, center, 430, INK, 2)
    rows = sorted(packets(trace, row), key=lambda p: (p[2] > now, p[1]))
    for i, (name, capture, arrival) in enumerate(rows):
        y = 175 + i * 48
        used = arrival <= now
        color = USED if used else LATE
        a, b = clock(relative(capture)), clock(relative(arrival))
        text(32, y + 6, name, INK, 18, True)
        line(a, y, b, y, color, 4, "none" if used else "8 5")
        marker(a, y, color, False)
        marker(b, y, color, True)
        delta = f"{relative(arrival):+.1f} ms".replace("-", "−")
        text(957, y + 6, delta, color, 17, False, "end")
        text(1088, y + 6, "Selected" if used else "In transit", color, 17, True, "end")

    line(32, 405, 1088, 405)
    text(32, 449, "Decision", INK, 18, True)
    text(32, 510, "Observations", USED, 17, True)
    text(32, 574, "Action targets", TARGET, 17, True)
    for i in range(history[0], horizon[-1] + 1):
        x = column(i)
        if i == anchor:
            draw("rect", x=x - 25, y=425, width=50, height=34, rx=17, fill=INK)
        text(x, 449, i, "white" if i == anchor else INK, 18, True, "middle")
        if i in history:
            f = frames[i]
            depth = f["depth"] if f["depth"] is not None else "—"
            draw(
                "rect",
                x=x - 49,
                y=473,
                width=98,
                height=62,
                rx=7,
                fill=USED if i == anchor else "#e1f4ef",
            )
            for y, label in ((499, f"RGB {f['rgb']}"), (521, f"Depth {depth}")):
                text(x, y, label, "white" if i == anchor else USED, 16, True, "middle")
        if i in horizon:
            draw(
                "rect",
                x=x - 49,
                y=545,
                width=98,
                height=46,
                rx=7,
                fill=TARGET if i == anchor else "#e9eefd",
            )
            text(
                x,
                574,
                trace["decisions"][i]["action"],
                "white" if i == anchor else TARGET,
                16,
                True,
                "middle",
            )
    ET.indent(svg)
    return ET.tostring(svg, encoding="unicode") + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab", type=Path, help="Output of trajectory_lab.py")
    parser.add_argument("--output", type=Path, required=True, help="New SVG file")
    args = parser.parse_args()
    figure = render(args.lab)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(figure)
