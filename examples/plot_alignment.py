"""Render the README figure from the paired ACT trials in the reference grasp study."""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from robodatakit.study import analyze

ROOT = Path(__file__).resolve().parents[1]
INK = "#15333f"
MUTED = "#47616c"
ALIGNED = "#00776c"
DELAYED = "#b64c1c"


def render(records):
    """Verify the recorded trials and recompute the paired outcomes before drawing."""
    study = analyze(records)
    comparison = next(
        row
        for row in study["stats"]["comparisons"]
        if row["model"] == "act" and row["variant"] == "lagged" and row["domain"] == "in_domain"
    )
    pairs = comparison["per_seed"]
    trials = study["stats"]["scene_count"]
    total = len(pairs) * trials
    lag = study["plan"]["lag"]
    svg = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width="1000",
        height="332",
        viewBox="0 0 1000 332",
        role="img",
        **{"aria-labelledby": "title desc", "font-family": "Arial, Helvetica, sans-serif"},
    )
    ET.SubElement(svg, "title", id="title").text = "ACT grasp outcomes by training seed"
    ET.SubElement(svg, "desc", id="desc").text = (
        f"Each pair compares training with aligned images and a delay of {lag} frames. "
        f"The policies share {trials} standard cube positions per training seed."
    )

    def text(x, y, value, size=17, color=MUTED, bold=False, anchor="start"):
        attrs = {"font-size": str(size), "font-weight": "700" if bold else "400", "text-anchor": anchor}
        ET.SubElement(svg, "text", x=str(x), y=str(y), fill=color, **attrs).text = str(value)

    def line(x1, y1, x2, y2, color="#d3e1e3", width=1):
        ET.SubElement(
            svg,
            "line",
            x1=str(x1),
            y1=str(y1),
            x2=str(x2),
            y2=str(y2),
            stroke=color,
            **{"stroke-width": str(width)},
        )

    def marker(x, y, aligned):
        if aligned:
            ET.SubElement(svg, "circle", cx=str(x), cy=str(y), r="7", fill=ALIGNED)
        else:
            ET.SubElement(
                svg,
                "rect",
                x=str(x - 7),
                y=str(y - 7),
                width="14",
                height="14",
                rx="2",
                fill="#ffffff",
                stroke=DELAYED,
                **{"stroke-width": "3"},
            )

    ET.SubElement(svg, "rect", width="1000", height="332", fill="#f5f9fa", rx="14")
    text(30, 38, f"Successful grasps out of {trials}", 21, INK, True)
    line(698, 26, 698, 306)
    text(730, 38, "Overall success", 21, INK, True)
    for count in range(0, trials + 1, max(1, trials // 4)):
        y = 254 - 180 * count / trials
        text(46, y + 6, count, anchor="end")
        line(60, y, 665, y)
    for i, pair in enumerate(pairs):
        x = 60 + (i + 0.5) * 605 / len(pairs)
        a = 254 - 180 * pair["reference_rate"]
        b = 254 - 180 * pair["variant_rate"]
        line(x, a, x, b, "#90a6b0", 3)
        # Separate tied observations horizontally so both marks remain visible.
        offset = 9 if a == b else 0
        marker(x - offset, a, True)
        marker(x + offset, b, False)
        text(x, 283, pair["seed"], 16, anchor="middle")
    text(362, 313, "Training seed", 17, INK, anchor="middle")
    for y, label, key in (
        (84, "Aligned images", "reference_rate"),
        (210, f"Delay of {lag} frames", "variant_rate"),
    ):
        rate = comparison[key]
        marker(738, y - 6, key == "reference_rate")
        text(757, y, label, 18, INK)
        text(730, y + 52, f"{rate:.1%}", 40, INK, True)
        text(966, y + 50, f"{round(rate * total)} of {total}", 17, anchor="end")
    line(730, 167, 966, 167)
    ET.indent(svg)
    return ET.tostring(svg, encoding="unicode") + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New SVG file")
    args = parser.parse_args()
    source = ROOT / "reference" / "study-grasp.json"
    figure = render(json.loads(source.read_text(encoding="utf-8")))
    with args.output.open("x", encoding="utf-8") as f:
        f.write(figure)
