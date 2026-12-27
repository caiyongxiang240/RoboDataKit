"""Compare verified stream training records under a common objective and data budget."""

from html import escape
from importlib.resources import files
import json
import math
from pathlib import Path
from string import Template

# A change in any of these fields starts a new comparison with its own baseline.
GROUP_BY = ("version", "stream_id", "params.model", "params.epochs", "code_sha256", "parent")
COLORS = ("#007a69", "#ac4924", "#4955b0", "#9a3a76", "#216c97", "#767322")


def _summary(record):
    rows = record["history"]
    epochs = record["params"]["epochs"]
    if not rows or len(rows) != epochs or any(r["epoch"] != i for i, r in enumerate(rows, 1)):
        raise ValueError("expected a complete history in epoch order")
    if any(
        not math.isfinite(r["loss"])
        or not math.isfinite(r["seconds"])
        or r["seconds"] <= 0
        or r["samples"] <= 0
        for r in rows
    ):
        raise ValueError("invalid training measurements")
    keys = (
        "experiment",
        "name",
        "run_id",
        "params",
        "environment",
        "version",
        "stream_id",
        "code_sha256",
        "parent",
        "recipe",
        "checkpoint_sha256",
        "weights_sha256",
    )
    return dict(
        {key: record[key] for key in keys},
        steps=sum(r["steps"] for r in rows),
        samples_per_second=sum(r["samples"] for r in rows) / math.fsum(r["seconds"] for r in rows),
        final_loss=rows[-1]["loss"],
        history=[dict(epoch=r["epoch"], loss=r["loss"]) for r in rows],
    )


def _text(value):
    if isinstance(value, dict):
        value = ", ".join(f"{k} {v}" for k, v in sorted(value.items()))
    return escape(str(value))


def _marker(index):
    return f'<span class="key" style="background:{COLORS[index % len(COLORS)]}">{index + 1}</span>'


def _plot(runs):
    """Draw every epoch. A one-epoch run has one point at the center of the axis."""
    histories = [[r["loss"] for r in run["history"]] for run in runs]
    low = min(map(min, histories))
    high = max(map(max, histories))
    pad = max((high - low) * 0.09, abs(high) * 0.001, 1e-12)
    low, high = (max(0, low - pad) if low >= 0 else low - pad), high + pad
    n = len(histories[0])

    def x(i):
        return 328 if n == 1 else 90 + i * 476 / (n - 1)

    def y(loss):
        return 18 + 168 * ((high - loss) / (high - low))

    svg = ['<svg viewBox="0 0 590 238" role="img" aria-label="Training loss by epoch">']
    for i in range(5):
        v = high - (high - low) * (i / 4)
        svg.append(
            f'<path d="M90 {y(v):.2f}h476" stroke="#dce6e6"/>'
            f'<text x="80" y="{y(v) + 4:.2f}" text-anchor="end">{v:.5g}</text>'
        )
    ticks = {round(i * (n - 1) / 5) for i in range(6)}
    for i in sorted(ticks):
        svg.append(f'<text x="{x(i):.2f}" y="207" text-anchor="middle">{i + 1}</text>')
    svg.append('<text x="328" y="233" text-anchor="middle">Epoch</text>')
    for index, values in enumerate(histories):
        points = " ".join(f"{x(i):.2f},{y(v):.2f}" for i, v in enumerate(values))
        color = COLORS[index % len(COLORS)]
        label = _text(runs[index]["name"])
        svg.append(f'<g fill="{color}"><title>{index + 1} · {label}</title>')
        if n > 1:
            svg.append(
                f'<polyline points="{points}" fill="none" stroke="{color}" '
                f'stroke-width="3" stroke-linejoin="round"/>'
            )
        for i in range(n) if n <= 24 else sorted(ticks):
            svg.append(
                f'<circle cx="{x(i):.2f}" cy="{y(values[i]):.2f}" r="4">'
                f"<title>{label} · Epoch {i + 1} · {values[i]:.7g}</title></circle>"
            )
        svg.append("</g>")
    return "".join(svg) + "</svg>"


def _panel(runs):
    first = runs[0]
    params = first["params"]
    count = params["epochs"]
    title = f"{_text(params['model'])} · {count} {'epoch' if count == 1 else 'epochs'}"
    rows = []
    curves = {}
    for index, run in enumerate(runs):
        trajectory = tuple(r["loss"] for r in run["history"])
        curves.setdefault(trajectory, []).append(str(index + 1))
        delta = run["loss_delta"]
        change = "Baseline" if delta is None else f"{delta:+.5g}"
        rows.append(
            f'<tr><th scope="row">{_marker(index)}{_text(run["name"])}'
            f"<small>{_text(run['run_id'][:8])}</small></th>"
            f"<td>{run['final_loss']:.6g}</td><td>{change}</td>"
            f"<td>{run['steps']:,}</td><td>{run['samples_per_second']:,.2f}</td></tr>"
        )
    overlaps = "".join(
        f"<p>Runs {', '.join(ids)} have identical losses at every epoch.</p>"
        for ids in curves.values()
        if len(ids) > 1
    )
    return f"""
    <section>
      <div class="top"><h2>Group {first["group"]} · {title}</h2>
        <code>Stream {_text(first["stream_id"][:12])}</code></div>
      <div class="grid">
        <figure><figcaption>Training loss</figcaption>{_plot(runs)}</figure>
        <div class="scroll"><table aria-label="Training results">
          <thead><tr><th>Run</th><th>Final loss</th><th>Difference</th>
            <th>Updates</th><th>Decisions/s</th></tr></thead>
          <tbody>{"".join(rows)}</tbody></table></div>
      </div>
      {overlaps}
    </section>"""


def _table(runs, keys, source):
    labels = "".join(f'<th scope="col">{_text(r["name"])} · {_text(r["run_id"][:8])}</th>' for r in runs)
    rows = []
    for key in keys:
        cells = "".join(
            f"<td>{_text(value) if value is not None else '—'}</td>"
            for value in (source(r).get(key) for r in runs)
        )
        rows.append(f'<tr><th scope="row">{_text(key)}</th>{cells}</tr>')
    return f'<div class="scroll"><table><thead><tr><th>Field</th>{labels}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def _render(report, groups):
    runs = report["runs"]
    changed = report["varying_parameters"]
    shared = sorted(set(runs[0]["params"]) - set(changed))
    keys = (
        "experiment",
        "run_id",
        "version",
        "stream_id",
        "parent",
        "code_sha256",
        "recipe",
        "checkpoint_sha256",
        "weights_sha256",
    )
    template = files("robodatakit").joinpath("experiments.html").read_text(encoding="utf-8")
    return Template(template).substitute(
        count=len(runs),
        panels="".join(_panel(group) for group in groups),
        changed=_table(runs, changed, lambda r: r["params"])
        if changed
        else "<p>All settings match.</p>",
        shared="".join(
            f"<li>{_text(key)} <b>{_text(runs[0]['params'][key])}</b></li>" for key in shared
        ),
        lineage=_table(runs, keys, lambda r: r),
        runtime=_table(
            runs, sorted(set().union(*(r["environment"] for r in runs))), lambda r: r["environment"]
        ),
    )


def compare_experiments(records, output):
    """Create an offline comparison in caller order. The first run in each group is its baseline."""
    if len(records) < 2 or len({r["run_id"] for r in records}) != len(records):
        raise ValueError("provide at least two distinct run IDs")
    runs = [_summary(r) for r in records]
    groups = {}
    for run in runs:
        key = tuple(
            run["params"][k.removeprefix("params.")] if k.startswith("params.") else run[k]
            for k in GROUP_BY
        )
        group = groups.setdefault(key, [])
        baseline = group[0] if group else run
        run.update(
            group=baseline["group"] if group else len(groups),
            baseline_run_id=baseline["run_id"],
            loss_delta=run["final_loss"] - baseline["final_loss"] if group else None,
        )
        group.append(run)
    keys = set().union(*(r["params"] for r in runs))
    varying = sorted(k for k in keys if len({r["params"].get(k) for r in runs}) > 1)
    report = dict(
        format="robodatakit.experiment-comparison/1",
        group_by=list(GROUP_BY),
        varying_parameters=varying,
        runs=runs,
    )
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    page = _render(report, groups.values())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "comparison.json").write_text(payload, encoding="utf-8")
    (output / "index.html").write_text(page, encoding="utf-8")
    return report
