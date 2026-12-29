"""Embed only the common observed horizon of a public pair in the offline viewer."""

from base64 import b64decode, b64encode
from io import BytesIO
from pathlib import Path

from PIL import Image

from .reports import write_standalone
from .scenario import SENSOR_HZ


class Viewer:
    def __init__(self):
        self.views = {}
        self.rows = []
        self.keys = {}

    def _frames(self, run, limit):
        records = []
        for f in run["frames"][:limit]:
            key = f["view_sha256"]
            if key not in self.keys:
                pixels = b64decode(run["views"][key], validate=True)
                buf = BytesIO()
                Image.frombytes("RGB", (48, 48), pixels).save(buf, format="PNG")
                self.keys[key] = str(len(self.keys))
                self.views[self.keys[key]] = "data:image/png;base64," + b64encode(buf.getvalue()).decode(
                    "ascii"
                )
            records.append(
                dict(view=self.keys[key], state=f["state"], proposal=f["proposal"], action=f["action"])
            )
        return records

    def add(self, record, left, right):
        if record["split"] not in ("development", "validation"):
            raise ValueError("only research partitions can appear in the viewer")
        n = record["common_frames"]
        self.rows.append(dict(record, left=self._frames(left, n), right=self._frames(right, n)))

    def payload(self, selection, coverage, depth):
        return dict(
            hz=SENSOR_HZ,
            split=self.rows[0]["split"],
            policy=selection["name"],
            seed=selection["policy"]["seed"],
            views=self.views,
            rows=self.rows,
            coverage=coverage,
            depth=depth,
        )

    def write(self, path, selection, coverage, depth):
        write_standalone(
            self.payload(selection, coverage, depth),
            Path(__file__).parent,
            None,
            path,
            "pair.html",
            "___PAIR_JSON___",
        )
