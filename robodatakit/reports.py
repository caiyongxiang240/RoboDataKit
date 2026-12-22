"""Exclusive report creation and safe JSON embedding for offline HTML."""

from importlib.resources import files
import json
from pathlib import Path


def report_paths(root, json_path, html_path):
    paths = []
    for raw, suffix in ((json_path, ".json"), (html_path, ".html")):
        if raw is None:
            continue
        path = Path(raw)
        if (
            path.suffix.lower() != suffix
            or path.exists()
            or path.is_symlink()
            or path.resolve().is_relative_to(Path(root).resolve())
            or not path.parent.is_dir()
        ):
            raise ValueError(f"choose a new {suffix} file outside the dataset in an existing directory")
        paths.append((path, suffix))
    return paths


def write_standalone(report, root, json_path, html_path, template_file, token):
    paths = report_paths(root, json_path, html_path)
    contents = {}
    for path, suffix in paths:
        if suffix == ".html":
            template = files("robodatakit").joinpath(template_file).read_text(encoding="utf-8")
            payload = json.dumps(report, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
            contents[path] = template.replace(token, payload)
        else:
            contents[path] = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    for path, text in contents.items():
        with path.open("x", encoding="utf-8") as stream:
            stream.write(text)
