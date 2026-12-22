"""Repeat analysis without UMAP. Compare each partition to the reference using ARI."""

import argparse
import json
from pathlib import Path

from sklearn.metrics import adjusted_rand_score

from robodatakit import analyze_dataset


def compare(root, cfg):
    cfg = {**cfg, "umap": False}
    ref = analyze_dataset(root, cfg)
    base = [e["cluster"] for e in ref["episodes"]]
    if None in base:
        raise ValueError("no reference partition")
    print("steps variance dims k silhouette ari_vs_reference")
    for steps in (16, 32, 64):
        for variance in (0.90, 0.95, 0.99):
            trial = analyze_dataset(root, {**cfg, "length_steps": steps, "pca_variance": variance})
            d = trial["diversity"]
            labels = [e["cluster"] for e in trial["episodes"]]
            ari = None if None in labels else round(adjusted_rand_score(base, labels), 4)
            s = d.get("silhouette")
            print(
                steps,
                variance,
                d.get("pca_dims"),
                d.get("k"),
                round(s, 4) if s is not None else None,
                ari,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    compare(args.root, json.loads(args.config.read_text(encoding="utf-8")))
