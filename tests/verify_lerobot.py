"""Check local LeRobot v3 exports, including video and action windows across cuts."""

import os
from pathlib import Path
import sys
from importlib.metadata import version

os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata


def smoke(root, all_samples=False):
    root = root.resolve(strict=True)
    repo = "local/robodatakit-export"
    for f in ["meta/info.json", "meta/stats.json", "meta/tasks.parquet"]:
        assert (root / f).is_file(), root / f
    meta = LeRobotDatasetMetadata(repo, root=root)
    assert meta.info["codebase_version"] == "v3.0"
    assert len(meta.tasks) == meta.total_tasks
    assert list(meta.tasks["task_index"]) == list(range(meta.total_tasks))
    assert all(isinstance(t, str) and t for t in meta.tasks.index), meta.tasks
    assert len(meta.episodes) == meta.total_episodes
    expected_video = {k for k, feature in meta.info["features"].items() if feature["dtype"] == "video"}
    assert set(meta.video_keys) == expected_video
    if not expected_video:
        assert not any((root / "videos").rglob("*.mp4"))
    for key in [*meta.video_keys, "observation.state", "action"]:
        stats = meta.stats[key]
        assert np.asarray(stats["count"]).item() == meta.total_frames, (key, stats["count"])
        shape = (3, 1, 1) if key in meta.video_keys else meta.shapes[key]
        for stat in ["min", "max", "mean", "std"]:
            assert stats[stat].shape == shape, (key, stat, stats[stat].shape)
            assert np.isfinite(stats[stat]).all()
    dt = 1 / meta.fps
    ds = LeRobotDataset(
        repo, root=root, video_backend="pyav", delta_timestamps={"action": [-dt, 0.0, dt]}
    )
    assert len(ds) == meta.total_frames == len(ds.hf_dataset)
    assert ds.num_episodes == meta.total_episodes
    values = {k: [] for k in ("action", "observation.state")}
    cursor = 0
    samples = 0
    for ep, row in enumerate(meta.episodes):
        lo, hi = row["dataset_from_index"], row["dataset_to_index"]
        assert row["episode_index"] == ep
        assert lo == cursor and hi == lo + row["length"] and hi > lo
        selected = range(lo, hi) if all_samples else sorted({lo, (lo + hi - 1) // 2, hi - 1})
        for idx in selected:
            sample = ds[idx]
            assert sample["index"].item() == idx
            assert sample["episode_index"].item() == ep
            assert sample["frame_index"].item() == idx - lo
            assert abs(sample["timestamp"].item() - (idx - lo) * dt) < 1e-4
            assert sample["task"] in row["tasks"], (sample["task"], row["tasks"])
            assert meta.get_task_index(sample["task"]) == sample["task_index"].item()
            assert sample["action_is_pad"].tolist() == [idx == lo, False, idx == hi - 1]
            if idx == lo:
                assert torch.equal(sample["action"][0], sample["action"][1])
            if idx == hi - 1:
                assert torch.equal(sample["action"][1], sample["action"][2])
            for key in meta.video_keys:
                h, w, c = meta.shapes[key]
                image = sample[key]
                assert image.shape == (c, h, w), (key, image.shape)
                assert image.dtype == torch.float32
                assert image.min() >= 0 and image.max() <= 1
            if all_samples:
                values["action"].append(sample["action"][1].numpy())
                values["observation.state"].append(sample["observation.state"].numpy())
            samples += 1
        cursor = hi
    assert cursor == len(ds)
    if all_samples:
        for key, vv in values.items():
            arr = np.array(vv, dtype=np.float64)
            for op in ("mean", "std", "min", "max"):
                np.testing.assert_allclose(
                    getattr(arr, op)(axis=0),
                    meta.stats[key][op],
                    rtol=1e-5,
                    atol=1e-6,
                    err_msg=f"bad {key}/{op}",
                )
    print(
        f"OK lerobot={version('lerobot')} backend=pyav episodes={ds.num_episodes} rows={len(ds)}"
        f" cameras={len(meta.video_keys)} tasks={meta.total_tasks} samples_checked={samples}"
        f" decoded_images={samples * len(meta.video_keys)} stats=ok action_boundary_padding=ok"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    smoke(Path(sys.argv[1]), "--all" in sys.argv[2:])
