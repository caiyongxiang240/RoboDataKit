"""生成 72 条合成抓放轨迹。只含数值表，无视频，不需要机械臂或网络。"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from robodatakit.clean_tables import numeric_stats, pool, save_json

if __package__:
    from .make_demo import DATA_PATH, SCHEMA
else:
    from make_demo import DATA_PATH, SCHEMA


FPS, SEED = 20, 7
TASKS = ("把积木放入收纳盒", "将茶包移至托盘", "把橡皮放进笔盒")
COUNTS = (40, 24, 8)
MODES = ("近侧 +Y 到 −Y", "近侧 −Y 到 +Y", "远侧 +Y 到 −Y", "远侧 −Y 到 +Y")
CHANNELS = ["yaw", "shoulder", "elbow", "gripper"]


def _ramp(t, start, end):
    """五次多项式过渡，起止速度和加速度都为零。"""
    s = np.clip((t - start) / (end - start), 0, 1)
    return s**3 * (10 - 15 * s + 6 * s**2)


def _inverse_kinematics(x, y, z):
    """与 distribution_demo.json 的标准 DH 参数对应，选取肘角为负的解。"""
    radius, height = np.hypot(x, y), z - 0.13
    a, b = 0.20, 0.16
    cosine = (radius**2 + height**2 - a**2 - b**2) / (2 * a * b)
    if np.any(np.abs(cosine) > 1):
        raise ValueError("unreachable synthetic waypoint")
    elbow = -np.arccos(cosine)
    shoulder = np.arctan2(height, radius) - np.arctan2(b * np.sin(elbow), a + b * np.cos(elbow))
    return np.arctan2(y, x), shoulder, elbow


def _trajectory(rng, task, mode):
    # 长度及抓取高度受任务影响，每种任务都包含四种路线。
    n = int(rng.integers(105, 154)) + 9 * task
    t = np.linspace(0, 1, n)
    side = 1 if mode % 2 == 0 else -1
    depth = (0.155 if mode < 2 else 0.25) + rng.uniform(-0.009, 0.009)
    x0, x1 = depth + rng.uniform(-0.008, 0.008, 2)
    y0, y1 = side * np.array([1, -1]) * rng.uniform(0.115, 0.155, 2)
    pick = (0.055, 0.043, 0.048)[task] + rng.uniform(-0.004, 0.004)
    place = pick + rng.uniform(0.004, 0.016)
    lift = rng.uniform(0.155, 0.197)
    # 下探、闭合、抬升、弧线平移、放置、松开、撤回。单位为米。
    u = _ramp(t, 0.34, 0.69)
    x = x0 + (x1 - x0) * u + rng.uniform(0.012, 0.028) * np.sin(np.pi * u)
    y = y0 + (y1 - y0) * u
    z = (
        0.12
        + (pick - 0.12) * _ramp(t, 0.01, 0.16)
        + (lift - pick) * _ramp(t, 0.22, 0.39)
        + (place - lift) * _ramp(t, 0.64, 0.80)
        + (0.12 - place) * _ramp(t, 0.87, 0.99)
    )
    openness = 1 - _ramp(t, 0.16, 0.22) + _ramp(t, 0.80, 0.87)
    state = np.column_stack((*_inverse_kinematics(x, y, z), openness))
    # 绝对目标指令领先实测位置两帧，结尾保持末帧，不跨 episode。
    action = state[np.minimum(np.arange(n) + 2, n - 1)]
    return state, action


def _episode_table(ep, start, task, state, action):
    frames = np.arange(len(state), dtype=np.int64)
    return pa.Table.from_pydict(
        {
            "index": start + frames,
            "episode_index": np.full(len(state), ep),
            "frame_index": frames,
            "task_index": np.full(len(state), task),
            "timestamp": frames / FPS,
            "action": action.tolist(),
            "observation.state": state.tolist(),
        },
        schema=SCHEMA,
    )


def make_demo(root: Path) -> None:
    rng = np.random.default_rng(SEED)
    plan = [(task, i % len(MODES)) for task, count in enumerate(COUNTS) for i in range(count)]
    rng.shuffle(plan)
    records = [(task, mode, *_trajectory(rng, task, mode)) for task, mode in plan]
    write_records(root, records)


def write_records(root, records):
    """Write prepared (task, route, q, u) records into a new or empty directory."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty directory: {root}")
    for folder in ("meta/episodes/chunk-000", "data/chunk-000", "robodatakit"):
        (root / folder).mkdir(parents=True)

    episodes, stats, labels = [], [], []
    start = 0
    # 每个分片最多 36 条。全局 index 不随分片清零。
    for shard, first in enumerate(range(0, len(records), 36)):
        tables = []
        for ep, (task, mode, state, action) in enumerate(records[first : first + 36], start=first):
            table = _episode_table(ep, start, task, state, action)
            tables.append(table)
            row = {
                "episode_index": ep,
                "tasks": [TASKS[task]],
                "length": len(table),
                "meta/episodes/chunk_index": 0,
                "meta/episodes/file_index": 0,
                "data/chunk_index": 0,
                "data/file_index": shard,
                "dataset_from_index": start,
                "dataset_to_index": start + len(table),
            }
            stats.append(numeric_stats(table))
            for name, values in stats[-1].items():
                row.update({f"stats/{name}/{k}": v for k, v in values.items()})
            episodes.append(row)
            labels.append({"episode_index": ep, "mode": mode})
            start += len(table)
        data_path = root / DATA_PATH.format(chunk_index=0, file_index=shard)
        pq.write_table(pa.concat_tables(tables), data_path)

    pq.write_table(pa.Table.from_pylist(episodes), root / "meta/episodes/chunk-000/file-000.parquet")
    pd.DataFrame({"task_index": range(len(TASKS))}, index=list(TASKS)).to_parquet(
        root / "meta/tasks.parquet", index=True
    )
    info = {
        "codebase_version": "v3.0",
        "robot_type": "synthetic_3r_gripper",
        "fps": FPS,
        "total_episodes": len(records),
        "total_frames": start,
        "total_tasks": len(TASKS),
        "chunks_size": 1000,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 500,
        "splits": {"train": f"0:{len(records)}"},
        "data_path": DATA_PATH,
        "video_path": None,
        "features": {
            field.name: {"dtype": "float32", "shape": [len(CHANNELS)], "names": CHANNELS}
            if pa.types.is_list(field.type)
            else {
                "dtype": "float32" if field.name == "timestamp" else "int64",
                "shape": [1],
                "names": None,
            }
            for field in SCHEMA
        },
    }
    save_json(root / "meta/info.json", info)
    save_json(root / "meta/stats.json", {k: pool([s[k] for s in stats]) for k in SCHEMA.names})
    # 单独保存生成真值，仅供外部评估。分析器不读取此文件。
    save_json(
        root / "robodatakit/known_modes.json", {"seed": SEED, "mode_names": MODES, "episodes": labels}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="新建或空目录")
    args = parser.parse_args()
    try:
        make_demo(args.out)
    except OSError as exc:
        parser.error(str(exc))
