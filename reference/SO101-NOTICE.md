# SO-101 example data

The examples use [LeRobot's SO-101 pick-and-place dataset](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657) at revision `f641879e22172be7e8161d5e6c1503c2d2feb657`. The original data is distributed under the [Apache License 2.0](SO101-LICENSE.txt).

## Review and analysis

`so101-simulated-review.json` contains computed motion events and simulated decisions for episode 1. The script confirms velocity at frame 125 and both velocity and acceleration at frame 126. It marks the remaining eleven events as false positives. These labels support a trimming exercise. They have no independent human validation.

`so101.json` and `so101-motion.json` summarize the original tables. The v0.7 analysis uses numeric data and task names from the same revision. RoboDataKit computes distributions, projections, clusters and representative episodes. The analysis uses no assumed physical units, simulated reviews, video content or predefined route labels.

## Subsets and policy inputs

The v0.8 example uses an internal split of ten training and ten validation episodes. RoboDataKit scores, groups and selects episodes, rebuilds indices, clocks, task IDs and statistics, then cuts and re-encodes both camera streams by timestamp. Each export includes `robodatakit/lineage.parquet` and the parent directory contains `curation.json`. This split uses no simulated decisions or additional physical calibration.

The v0.9 experiments train small behavior cloning models using only recorded states and commands. The experiment archive contains model checkpoints, logs and offline errors. The policies were evaluated on recordings only.

The v1.0 examples decode the `up` and `side` streams from the same split. Frame selection respects both recorded clocks. Each 640 × 480 image is resized to 64 × 48 and padded with eight black rows above and below. The experiment archive contains the resulting images, states, actions, source IDs, reports and parameters. The interactive report includes resized frames from the first validation episode and the corresponding predictions. The original video, labels and calibration remain unchanged.
