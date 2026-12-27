# Contributing to RoboDataKit

## One complete pull request per update

Start a dedicated branch from the current `main` for each update. Keep the implementation, regression tests, examples, documentation and verification evidence in one pull request (PR). If a change depends on a PR under review, target its branch and identify the dependency. Retarget the dependent PR after its base merges. Push revisions to the same branch.

Use the [PR template](.github/pull_request_template.md) to explain the user-visible outcome, how to reproduce it and any compatibility changes. Verify Ruff and both Python checks on the final revision before requesting a merge. Keep documentation, UI text, examples and PR descriptions in formal English. Preserve the original language and values of user-supplied recordings.

For a defect, first demonstrate a failing test. For example, the [environment-copy regression in ALL](https://github.com/cpnota/autonomous-learning-library/pull/314/files) exercises both defaults and explicit configuration. In RoboDataKit, a split change should exercise both automatic grouping and a fixed validation set. Include a case where the fixed selection conflicts with source isolation.

## Local checks

From the repository root, use Python 3.11 or 3.12 on macOS or Linux. Configure the [rendering backend](VISION.md) before running the simulation tests. The commands below use Bash.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[analysis,curate,convert,rosbag2,dev,train,vision,sim,performance]'
python -m pip check
python -m unittest discover -s tests
python -m ruff check .
python -m ruff format --check .
```

The package configuration pins Ruff. If formatting changes are necessary, run `python -m ruff format .`, inspect the diff and rerun the checks. Review skipped tests for missing optional dependencies. Exercise HTML and JavaScript changes in a browser.

## Data and provenance

Use a fresh output directory for each independent export. Reuse a batch store when exercising restart and cache behavior. Remove credentials, machine-specific paths, private recordings and unlicensed data from examples, logs and screenshots.

```bash
python examples/make_curation_demo.py lab08
robodatakit curate lab08 \
  --config examples/curate_demo.json \
  --analysis examples/distribution_demo.json \
  --profile examples/quality_routes.json \
  --output subsets --html check08.html
robodatakit check subsets/train
robodatakit check subsets/validation
```

Compare `check08.html` with `subsets/curation.json`. Verify the budget, the validation IDs and both leakage checks. The validation set must be disjoint from `features.fit_ids`. Document any changes to video decoding or loading in LeRobot.

## Verification by component

| Component | What to verify |
|---|---|
| [Conversion](CONVERSION.md) | Run `python -m unittest discover -s tests -p 'test_conversion*.py'`. Compare source indices, skew directions, discarded frames and decoded pixels. Add a damaged input and verify the reported location. |
| [ROS 2 and RLDS](INTEROP.md) | In a separate Python 3.11 or 3.12 environment, install `'.[convert,rosbag2,rlds]'` and run `python -m unittest tests.test_rosbag tests.test_rlds tests.test_interop tests.test_conversion_events`. Check message times, action counts and final observations. |
| [Annotation](ANNOTATION.md) | Run `python -m unittest tests.test_annotation tests.test_annotation_demo tests.test_annotation_metrics tests.test_keyframes tests.test_vlm`. Verify that a release between keyframes changes the slip assessment. Record model, weight revision, runtime and selected frames when updating responses. |
| [Training](TRAINING.md) | Run `python -m unittest tests.test_training tests.test_bc_models tests.test_reach tests.test_copy_state_baseline`. Check padding, episode boundaries and valid target counts. Compare model tensors, replay state and validation traces after uninterrupted and resumed training. |
| [Vision](VISION.md) | Check both clocks, camera ordering, hidden views, checkpoint evaluation, contact interruption and the order of observation and action. Record the renderer used for each comparison. |
| [Paired experiments](STUDY.md) | Run `python -m unittest discover -s tests -p 'test_study*.py'`. Check the seed and scene grid, uniform and priority windows, exact tails, ties and multiple comparisons. A single training seed leaves intervals and tests empty. |
| [Batch conversion](INFRASTRUCTURE.md) | Run `python -m unittest tests.test_batch`. Verify restart with a different shard size, selective invalidation, bounded retries, corruption detection and reactivation of a previous version. Include a fresh benchmark for performance claims. |
| [Distributed conversion](DISTRIBUTED.md) | Use a separate environment with `.[convert,distributed,emulator]`. Run `python -m unittest tests.test_s3_store tests.test_distributed tests.test_distributed_benchmark tests.test_distributed_integration` and `python examples/ray_lab.py lab16`. Compare local and restored IDs. State the number of physical hosts and the storage service for any timing claim. |
| [Streaming training](STREAMING.md) | Install `.[convert,streaming,emulator]` and run `python -m unittest tests.test_stream_pack tests.test_stream_store tests.test_streaming tests.test_stream_train`. Run `python examples/stream_lab.py lab17 --recordings 4 --frames 6 --shard-size 5` and verify the per-rank counts of 14 and 10. Identify the storage service, hardware, cache state and global batch size for performance comparisons. |
| [Experiment tracking](EXPERIMENTS.md) | Install `.[convert,streaming,experiments]` and run `python -m unittest discover -s tests -p 'test_experiment*.py'`. Run `python examples/experiment_lab.py lab18` in a fresh directory. Verify both registered versions, the offline event logs and the independent replay. Keep service credentials and raw run directories outside the repository. |
| [Policy deployment](DEPLOYMENT.md) | Install `.[convert,experiments,deploy]`. Run `python -m unittest discover -s tests -p 'test_deploy*.py'` and `python examples/deployment_lab.py lab18 lab19` after the experiment above. Check numerical agreement, stale requests and rollback. Record hardware and raw timings for performance claims. Run the opt-in TensorRT test on an NVIDIA host when available. |
| [Online monitoring](FEEDBACK.md) | Install `.[convert,experiments,deploy,feedback]`. Run `python -m unittest discover -s tests -p 'test_feedback*.py'` and `python examples/feedback_lab.py lab18 lab19 lab20`. Check time alignment, drift persistence, capture integrity, review decisions and session separation. Keep raw incidents and expert labels outside Git. |
| [Language-conditioned training](VLA.md) | Install `.[vla,sim,replay]` and run `python -m unittest discover -s tests -p 'test_vla*.py'` and `python examples/vla_lab.py lab21`. Check the frozen parameters, action ranges, complete windows, instructions and validation identities. Distinguish model integration checks from measured grasp rates. |
| [Mobile simulation](SCENARIO.md) | Run `python -m unittest tests.test_scenario`. Check the sensing and motion clocks, the tracker and the reconstructed camera images. Use synthetic motion for public fixtures. |
| [Closed-loop evaluation](CLOSED_LOOP.md) | Run `python -m unittest discover -s tests -p 'test_scenario*.py'` and `python -m unittest tests.test_jeplo_motion`. With `.[vla,replay]`, run `OMP_NUM_THREADS=1 python examples/scenario_lab.py lab22`. Check the failed distance verification in scene 03 and the unresolved loss in scene 06. |

Keep the [command index](docs/README.md) and [user guide](GUIDE.md) in sync when adding a command or chapter. Run `python -m unittest tests.test_documentation` to check local links, chapter coverage, command names and the grasp results in the overview. If the paired study changes, regenerate the [figure](reference/grasp-alignment.svg) from the verified [trial records](reference/README.md) and review the new counts before replacing it.

Browser tests require Playwright and Chromium. Run `python -m tests.browser_review`, `python -m tests.browser_annotation` and `python -m tests.browser_study` as applicable. Each accepts an optional path to a Chromium executable. Inspect mobile and desktop layouts, keyboard controls, import, export and error messages.

## Releases

The [CI workflow](.github/workflows/ci.yml) runs on pushes, pull requests and manual dispatch. Ruff checks style separately. Python 3.11 covers the optional TensorFlow data path and Python 3.12 exercises CPU training, simulation, a Ray restart and a two-process training run with an isolated S3 emulator. The Python 3.12 job also loads two MLflow model versions and reproduces a training run with Weights & Biases offline. It exports both policies and verifies live switching through the local service. Both jobs verify a batch restart and a published study. Browser tests and official LeRobot loader checks run separately.

Two additional jobs isolate the model dependencies. With `.[openvla]`, run `ROBODATAKIT_OPENVLA_FIXTURE=1 python -m unittest tests.test_vla_open`. This retrieves the pinned processor, configuration, Python source and weight index, verifies their hashes and exercises a miniature model. With `.[smolvla]`, run `HF_HUB_OFFLINE=1 python -m unittest tests.test_vla_smol` to construct a small local LeRobot checkpoint.

The Python 3.12 job also compares ROS 2 Jazzy predictions with direct ONNX inference. Run `bash monitoring/check.sh` on an isolated Docker host to validate the Prometheus configuration, alert conditions, live scrape and Grafana queries. The check uses ports 3000, 9090 and 9108 and removes its temporary stack on exit.

On macOS, when a single Python process uses both the `rlds` and `deploy` extras, import TensorFlow before ONNX. In the combined test environment, loading ONNX 1.24 first can stall the TensorFlow 2.20 dataset iterator. The deployment tests initialize these libraries in that order when both are present.

Set the version in `pyproject.toml` and update the guide, examples and [release history](CHANGELOG.md). Use a patch release for compatible fixes, a minor release for compatible features and a major release with migration notes for breaking changes. Before tagging, verify a clean install and match the tag to the package version.
