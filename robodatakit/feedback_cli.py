"""Profile a verified policy, collect ROS 2 incidents and train from reviewed commands."""

import json
from pathlib import Path

COMMANDS = ("feedback-profile", "feedback-ros", "feedback-inspect", "feedback-review", "feedback-train")


def register(commands):
    profile = commands.add_parser(
        "feedback-profile", help="Measure a reference distribution on a pinned stream"
    )
    profile.add_argument("--samples", type=int, default=2048)
    profile.add_argument("--bins", type=int, default=4)
    ros = commands.add_parser(
        "feedback-ros", help="Publish shadow predictions and expose Prometheus metrics"
    )
    ros.add_argument("--profile", required=True, type=Path)
    ros.add_argument(
        "--session", required=True, help="Stable recording session name shared across restarts"
    )
    ros.add_argument("--joint-topic", default="/joint_states")
    ros.add_argument("--prediction-topic", default="/robodatakit/predictions")
    ros.add_argument(
        "--camera-topics", type=Path, help="JSON map from training camera names to ROS image topics"
    )
    ros.add_argument("--metrics-host", default="127.0.0.1")
    ros.add_argument("--metrics-port", type=int, default=9108)
    for flag, default in (
        ("max-age-ms", 80),
        ("max-gap-ms", 250),
        ("queue-size", 10),
        ("window", 64),
        ("persistence", 3),
        ("before", 8),
        ("after", 8),
    ):
        ros.add_argument("--" + flag, type=int, default=default)
    ros.add_argument("--threshold", type=float, default=0.25)
    ros.add_argument(
        "--jump", type=float, help="Maximum consecutive first-command change in action units"
    )
    ros.add_argument("--latency-ms", type=float, help="Capture predictions slower than this limit")
    inspect = commands.add_parser(
        "feedback-inspect", help="Show an incident and its decision timestamps"
    )
    inspect.add_argument("inbox", type=Path)
    inspect.add_argument("capture")
    review = commands.add_parser(
        "feedback-review", help="Seal an expert correction or reject a captured incident"
    )
    review.add_argument("inbox", type=Path)
    review.add_argument("decision", type=Path, help="Review JSON with the capture identifier")
    train = commands.add_parser(
        "feedback-train", help="Train and evaluate a candidate on separate recording sessions"
    )
    train.add_argument(
        "--source", required=True, help="Parent training run or numbered models:/NAME/NUMBER"
    )
    train.add_argument("--mlflow", type=Path)
    train.add_argument("--replay", type=int, default=24)
    train.add_argument("--epochs", type=int, default=5)
    train.add_argument("--batch-size", type=int, default=8)
    train.add_argument("--seed", type=int, default=17)
    train.add_argument("--lr", type=float, default=0.0005)
    train.add_argument(
        "--min-improvement",
        type=float,
        default=0.0,
        help="Required drop in session-averaged validation MAE",
    )
    for parser in (profile, ros, train):
        parser.add_argument("store", type=Path)
        parser.add_argument("--version", required=True, help="Full parent release identifier")
    for parser in (ros, train):
        parser.add_argument("--inbox", required=True, type=Path)
    for parser in (profile, train):
        parser.add_argument("--stream", required=True)
        parser.add_argument("--output", required=True, type=Path)
    for parser in (profile, ros):
        parser.add_argument("--backend", choices=("onnx", "tensorrt"), default="onnx")


def _ros(options):
    from .feedback import load_monitor
    from .feedback_ros import serve_ros

    host = options.pop("metrics_host")
    port = options.pop("metrics_port")
    if not 1 <= port <= 65535:
        raise ValueError("invalid metrics port")
    mapping = options.pop("camera_topics")
    topics = json.loads(mapping.read_text(encoding="utf-8")) if mapping else {}
    args = {
        k: options.pop(k)
        for k in ("joint_topic", "prediction_topic", "max_age_ms", "max_gap_ms", "queue_size")
    }
    monitor = load_monitor(**options)
    try:
        server, thread = monitor.metrics.start(host, port)
        try:
            serve_ros(monitor, camera_topics=topics, **args)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
    finally:
        monitor.close()


def dispatch(args):
    options = vars(args).copy()
    command = options.pop("command")
    if command == "feedback-ros":
        _ros(options)
        return 0
    if command == "feedback-profile":
        from .feedback_drift import build_profile

        result = build_profile(**options)
    elif command == "feedback-inspect":
        from .feedback_capture import read_capture

        record, arrays = read_capture(**options)
        result = dict(
            event=record,
            stamps=arrays["stamps"].tolist(),
            current_state=arrays["state"][:, -1].tolist(),
            proposals=arrays["prediction"][:, 0].tolist(),
        )
    elif command == "feedback-review":
        from .feedback_capture import review

        result = review(args.inbox, json.loads(args.decision.read_text(encoding="utf-8")))
    else:
        from .feedback import iterate

        result = iterate(**options)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 1 if command == "feedback-train" and not result["accepted"] else 0
