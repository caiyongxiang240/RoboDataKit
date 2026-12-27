"""Command-line entry points for policy export, verification, timing and service."""

import json
from pathlib import Path

COMMANDS = ("deploy-export", "deploy-verify", "deploy-benchmark", "deploy-serve")


def register(commands):
    export = commands.add_parser(
        "deploy-export", help="Publish a verified policy and print its release identifier"
    )
    export.add_argument("source", help="Stream training directory or models:/NAME/NUMBER")
    export.add_argument("--store", required=True, type=Path)
    export.add_argument(
        "--tensorrt", choices=("fp32", "fp16"), help="Also compile and verify a local TensorRT engine"
    )
    export.add_argument(
        "--workspace-mib", type=int, default=1024, help="TensorRT workspace limit in MiB"
    )
    verify = commands.add_parser("deploy-verify", help="Compare every action coordinate with the source")
    bench = commands.add_parser(
        "deploy-benchmark", help="Check parity and time single-request predictions"
    )
    bench.add_argument("--warmup", type=int, default=10)
    bench.add_argument("--iterations", type=int, default=100)
    serve = commands.add_parser("deploy-serve", help="Start a single-process FastAPI policy service")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    for parser in (verify, bench, serve):
        parser.add_argument("store", type=Path)
        parser.add_argument(
            "--version", required=True, help="Full release identifier from deploy-export"
        )
        parser.add_argument("--backend", choices=("onnx", "tensorrt"), default="onnx")
    for parser in (verify, bench):
        parser.add_argument(
            "--source", required=True, help="Original stream training directory or models:/NAME/NUMBER"
        )
    for parser in (export, verify, bench):
        parser.add_argument(
            "--stream", required=True, help="Directory or S3 prefix for the recorded training stream"
        )
        parser.add_argument(
            "--mlflow", type=Path, help="Local MLflow store for a numbered model version"
        )
        parser.add_argument(
            "--samples", type=int, default=24, help="Maximum number of decisions in stream order"
        )


def dispatch(args):
    options = vars(args).copy()
    command = options.pop("command")
    if command == "deploy-serve":
        from .deploy_service import serve

        serve(**options)
        return 0
    if command == "deploy-export":
        from .deploy_export import export_release

        print(export_release(**options)["id"])
        return 0
    if command == "deploy-verify":
        from .deploy_export import verify_release

        report = verify_release(**options)
    else:
        from .deploy_benchmark import benchmark

        report = benchmark(**options)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0
