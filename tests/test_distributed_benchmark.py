"""Ensure performance comparisons reject different datasets or cache outcomes."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import unittest
from unittest.mock import patch

from examples import benchmark_distributed as bench


def run_result(count, hits, version="v1"):
    return dict(
        status="published" if version else "paused",
        version=version,
        metrics=dict(
            completed=count,
            cache_hits=hits,
            episodes=count,
            frames=count * 10,
            input_bytes=1000,
            output_bytes=500,
            retries=0,
            p95_recording_s=0.3,
        ),
        jobs=[{"node_id": f"worker-{n % 2}"} for n in range(count)],
    )


class DistributedBenchmark(unittest.TestCase):
    def test_isolated_prefixes_and_new_work(self):
        calls = [
            run_result(5, 0),
            run_result(5, 0),
            run_result(2, 0, None),
            run_result(5, 2),
            run_result(5, 5),
        ]
        with (
            patch.object(bench, "read_plan", return_value=({}, range(5))),
            patch.object(bench, "stage_plan", return_value="input") as stage,
            patch.object(bench, "run_distributed", side_effect=[run_result(5, 0), *calls, *calls]),
            patch.object(bench, "verify_version", return_value={"version": "v1"}) as verify,
            redirect_stdout(StringIO()),
        ):
            data = bench.benchmark(Path("plan.json"), "s3://sample/bench", repeats=2)
        self.assertEqual(len({call.args[1] for call in stage.call_args_list}), 7)
        self.assertEqual(verify.call_count, 9)
        first, second = data["runs"]
        self.assertEqual(first["order"], list(reversed(second["order"])))
        self.assertEqual(first["resume"]["recordings_per_node"], [3, 2])
        self.assertEqual(data["median"]["resume"]["converted"], 3)
        self.assertEqual(data["median"]["cached"]["new_recordings_per_second"], 0)

    def test_inconsistent_trials_cannot_enter_the_summary(self):
        with patch.object(bench, "verify_version", return_value={"version": "v1"}):
            for result in (run_result(5, 1), run_result(4, 0), run_result(5, 0, "v2")):
                with (
                    patch.object(bench, "run_distributed", return_value=result),
                    self.assertRaises(RuntimeError),
                ):
                    bench._trial("input", "s3://sample/bench", 2, 2, 5, 0, expected="v1")
            with patch.object(bench, "run_distributed", return_value=run_result(5, 0)):
                with self.assertRaises(RuntimeError):
                    bench._trial("input", "s3://sample/bench", 2, 2, 5, 0, expected="v2")
