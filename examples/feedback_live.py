"""Expose the two-camera experiment at ten decisions per second for a local Grafana session."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import time

from feedback_lab import observation
from robodatakit.feedback import load_monitor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Output of feedback_lab.py")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9108)
    parser.add_argument("--seconds", type=int, default=120)
    args = parser.parse_args()
    if args.seconds < 1 or not 1 <= args.port <= 65535:
        parser.error("choose a positive duration and a port from 1 to 65535")
    profile = args.root / "profile.json"
    version = json.loads(profile.read_text(encoding="utf-8"))["release"]
    with closing(
        load_monitor(
            args.root / "releases",
            version,
            profile,
            args.root / "live-inbox",
            window=24,
            threshold=1.5,
            persistence=3,
        )
    ) as monitor:
        server, thread = monitor.metrics.start(args.host, args.port)
        try:
            print(f"Serving /metrics on {args.host} port {args.port}", flush=True)
            start = time.monotonic()
            for i in range(args.seconds * 10):
                time.sleep(max(0, start + i / 10 - time.monotonic()))
                # Keep the task fixed. Only the side view changes during seconds 30 through 89.
                state, views = observation(i, 0.45, bright=300 <= i % 1200 < 900)
                stamp = 1_000_000_000 + i * 100_000_000
                monitor.observe(
                    stamp, state, views, camera_stamps={k: stamp - 30_000_000 for k in views}
                )
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    main()
