"""Create review snapshots for synthetic timing cards. Decisions are scripted for tests only."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from robodatakit.replay import build_replay

if __package__:
    from .make_review_demo import make_review_demo
else:
    from make_review_demo import make_review_demo


def make_demo(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    source = folder / "raw"
    make_review_demo(source)
    config = json.loads(Path(__file__).with_name("review_demo.json").read_text())
    now = datetime.now(timezone.utc).isoformat()
    for ep in (0, 1):
        data = build_replay(source, episode=ep, review_config=config)
        doc = dict(data["review"], schema="robodatakit.review/1", episode=ep, exported_at=now)
        if ep == 1:
            # The manual interval overlaps the automatic velocity/acceleration hits.
            doc["events"].append(
                dict(
                    id=f"{doc['run_id']}:1:5:7:manual:0",
                    episode=ep,
                    rule="manual",
                    frame=5,
                    end_frame=7,
                    slot=5,
                    end_slot=7,
                    axes=[0],
                    start_s=data["times"][5],
                    end_s=data["times"][7],
                    axis_names=[data["axes"][0]],
                    values=[],
                    limits=[],
                )
            )
        for event in doc["events"]:
            reject = event["rule"] != "action_jump"
            event["review"] = dict(
                status="confirmed" if reject else "dismissed",
                note="Synthetic exercise only",
                updated_at=now,
            )
        (folder / f"ep{ep}.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(f"Generated {source} and two simulated reviews.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    make_demo(parser.parse_args().dest)
