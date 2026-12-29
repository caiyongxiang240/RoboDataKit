"""Exercise the budget, proposal boundary and durable search driver without a model service."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow to exercise the search protocol")

from robodatakit import pair_plan, search_ledger as ledger, search_plan as plan
from robodatakit import search_proposals as proposals, search_runs as runs
from robodatakit.batch_store import _encode, digest
from robodatakit.pair_plan import read

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
LOCAL = dict(model="fixture-v1", port=1234)
FIRST = proposals.fixed("grid", None, 1)


class DesignTests(unittest.TestCase):
    def test_frozen_panel_and_budget(self):
        config = read(EXAMPLES / "search.json")
        cases = pair_plan.public(config["design"])["cases"]
        dev = plan.panel(cases, "development")
        val = plan.panel(cases, "validation")
        self.assertEqual(len(dev), 12)
        self.assertEqual(len(val), 24)
        self.assertEqual({s for _, s in dev}, {28, 29, 30})
        self.assertEqual({tuple(c[k] for k in pair_plan.AXES) for c, _ in dev}, set(plan.BLOCKS))
        self.assertTrue({c["session"] for c, _ in dev}.isdisjoint(c["session"] for c, _ in val))
        for broken in (cases + [dev[0][0]], [c for c in cases if c != dev[0][0]]):
            with self.assertRaises(ValueError):
                plan.panel(broken, "development")
        for changes in (dict(slots=13), dict(slots=True), dict(seeds=[7, 7]), dict(score="altered")):
            with self.assertRaises(ValueError):
                plan.protocol(dict(config, **changes))
        self.assertNotEqual(plan.protocol(config), plan.protocol(dict(config, slots=1)))

    def test_fixed_search_and_untrusted_responses(self):
        def sequence(method, seed):
            return [proposals.parse(proposals.fixed(method, seed, i))["candidate"] for i in range(1, 13)]

        self.assertEqual(sequence("grid", None), proposals.grid())
        sample = sequence("random", 7)
        self.assertEqual(sample, sequence("random", 7))
        self.assertNotEqual(sample, sequence("random", 43))
        self.assertEqual(len(set(map(digest, sample))), 12)
        self.assertTrue(all(t in proposals.domain() for t in sample))
        for reply in (
            '{"wait_calls":0,' + FIRST[1:],
            json.dumps(dict(json.loads(FIRST), sweep_rad=0)),
            json.dumps(dict(json.loads(FIRST), hypothesis="")),
            FIRST + " " * 4096,
        ):
            with self.assertRaises(ValueError):
                proposals.parse(reply)

    def test_local_chat_request_and_usage(self):
        query = dict(restart=7, slot=1, instructions="Request a timer.")
        with patch.object(proposals, "HTTPConnection") as connect:
            conn = connect.return_value
            response = conn.getresponse.return_value
            response.status = 200
            response.read.return_value = _encode(
                dict(choices=[dict(message=dict(content=FIRST))], usage=dict(total_tokens=23))
            )
            self.assertEqual(proposals.local(query, 1234, "fixture-v1", 5), (FIRST, 23))
            connect.assert_called_once_with("127.0.0.1", 1234, timeout=5)
            body = json.loads(conn.request.call_args.args[2])
            self.assertEqual(body["messages"][0]["content"], query["instructions"])
            self.assertEqual(json.loads(body["messages"][1]["content"]), dict(restart=7, slot=1))
            conn.close.assert_called_once()


class _Evidence:
    """Replace only simulation. The first timer wins development and all policies tie in validation."""

    def __init__(self):
        self.jobs = {}
        self.readonly = False
        self.fail = None
        self.interrupt = None

    def panel(self, candidate, panel, *, owner):
        rows, jobs = [], []
        for case, seed in panel:
            clean = case["split"] == "validation" or candidate == proposals.grid()[0]
            rows.append(
                dict(
                    case=case["id"],
                    session=case["session"],
                    family=case["family"],
                    seed=seed,
                    public_frame=75,
                    decision_frame=90,
                    clean=clean,
                    timely=True,
                    return_outcome="verified" if clean else "timeout",
                    departure_outcome="timeout",
                    return_expired=0,
                    departure_expired=0,
                    wrong_ticks=0,
                    exposure_frames=0,
                    latency_frames=45,
                    transitions=2,
                )
            )
            for future in ("return", "departure"):
                key = digest([case["id"], seed, candidate, future])
                if self.readonly and key not in self.jobs:
                    raise AssertionError("a review attempted to create new evidence")
                receipt = self.jobs.setdefault(key, dict(key=key, owner=owner, seconds=0.25))
                jobs.append(dict(receipt, hit=receipt["owner"] != owner))
                if self.interrupt == owner:
                    raise KeyboardInterrupt
                if self.fail == owner:
                    raise RuntimeError("worker exited after one episode")
        return rows, jobs

    def account(self, owner, *, candidate, panel):
        return [dict(r, hit=False) for r in self.jobs.values() if r["owner"] == owner]


class StudyTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan, self.out = self.root / "plan", self.root / "study"
        self.evidence = _Evidence()
        fake = patch.object(runs, "Evidence", return_value=self.evidence)
        self.factory = fake.start()
        self.addCleanup(fake.stop)

    def prepare(self, slots=1, seeds=(7,)):
        path = self.root / "config.json"
        path.write_bytes(_encode(dict(read(EXAMPLES / "search.json"), slots=slots, seeds=seeds)))
        result = plan.prepare(path, EXAMPLES / "benchmark.json", self.plan)
        self.assertEqual(result["candidate_episodes"], 24 * slots * (1 + 2 * len(seeds)))
        return result["protocol"]

    def events(self):
        return sorted((self.out / "ledger").glob("*.json"))

    def test_every_slot_counts_and_an_incomplete_trial_retains_its_cost(self):
        self.prepare(slots=4)
        self.evidence.fail = "adaptive/7/4"
        invalid = json.dumps(dict(json.loads(FIRST), evaluator="override"))
        last = json.dumps(dict(json.loads(FIRST), wait_calls=4, pause_calls=2))
        replies = [(text, 11) for text in (invalid, FIRST, FIRST, last)]
        with patch.object(proposals, "local", side_effect=replies) as model:
            runs.run(self.plan, self.out, **LOCAL)
            report = read(self.out / "report.json")
            result = report["runs"][-1]
            self.assertEqual(report["control_cost"]["logical"], 72)
            self.assertEqual(result["logical"], 96)
            self.assertEqual((result["computed"], result["hits"]), (1, 24))
            self.assertEqual(result["first_feasible"], 2)
            self.assertEqual(
                [t["status"] for t in result["trials"]], ["invalid", "eligible", "duplicate", "failed"]
            )
            self.assertEqual(result["trials"][-1]["simulation_seconds"], 0.25)
            self.assertEqual(sum(t["tokens"] for t in result["trials"]), 44)
            feedback = model.call_args.args[0]
            self.assertEqual(len(feedback["trials"]), 3)
            self.assertNotIn("aisle-east", json.dumps(feedback))
            self.assertNotIn("families", feedback["trials"][1]["result"])
            self.assertEqual(runs.verify(self.out, replay=True)["logical"], 288)
            self.assertTrue(self.factory.call_args.kwargs["replay"])
            self.assertEqual(model.call_count, 4)

    def test_paused_slot_retains_its_receipts_and_elapsed_time_floor(self):
        self.prepare()
        self.assertEqual(runs.run(self.plan, self.out, maximum=1, **LOCAL)["status"], "paused")
        last = self.events()[-1]
        saved = read(last)
        self.assertEqual(saved["data"]["trial"]["simulation_seconds"], 6)
        saved["data"]["trial"]["seconds"] = 5
        last.write_bytes(_encode(saved))
        with self.assertRaises(ValueError):
            runs.run(self.plan, self.out, maximum=1, **LOCAL)

    def test_interrupt_after_dispatch_never_sends_another_model_request(self):
        self.prepare()
        with patch.object(proposals, "local", side_effect=KeyboardInterrupt) as model:
            with self.assertRaises(KeyboardInterrupt):
                runs.run(self.plan, self.out, **LOCAL)
            self.assertEqual(read(self.events()[-1])["kind"], "request")
            self.assertEqual(runs.run(self.plan, self.out, **LOCAL)["completed"], 3)
            self.assertEqual(runs.verify(self.out)["status"], "frozen")
            model.assert_called_once()
        adaptive = read(self.out / "report.json")["runs"][-1]
        self.assertEqual(adaptive["outcomes"]["failed"], 1)
        self.assertEqual(adaptive["finalist"], "History")

    def test_a_committed_reply_survives_a_driver_exit_during_simulation(self):
        self.prepare()
        self.evidence.interrupt = "adaptive/7/1"
        reply = json.dumps(dict(json.loads(FIRST), wait_calls=1, scan_calls=2))
        with patch.object(proposals, "local", return_value=(reply, 19)) as model:
            with self.assertRaises(KeyboardInterrupt):
                runs.run(self.plan, self.out, **LOCAL)
            self.assertEqual(read(self.events()[-1])["kind"], "reply")
            self.evidence.interrupt = None
            runs.run(self.plan, self.out, **LOCAL)
            runs.verify(self.out)
            model.assert_called_once()
        trial = read(self.out / "report.json")["runs"][-1]["trials"][0]
        self.assertEqual((trial["computed"], trial["hits"], trial["tokens"]), (24, 0, 19))

    def test_restart_isolation_freeze_and_stable_selection(self):
        self.prepare(seeds=(7, 43))
        with patch.object(proposals, "local", return_value=(FIRST, 3)) as model:
            runs.run(self.plan, self.out, maximum=2, **LOCAL)
            with self.assertRaises(ValueError):
                runs.validate(self.out)
            with self.assertRaises(ValueError):
                runs.run(self.plan, self.out, port=1234, model="other")
            runs.run(self.plan, self.out, **LOCAL)
            self.assertEqual([c.args[0]["trials"] for c in model.call_args_list], [[], []])
            self.assertEqual(runs.validate(self.out)["selected"], "History")
            self.assertEqual(runs.verify(self.out)["status"], "selected")
            with self.assertRaises(ValueError):
                runs.run(self.plan, self.out, **LOCAL)
            self.assertEqual(model.call_count, 2)
        finalists = read(self.out / "finalists.json")["entries"]
        self.assertEqual(finalists[-1][1], proposals.grid()[0])
        self.assertEqual(len(read(self.out / "validation.json")["results"]["results"]), len(finalists))

    def test_exchange_replay_requires_matching_feedback_and_contiguous_records(self):
        protocol = self.prepare()
        folder = self.root / "exchange"
        options = dict(exchange=folder, model="fixture-v1")
        first = runs.run(self.plan, self.out, **options)
        self.assertEqual(first["status"], "waiting")
        self.assertEqual(first, runs.run(self.plan, self.out, **options))
        self.factory.return_value = _Evidence()
        with self.assertRaisesRegex(ValueError, "changed search record"):
            runs.run(self.plan, self.root / "other-model", exchange=folder, model="another-model")
        self.factory.return_value = self.evidence
        (request,) = folder.rglob("*.request.json")
        reply = request.with_name(request.name.replace(".request.", ".response."))
        reply.write_text(FIRST, encoding="utf-8")
        runs.run(self.plan, self.out, **options)
        tape = self.root / "recording.json"
        row = dict(read(self.events()[-2])["data"], seed=7, slot=1)
        self.assertEqual(row["query"], digest(read(request)))
        transcript = dict(format=ledger.TRANSCRIPT, model="fixture-v1", protocol=protocol, rounds=[row])
        self.assertEqual(read(self.out / "transcript.json"), transcript)
        tape.write_bytes(_encode(transcript))
        other = self.root / "recorded"
        self.factory.return_value = _Evidence()
        runs.run(self.plan, other, recording=tape)
        runs.verify(other, reference=self.out / "summary.json")
        self.factory.return_value = self.evidence
        row["query"] = digest("different feedback")
        tape.write_bytes(_encode(transcript))
        with self.assertRaisesRegex(ValueError, "feedback"):
            runs.run(self.plan, self.root / "different", recording=tape)
        events = self.events()
        events[1].write_bytes((other / "ledger" / events[1].name).read_bytes())
        with self.assertRaises(ValueError):
            runs.verify(self.out)
        events[1].unlink()
        with self.assertRaisesRegex(ValueError, "noncontiguous"):
            runs.verify(self.out)
