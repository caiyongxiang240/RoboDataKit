"""Check paired inference, shared sources and the population of each endpoint."""

from importlib.util import find_spec
import unittest

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow to exercise the benchmark audit")

from robodatakit.bench_statistics import compare, components, grouped


def pair(session, delta, *, recording=None, path=None, family=None):
    return dict(
        session=session,
        recording=recording,
        path=path or session,
        family=family,
        baseline=dict(outcome="verified" if delta < 0 else "timeout"),
        candidate=dict(outcome="verified" if delta > 0 else "timeout"),
    )


def episodes(case, session, *, departure=False, seed=29, recording=None):
    """Supply a matched test pair without requiring a simulator or a trained checkpoint."""
    base = dict(
        dataset="reference",
        split="test",
        session=session,
        id=case,
        path=case,
        recording=recording,
        family=session,
        seed=seed,
        departure=departure,
        requested_frame=None,
        first_search=None,
        applied_frame=None,
        swept_frame=None,
        outcome="timeout",
        failed=not departure,
        wrong_commands=0,
        wrong_episode=False,
        wrong_intervals=0,
        wrong_seconds=0.0,
        min_gap_m=None,
        switches=0,
        losses=0,
        recovered=0,
        complete_losses=0,
        complete_recovered=0,
        late_recovered=0,
        unresolved_losses=0,
        censored_losses=0,
        expired=0,
        busy=0,
    )
    return [dict(base, arm=a, key=f"{case}-{seed}-{a}") for a in ("baseline", "candidate")]


class GroupTests(unittest.TestCase):
    def test_normalized_paths_and_recordings_link_aliases_transitively(self):
        pairs = [
            pair("c", 1, path="mirrored", recording="gait"),
            pair("b", 1, path="mirrored"),
            pair("a", 1, recording="gait", family="crossing"),
            pair("d", -1, family="crossing"),
            pair("e", 0),
        ]
        expected = dict(a="a", b="a", c="a", d="d", e="e")
        self.assertEqual(components(pairs), expected)
        self.assertEqual(components(pairs[::-1]), expected)
        self.assertEqual(components(pairs, families=True), dict(expected, d="a"))
        self.assertEqual(grouped(pairs)["rows"][0]["sessions"], ["a", "b", "c"])

    def test_unequal_variant_counts_change_the_naive_estimate(self):
        pairs = [pair("easy", 1) for _ in range(9)] + [pair("hard", -1)]
        # Nine gains and one regression give +0.8 per trial. Each source has one vote.
        report = grouped(pairs)
        self.assertEqual(report["count"], 2)
        self.assertEqual([r["pairs"] for r in report["rows"]], [9, 1])
        self.assertEqual(report["mean"], 0)
        self.assertEqual([r["without"] for r in report["rows"]], [-1, 1])
        self.assertEqual(report["sign_p"], 1)
        self.assertIsNone(report["interval"])

    def test_resampling_uses_groups_and_the_sign_test_omits_ties(self):
        pairs = [pair(str(i), d) for i, d in enumerate([1] * 6 + [-1, 0])]
        report = grouped(pairs)
        self.assertEqual(report, grouped(pairs[::-1]))
        self.assertEqual(report["mean"], 5 / 8)
        self.assertEqual(report["interval"], [0.125, 1.0])
        self.assertEqual((report["gains"], report["regressions"], report["ties"]), (6, 1, 1))
        self.assertEqual(report["sign_p"], 2 * (1 + 7) / 2**7)
        self.assertIsNone(grouped(pairs[:-1])["interval"])
        self.assertIsNone(grouped([pair("x", 0)])["sign_p"])

    def test_group_membership_is_fixed_before_selecting_arrivals_or_departures(self):
        trials = (
            episodes("a-in", "a", recording="train-1")
            + episodes("b-in", "b")
            + episodes("b-out", "b", departure=True, recording="train-1")
            + episodes("a-out", "a", departure=True)
        )
        trials[1].update(outcome="verified", failed=False)
        trials[5].update(first_search=60, requested_frame=60, applied_frame=61, swept_frame=90)
        trials[7].update(first_search=60, requested_frame=60, applied_frame=62, swept_frame=91)
        report = compare(trials, [], [])
        for key in ("groups", "families", "departures"):
            self.assertEqual(report[key]["count"], 1)
            self.assertEqual(report[key]["rows"][0]["pairs"], 2)
            self.assertIsNone(report[key]["rows"][0]["without"])
        self.assertEqual(report["groups"]["mean"], 0.5)
        self.assertEqual(report["departures"]["mean"], 1)
        totals = report["sensitivities"][0]["candidate"]
        self.assertEqual((totals["swept"], totals["swept_by_6s"]), (2, 1))

    def test_only_exploratory_exclusion_extends_to_aliases(self):
        a, b = episodes("a", "first", recording="gait")
        source = dict(a, id="dev", split="development", key="dev", session="other")
        calls = []
        for r in (a, source):
            r.update(requested_frame=60, first_search=60)
            calls.append(
                dict(
                    dataset="reference", split=r["split"], trace_key=r["key"], frame=60, window="shared"
                )
            )
        trials = [a, b, source] + episodes("b", "alias", recording="gait")
        original, published, exploratory = compare(trials, calls, ["first"])["sensitivities"]
        self.assertEqual(published["excluded"], ["first"])
        self.assertEqual(exploratory["excluded"], ["alias", "first"])
        self.assertEqual(
            [r["baseline"]["trials"] for r in (original, published, exploratory)], [2, 1, 0]
        )

    def test_missing_duplicate_or_misaligned_pairs_fail_closed(self):
        a, b = episodes("case", "session")
        for trials in ([a], [a, a, b], [a, dict(b, seed=30)], [a, dict(b, recording="other")]):
            with self.subTest(trials=trials), self.assertRaises(ValueError):
                compare(trials, [], [])
        for seed in (None, "", True):
            with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, "seed"):
                compare(episodes("case", "session", seed=seed), [], [])

    def test_empty_groups_have_no_effect_or_inference(self):
        empty = compare([], [], [])
        self.assertEqual(empty["by_seed"], [])
        self.assertEqual(empty["windows"]["test_calls"], 0)
        for departure, key in ((False, "departures"), (True, "groups")):
            report = compare(episodes("case", "s", departure=departure), [], [])
            self.assertEqual(report[key]["count"], 0)
            self.assertEqual(report[key]["rows"], [])
            for field in ("mean", "interval", "sign_p"):
                self.assertIsNone(report[key][field])
