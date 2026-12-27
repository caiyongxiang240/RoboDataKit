"""Fixed-scene comparisons with known seed-level differences and exact tails."""

from copy import deepcopy
import json
import unittest

import numpy as np

from robodatakit.study_stats import DOMAINS, VARIANTS, _holm, _sign_flip, summarize


def grid(seeds=(11, 12, 13), models=("act",), trials=2):
    plan = dict(models=list(models), seeds=list(seeds), trials=trials, trial_seed=2_100_000)
    runs = []
    for model in models:
        for seed in seeds:
            for v in VARIANTS:
                run = dict(
                    model=model,
                    seed=seed,
                    variant=v,
                    metrics={"nmae": 0.05 if v == "full" else 0.08},
                    rollout={
                        d: [
                            dict(seed=plan["trial_seed"] + i, success=v == "full") for i in range(trials)
                        ]
                        for d in DOMAINS
                    },
                )
                runs.append(run)
    return runs, plan


class PairedInference(unittest.TestCase):
    def test_repeated_scenes_are_not_replicates(self):
        for trials in (1, 33):
            runs, plan = grid(trials=trials)
            result = summarize(runs, plan)
            self.assertEqual(result["seed_count"], 3)
            self.assertEqual(result["scene_count"], trials)
            row = result["comparisons"][0]
            self.assertEqual(row["n"], 3)
            self.assertEqual(row["wins"], 3 * trials)
            self.assertEqual(row["delta"], 1)
            self.assertEqual(row["ci95"], [1, 1])
            self.assertEqual(row["method"], "exact")
            self.assertEqual(row["p"], 2 / 8)
            self.assertEqual(row["p_holm"], 1)
            self.assertEqual(row["per_seed"][0]["seed"], 11)
            self.assertAlmostEqual(row["reference_nmae"], 0.05)
            self.assertAlmostEqual(row["variant_nmae"], 0.08)
            json.dumps(result, allow_nan=False)

    def test_scene_and_seed_identity_determine_pairing(self):
        runs, plan = grid()
        for run in runs:
            if run["seed"] == 12:
                for record in run["rollout"]["in_domain"]:
                    record["success"] = run["variant"] != "full"
            if run["seed"] == 13:
                records = run["rollout"]["in_domain"]
                records[0]["success"] = False
                records[1]["success"] = True
                if run["variant"] == "full":
                    records.reverse()
        result = summarize(runs, plan)
        self.assertEqual(result, summarize(list(reversed(runs)), plan))
        row = result["comparisons"][0]
        self.assertEqual([pair["delta"] for pair in row["per_seed"]], [1, -1, 0])
        self.assertEqual([row[k] for k in ("wins", "losses", "ties")], [2, 2, 2])
        self.assertEqual(row["reference_rate"], row["variant_rate"])
        self.assertEqual(row["p"], 1)
        self.assertEqual(row["ci95"], [-1, 1])

    def test_family_spans_policies_and_single_factor_primary_contrasts_only(self):
        result = summarize(*grid(range(9), ("act", "diffusion")))
        self.assertEqual(result["family_size"], 8)
        self.assertEqual(len(result["comparisons"]), 20)
        for row in result["comparisons"]:
            primary = row["domain"] == "in_domain" and row["variant"] != "raw"
            self.assertEqual(row["primary"], primary)
            self.assertEqual(row["ci95"], [1, 1])
            if primary:
                self.assertEqual(row["p"], 2 / 512)
                self.assertEqual(row["p_holm"], 8 * 2 / 512)
            else:
                for k in ("method", "p", "p_holm"):
                    self.assertIsNone(row[k])

    def test_holm_step_down_keeps_order_and_is_monotone(self):
        adjusted = _holm([0.24, 0.03, 0.01, 0.031, 1.0])
        np.testing.assert_allclose(adjusted, [0.48, 0.12, 0.05, 0.12, 1.0])

    def test_one_seed_is_descriptive(self):
        result = summarize(*grid([42]))
        for row in result["comparisons"]:
            self.assertEqual(row["delta"], 1)
            for k in ("method", "p", "p_holm", "ci95"):
                self.assertIsNone(row[k])

    def test_exact_zero_ties_and_reproducible_monte_carlo(self):
        self.assertEqual(_sign_flip(np.array([1, 1, 0])), (0.5, "exact"))
        self.assertEqual(_sign_flip(np.zeros(16, dtype=int)), (1.0, "exact"))
        gaps = np.full(17, 500, dtype=int)
        p, method = _sign_flip(gaps)
        self.assertEqual(method, "monte_carlo")
        self.assertGreater(p, 0)
        self.assertLess(p, 0.001)
        self.assertEqual((p, method), _sign_flip(-gaps))

    def test_incomplete_unbalanced_and_malformed_runs_fail(self):
        original, plan = grid()
        for mutate in (
            lambda r: r.pop(),
            lambda r: r.append(r[0]),
            lambda r: r[1].update(seed=15),
            lambda r: r[0].update(seed=True),
            lambda r: r[0].update(variant="baseline"),
            lambda r: r[1]["metrics"].update(nmae=float("nan")),
            lambda r: r[1]["metrics"].update(nmae=-1),
            lambda r: r[1]["rollout"].pop("in_domain"),
            lambda r: r[1]["rollout"]["shifted"].pop(),
            lambda r: r[1]["rollout"]["shifted"][0].update(seed=2_100_001),
            lambda r: r[0]["rollout"]["in_domain"][1].update(seed=2_100_002),
            lambda r: r[1]["rollout"]["in_domain"][0].update(success=1),
        ):
            runs = deepcopy(original)
            mutate(runs)
            with self.assertRaises(ValueError):
                summarize(runs, plan)
        for change in (dict(models=[]), dict(seeds=[11, 11]), dict(trials=0), dict(trial_seed=-1)):
            with self.assertRaises(ValueError):
                summarize(original, {**plan, **change})
