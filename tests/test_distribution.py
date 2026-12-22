"""Distribution, sampling and integration checks for the analysis extra."""

from collections import Counter
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from examples.make_demo import make_demo
from robodatakit import analyze_dataset, write_distribution
from robodatakit.cli import main
from robodatakit.distribution import settings
from robodatakit.distribution_stats import task_summary, channel_summary, action_geometry
from robodatakit.diversity import resample, trajectory_matrix, analyze_diversity, _subset


def sequence(i, a=0.0):
    t = np.array([0.0, 0.25, 1.0])
    return dict(
        episode=i,
        t=t,
        q=np.column_stack([a + t, np.ones(3)]),
        u=(a + np.array([1.0, 2.0, 4.0]))[:, None],
    )


class Distributions(unittest.TestCase):
    def test_fractional_task_and_declared_unobserved(self):
        episodes = [
            dict(t=[0, 1], counts=Counter({0: 1, 1: 1})),
            dict(t=list(range(8)), counts=Counter({1: 8})),
        ]
        report = task_summary(episodes, {0: "A", 1: "B", 2: "C"})
        a, b, c = report["items"]
        self.assertEqual((a["share"], a["episode_share"]), (0.10, 0.25))
        self.assertEqual((b["episodes"], b["episode_share"]), (2, 0.75))
        self.assertEqual(c["frames"], 0)
        self.assertAlmostEqual(
            report["normalized_entropy"], -(0.1 * np.log(0.1) + 0.9 * np.log(0.9)) / np.log(3)
        )
        self.assertAlmostEqual(task_summary(episodes[:1], {0: "A", 1: "B"})["effective"], 2.0)

    def test_step_boundaries_and_limits(self):
        data = [dict(u=np.array([[0.0], [0.02], [0.04]])), dict(u=np.array([[1.0], [1.01]]))]
        cfg = settings(dict(action_limits=[[0, 1]]))
        (axis,) = channel_summary(data, "u", {}, cfg)
        self.assertEqual((axis["step"]["n"], axis["stats"]["n"]), (3, 5))
        self.assertAlmostEqual(axis["step"]["max"], 0.02)
        self.assertEqual((axis["saturation"], axis["outside"]), (0.6, 0.2))
        self.assertEqual(sum(axis["stats"]["hist"]["counts"]), 5)

    def test_action_rank(self):
        a = np.arange(6.0)
        rank = action_geometry([dict(u=np.column_stack([a, -a, a * 0]))])
        self.assertEqual(rank["active"], [0, 1])
        self.assertAlmostEqual(rank["effective_rank"], 1.0)
        self.assertEqual(action_geometry([dict(u=np.ones((4, 1)))])["effective_rank"], 0.0)

    def test_resample_and_matrix(self):
        e = sequence(0)
        q, u = resample(e, 5)
        np.testing.assert_allclose(q[:, 0], np.arange(5) / 4)
        np.testing.assert_equal(u[:, 0], [1, 2, 2, 2, 4])
        other = dict(e, episode=1, t=e["t"] * 3 + 8, task_id=3)
        X, scaling = trajectory_matrix([e, other], 5)
        np.testing.assert_allclose(X[0], X[1])
        self.assertEqual(X.shape, (2, 10))
        self.assertEqual(scaling["state"]["active"], [True, False])
        np.testing.assert_allclose((X**2).sum(1), 2.0)
        self.assertFalse(analyze_diversity([e, other], [{}, {}], settings({}))["available"])

    def test_float32_clock_at_command_boundary(self):
        values = np.arange(32)[:, None]
        t = (np.arange(32) / 30).astype(np.float32).astype(float)
        _, u = resample(dict(t=t, q=values, u=values), 32)
        np.testing.assert_array_equal(u, values)
        t[3] += 0.00001
        _, u = resample(dict(t=t, q=values, u=values), 32)
        self.assertEqual(u[3, 0], 2)

    def test_diagnostic_sample_includes_rare_cluster(self):
        labels = np.zeros(10000, dtype=int)
        labels[-2:] = 1
        idx = _subset(len(labels), 42, labels)
        self.assertEqual(len(np.unique(idx)), 1500)
        self.assertEqual(int(labels[idx].sum()), 2)
        np.testing.assert_equal(idx, _subset(len(labels), 42, labels))

    def test_reject_bad_settings(self):
        for patch in (
            dict(umap=0),
            dict(tolerance=-0.1),
            dict(steps=15),
            dict(length_steps=1),
            dict(seed=True),
            dict(pca_variance=0),
            dict(min_dist=1.1),
            dict(bins=0),
            dict(k_max=1),
            dict(saturation_margin=0.5),
        ):
            with self.assertRaises(ValueError):
                settings(patch)

    def test_invalid_episodes_excluded_and_singleton(self):
        with TemporaryDirectory() as folder:
            root = Path(folder) / "raw"
            make_demo(root, broken=True)
            r = analyze_dataset(root)
            self.assertEqual([e["episode"] for e in r["excluded"]], [1, 2])
            self.assertFalse(r["diversity"]["available"])
            self.assertEqual(r["summary"]["frames"], 6)
            self.assertIsNone(r["tasks"]["normalized_entropy"])
            self.assertFalse(r["workspace"]["available"])
            self.assertIsNone(r["joints"][0]["saturation"])
            self.assertAlmostEqual(r["length"]["seconds"]["p50"], 5 / 30)
            for ep in ([1, 2], [], [3], [0, 0]):
                with self.assertRaises(ValueError):
                    analyze_dataset(root, episodes=ep)
            with redirect_stdout(StringIO()):
                self.assertEqual(main(["analyze", str(root)]), 1)

    def test_reports_safe_and_new_only(self):
        with TemporaryDirectory() as folder:
            root = Path(folder) / "raw"
            make_demo(root)
            note = "</script><script>alert(9)</script>"
            r = analyze_dataset(root, episodes=[1], note=note)
            html, detail = root.parent / "r.html", root.parent / "r.json"
            write_distribution(r, root, json_path=detail, html_path=html)
            self.assertEqual(json.loads(detail.read_text(encoding="utf-8"))["note"], note)
            text = html.read_text(encoding="utf-8")
            self.assertNotIn(note, text)
            self.assertNotIn("___DISTRIBUTION_JSON___", text)
            self.assertIn(r"\u003c/script\u003e", text)
            for path in [root / "unsafe.html", html, root.parent / "wrong.txt"]:
                with self.assertRaises(ValueError):
                    write_distribution(r, root, html_path=path)


@unittest.skipIf(find_spec("sklearn") is None, "install analysis extra")
class Diversity(unittest.TestCase):
    def test_nontrivial_separated_and_fallback(self):
        ep = [sequence(i, (i // 4) * 10.0 + 0.01 * i) for i in range(8)]
        rows = [{"task_id": i % 2} for i in range(8)]
        d = analyze_diversity(ep, rows, settings({"umap": False}))
        self.assertEqual((d["pca_dims"], d["k"]), (1, 2))
        self.assertAlmostEqual(d["effective_clusters"], 2.0)
        self.assertGreater(d["silhouette"], 0.99)
        self.assertEqual([row["cluster"] for row in rows], [0] * 4 + [1] * 4)
        self.assertEqual(d["clusters"][0]["primary_tasks"], {"0": 2, "1": 2})
        self.assertTrue(all(row["pca"][1] == 0 for row in rows))
        d = analyze_diversity(ep, rows, settings({"umap": False, "min_silhouette": 1.0}))
        self.assertEqual(d["k"], 1)
        self.assertIsNone(d["silhouette"])

    @unittest.skipIf(not find_spec("pandas") or not find_spec("umap"), "install analysis extra")
    def test_planted_modes_and_projection(self):
        from examples.make_distribution_demo import make_demo as generate
        from sklearn.metrics import adjusted_rand_score

        cfg = json.loads((Path(__file__).parents[1] / "examples/distribution_demo.json").read_text())
        with TemporaryDirectory() as folder:
            root = Path(folder) / "lab"
            generate(root)
            truth_path = root / "robodatakit/known_modes.json"
            truth = json.loads(truth_path.read_text(encoding="utf-8"))
            truth_path.unlink()  # held out before training
            r = analyze_dataset(root, cfg)
            d = r["diversity"]
            self.assertTrue(d["umap"]["available"])
            self.assertGreater(d["umap"]["trustworthiness"], 0.8)
            self.assertTrue(np.isfinite([e["umap"] for e in r["episodes"]]).all())
            self.assertEqual((d["k"], d["features"]), (4, 256))
            labels = [e["cluster"] for e in r["episodes"]]
            modes = {x["episode_index"]: x["mode"] for x in truth["episodes"]}
            self.assertAlmostEqual(
                adjusted_rand_score([modes[e["episode"]] for e in r["episodes"]], labels), 1.0
            )
            self.assertEqual((r["workspace"]["occupied"], r["workspace"]["eligible"]), (219, 1296))
            detail = root.parent / "test.json"
            config = root.parent / "config.json"
            config.write_text(json.dumps(cfg))
            with redirect_stdout(StringIO()):
                self.assertEqual(
                    main(
                        [
                            "analyze",
                            str(root),
                            "--no-umap",
                            "--config",
                            str(config),
                            "--json",
                            str(detail),
                        ]
                    ),
                    0,
                )
            second = json.loads(detail.read_text(encoding="utf-8"))
            self.assertEqual(labels, [e["cluster"] for e in second["episodes"]])
            self.assertFalse(second["diversity"]["umap"]["available"])


if __name__ == "__main__":
    unittest.main()
