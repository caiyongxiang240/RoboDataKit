"""Check reproducibility, source ownership and the boundary around evaluator-only cases."""

from collections import Counter
from importlib.util import find_spec
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow to exercise paired designs")

from robodatakit.batch_store import digest
from robodatakit.bench_probe import DISTANCES
from robodatakit.pair_plan import cells, generate, load, open_reservation, public, read, validate

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/paired.json"


class DesignTests(unittest.TestCase):
    def setUp(self):
        self.design = read(EXAMPLE)

    def test_source_order_is_immaterial_and_randomization_is_blocked_by_session(self):
        design = self.design
        rows = public(design)["cases"]
        self.assertEqual(rows, public(dict(design, sources=design["sources"][::-1]))["cases"])
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        self.assertEqual(Counter(r["split"] for r in rows), {"development": 144, "validation": 72})
        for source in design["sources"]:
            block = [r for r in rows if r["session"] == source["session"]]
            self.assertEqual(len({r["seed"] for r in block}), 1)
            self.assertEqual(len({r["split"] for r in block}), 1)
        changed = public(dict(design, seed=design["seed"] + 1))["cases"]
        for left, right in zip(rows, changed):
            self.assertEqual({k for k in left if left[k] != right[k]}, {"id", "seed"})

    def test_omissions_remove_complete_timing_cells_without_renaming_other_cases(self):
        design = self.design
        self.assertEqual(len(list(cells(design))), 80)
        full = public(dict(design, omit=[]))["cases"]
        self.assertEqual(len(full), 240)
        kept = [r for r in full if (r["clear_frame"], r["delay_ms"]) != (66, 60)]
        self.assertEqual(public(design)["cases"], kept)

    def test_timing_and_seed_bounds_require_integers_and_distinct_cells(self):
        validate(dict(self.design, clear_frames=[31, 150], delays_ms=[0, 100], omit=[], seed=2**32 - 1))
        for change in (
            dict(seed=True),
            dict(seed=2**32),
            dict(test_groups=0),
            dict(test_groups=33),
            dict(clear_frames=[30]),
            dict(clear_frames=[151]),
            dict(clear_frames=[40.0]),
            dict(clear_frames=[60, 60]),
            dict(delays_ms=[]),
            dict(delays_ms=[-1]),
            dict(delays_ms=[101]),
            dict(delays_ms=[60, 0]),
            dict(omit=[[66, False]]),
            dict(omit=[[42, 0]]),
            dict(omit=[[66, 0], [66, 0]]),
            dict(clear_frames=[66], delays_ms=[0], omit=[[66, 0]]),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate({**self.design, "omit": [], **change})

    def test_relabeling_a_source_cannot_move_it_between_partitions(self):
        first, second, _ = self.design["sources"]
        for source in (
            dict(second, session=first["session"]),
            dict(second, distance=first["distance"], family="pause"),
            dict(second, family="arc"),
            dict(second, split="test"),
            dict(second, distance=3.14),
            dict(second, distance=3.86),
            *(dict(second, distance=d) for d in DISTANCES),
        ):
            with self.subTest(source=source), self.assertRaises(ValueError):
                public(dict(self.design, sources=[first, source]))


class ReservationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output, self.vault = self.root / "research", self.root / "reserved"
        self.file = self.vault / "reservation.json"
        self.design = read(EXAMPLE)

    def test_published_files_expose_only_the_design_and_commitment(self):
        result = generate(EXAMPLE, self.output, reserve=self.vault)
        self.assertEqual({p.name for p in self.output.iterdir()}, {"plan.json", "commitment.json"})
        self.assertEqual(load(self.output), public(self.design))
        self.assertEqual(
            read(self.output / "commitment.json"),
            dict(design=digest(self.design), commitment=result["commitment"]),
        )
        self.assertEqual(digest(read(self.file)), result["commitment"])
        if os.name == "posix":
            self.assertEqual(self.vault.stat().st_mode & 0o077, 0)
            self.assertEqual(self.file.stat().st_mode & 0o077, 0)
        held = open_reservation(self.vault, self.design, result["commitment"])
        self.assertEqual({(r["split"], r["family"]) for r in held}, {("test", "arc")})
        self.assertEqual(sorted(Counter(r["session"] for r in held).values()), [72, 72])
        reserved = {r["distance"] for r in held}
        self.assertEqual(len(reserved), 2)
        self.assertTrue(reserved.isdisjoint(DISTANCES))
        self.assertTrue(reserved.isdisjoint(s["distance"] for s in self.design["sources"]))

    def test_loading_regenerates_both_case_lists_even_if_the_changed_file_is_rehashed(self):
        pin = generate(EXAMPLE, self.output, reserve=self.vault)["commitment"]
        path = self.output / "plan.json"
        manifest = read(path)
        manifest["cases"][0]["split"] = "test"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaises(ValueError):
            load(self.output)

        with self.assertRaises(ValueError):
            open_reservation(self.vault, dict(self.design, seed=0), pin)
        reserved = read(self.file)
        reserved["cases"].pop()
        self.file.write_text(json.dumps(reserved), encoding="utf-8")
        for commitment in (pin, digest(reserved)):
            with self.assertRaises(ValueError):
                open_reservation(self.vault, self.design, commitment)

    def test_nested_paths_and_symlinked_reservations_are_rejected(self):
        for destination in (self.output, self.output / "private", self.root):
            with self.assertRaises(ValueError):
                generate(EXAMPLE, self.output, reserve=destination)
            self.assertFalse(self.output.exists())
        pin = generate(EXAMPLE, self.output, reserve=self.vault)["commitment"]
        moved = self.file.rename(self.root / "moved.json")
        self.file.symlink_to(moved)
        with self.assertRaises(ValueError):
            open_reservation(self.vault, self.design, pin)

    def test_confirmation_requires_both_research_partitions(self):
        path = self.root / "design.json"
        design = dict(self.design, sources=self.design["sources"][:1])
        path.write_text(json.dumps(design), encoding="utf-8")
        with self.assertRaises(ValueError):
            generate(path, self.output, reserve=self.vault)
        self.assertFalse(self.vault.exists())
        self.assertFalse(self.output.exists())
        self.assertNotIn("commitment", generate(path, self.output))
        self.assertEqual(load(self.output), public(design))
