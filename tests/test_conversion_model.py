"""Regressions that do not require an HDF5 library or video codec."""

from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from robodatakit.cli import main
from robodatakit.conversion import convert
from robodatakit.conversion_model import _matches


class ClockAndOutput(unittest.TestCase):
    def test_nearest_ties_with_unix_time_in_nanoseconds(self):
        ticks = 1_700_000_000_000_000_000 + np.arange(10) * 100_000_000
        source = (ticks[:, None] + [-10_000_000, 10_000_000]).ravel() / 1e9
        metrics = {}
        pairs = _matches(zip(source, range(20)), ticks / 1e9, "nearest", 0.05, "state", metrics)
        self.assertEqual([i for _, i in pairs], list(range(0, 20, 2)))
        self.assertEqual(metrics["future_frames"], 0)

    def test_causal_boundary_and_unmatched_tail(self):
        def first(t):
            stream = iter([(t, "left"), (1.001, "right")])
            return list(_matches(stream, [1.0], "causal", 0.05, "view", {}))

        self.assertEqual(first(0.950), [(0.950, "left")])
        with self.assertRaisesRegex(ValueError, "no causal sample"):
            first(0.949)
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            list(_matches(iter([(0, 1), (2, 2), (1, 3)]), [0], "causal", 1, "view", {}))

    def test_refuses_broken_symlink_and_aliased_report(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            src = root / "data"
            src.mkdir()
            link = root / "link"
            link.symlink_to(root / "missing")
            with self.assertRaises(FileExistsError):
                convert(src, link, to="hdf5")
            for report in [root / "output.json", src / "report.json", link]:
                args = ["convert", str(src), "--to", "hdf5", "--output", str(root / "output.json")]
                with patch("robodatakit.conversion.convert") as write, redirect_stderr(StringIO()):
                    self.assertEqual(main([*args, "--report", str(report)]), 2)
                    write.assert_not_called()
            self.assertTrue(link.is_symlink())
