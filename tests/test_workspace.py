"""Physical coordinate, DH convention and fixed-grid occupancy checks."""

from copy import deepcopy
import json
from math import pi
import unittest

import numpy as np

from robodatakit.workspace import positions, workspace_summary


XYZ = dict(
    source="xyz",
    columns=[2, 1, 0],
    scale=0.001,
    frame="robot_base",
    lower=[0, 0, 0],
    upper=[1, 1, 1],
    bins=[2, 2, 2],
)


def pose(ep, points):
    return dict(episode=ep, q=np.asarray(points))


class Workspace(unittest.TestCase):
    def test_explicit_metre_scale_and_axis_order(self):
        q = np.array([[0, 200, 400, 80], [700, 100, 0, 0]])
        result = positions(q, XYZ)
        np.testing.assert_allclose(result, [[0.4, 0.2, 0], [0, 0.1, 0.7]])
        np.testing.assert_array_equal(q[0], [0, 200, 400, 80])

    def test_standard_dh_revolute_chain_in_degrees_and_tool_offset(self):
        shoulder = dict(axis=2, scale=pi / 180, offset=pi / 2, a=1.0, d=0.1, alpha=0.0)
        elbow = dict(axis=0, scale=-pi / 180, offset=0.0, a=0.4, d=0.2, alpha=0.0)
        config = dict(source="dh", links=[shoulder, elbow], tool=[0.1, 0.0, 0.3])
        xyz = positions([[0, 50, -90], [90, 99, 0], [0, 0, 90]], config)
        np.testing.assert_allclose(xyz, [[1.5, 0, 0.6], [0.5, 1.0, 0.6], [-1.5, 0, 0.6]], atol=1e-14)
        shoulder.update(alpha=pi / 2, offset=0.0)
        np.testing.assert_allclose(positions([[-90, 0, 0]], config), [[1.0, -0.5, 0.6]], atol=1e-14)

    def test_union_exterior_and_upper_boundary(self):
        eps = [
            pose(2, [[0, 0, 0], [1000, 1000, 1000], [-0.01, 1000, 1000]]),
            pose(9, [[0, 0, 0], [0, 0, 500], [0, 0, 1000.01]]),
        ]
        result = workspace_summary(eps, XYZ)
        self.assertEqual(result["voxels"], [[0, 0, 0, 2], [1, 0, 0, 1], [1, 1, 1, 1]])
        self.assertEqual(result["eligible"], 8)
        self.assertEqual(result["coverage"], 3 / 8)
        self.assertEqual(result["outside"], 2)
        self.assertEqual([ep["coverage"] for ep in result["by_episode"]], [0.25, 0.25])
        json.dumps(result, allow_nan=False)

    def test_reachable_mask_and_sampled_preview(self):
        q = np.zeros((201, 3))
        q[1] = 1000  # a one-frame occurrence, independent of display sampling
        q[2] = [0, 0, 600]
        q[3] = [0, -100, 0]
        cfg = dict(XYZ, mask=[[1, 1, 1], [0, 0, 0], [0, 1, 0]])
        before = deepcopy(cfg)
        result = workspace_summary([pose(0, q)], cfg)
        self.assertEqual(cfg, before)
        self.assertEqual(result["voxels"], [[0, 0, 0, 198], [1, 1, 1, 1]])
        self.assertEqual(result["inside"], 199)
        self.assertEqual(result["outside"], 1)
        self.assertEqual(result["outside_mask"], 1)
        self.assertEqual(result["coverage"], 2 / 3)
        self.assertEqual(len(result["by_episode"][0]["path"]), 80)

    def test_unavailable_distinct_from_no_occupancy(self):
        episodes = [pose(0, [[0, 0, -1]])]
        self.assertFalse(workspace_summary(episodes)["available"])
        self.assertFalse(workspace_summary([], XYZ)["available"])
        measured = workspace_summary(episodes, XYZ)
        self.assertTrue(measured["available"])
        self.assertEqual(measured["coverage"], 0)
        self.assertEqual(measured["outside"], 1)
        self.assertEqual(measured["voxels"], [])

    def test_malformed_configuration_or_data_is_rejected(self):
        for patch in [
            dict(bins=[1, 0, 2]),
            dict(bins=[True, 2, 2]),
            dict(scale=0),
            dict(scale=1.0, offset=0.0),
            dict(frame=" "),
            dict(columns=[0, 1, 1]),
            dict(columns=[0, 1, 3]),
            dict(upper=[1, 0, 3]),
            dict(lower=[0, 0, float("nan")]),
            dict(mask=[]),
            dict(mask=[[0, 1, 2]]),
            dict(mask=[[0, 1, 0]] * 2),
            dict(source="dh", links=[dict(axis=1)]),
        ]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                workspace_summary([pose(0, [[0, 0, 0]])], dict(XYZ, **patch))
        for q in [[1, 2, 3], [[0, 0, float("inf")]], [["1", "2", "3"]], np.empty((0, 3))]:
            with self.subTest(q=q), self.assertRaises(ValueError):
                workspace_summary([pose(0, q)], XYZ)
        for link in [
            dict(axis=0, a=1.0, alpha=0.0, d=0.0),
            dict(axis=0, a=1.0, alpha=0.0, d=0.0, offset=0.0, scale=0.0),
        ]:
            with self.assertRaises(ValueError):
                positions([[0]], dict(source="dh", links=[link]))
