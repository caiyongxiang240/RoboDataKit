"""Check the actual frame IDs chosen under visual, motion and timing changes."""

from base64 import b64encode
from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if not find_spec("PIL"):
    raise unittest.SkipTest("Keyframe tests require Pillow")

from PIL import Image

from robodatakit.keyframes import select_keyframes


def _image(value):
    with BytesIO() as stream:
        Image.new("RGB", (48, 36), (value,) * 3).save(stream, format="JPEG")
        return b64encode(stream.getvalue()).decode("ascii")


def _stationary(n):
    return {
        "frames": list(range(n)),
        "times": list(range(n)),
        "q": [[0, 5] for _ in range(n)],
        "u": [[0] for _ in range(n)],
        "cameras": [
            dict(key=key, pts=list(range(n)), images=[_image(255)] * n) for key in ("side", "top")
        ],
    }


class KeyframeTests(unittest.TestCase):
    def test_peak_in_one_view_and_one_small_action_channel(self):
        data = _stationary(21)
        data["cameras"][1]["images"][4] = _image(0)
        data["u"][16:] = [[0.001]] * 5
        result = select_keyframes(data, 5)
        # Both edges of the flash score equally. Keep the earlier one, then the gripper.
        self.assertEqual([k["frame"] for k in result], [0, 4, 10, 16, 20])
        self.assertEqual([k["reason"] for k in result], ["start", "change", "coverage", "change", "end"])
        self.assertEqual((result[1]["visual"], result[1]["motion"]), (1.0, 0.0))
        self.assertEqual((result[3]["visual"], result[3]["motion"]), (0.0, 1.0))
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        data["cameras"].reverse()
        self.assertEqual(select_keyframes(data, 5), result)

    def test_stationary_coverage_uses_elapsed_time(self):
        data = _stationary(17)
        result = select_keyframes(data, 5)
        self.assertEqual([k["frame"] for k in result], [0, 4, 8, 12, 16])
        self.assertTrue(all(k["visual"] == k["motion"] == 0.0 for k in result))
        data = _stationary(5)
        data["times"] = [0, 0.1, 0.2, 0.5, 1]
        pick = select_keyframes(data, 3)[1]
        self.assertEqual((pick["frame"], pick["time"], pick["reason"]), (3, 0.5, "coverage"))

    def test_endpoints_short_clips_and_budget(self):
        for n in range(1, 6):
            data = _stationary(n)
            del data["u"]
            self.assertEqual([k["frame"] for k in select_keyframes(data)], list(range(n)))
        self.assertEqual([k["frame"] for k in select_keyframes(data, 2)], [0, 4])
        for bad in (True, 0, 1, 2.5):
            with self.subTest(budget=bad), self.assertRaises(ValueError):
                select_keyframes(data, bad)

    def test_incomplete_inputs_are_not_hidden_by_sampling(self):
        for change in (
            lambda d: d.update(missing_rows=1),
            lambda d: d["frames"].pop(1),
            lambda d: d["times"].__setitem__(1, 0),
            lambda d: d["q"].__setitem__(1, None),
            lambda d: d["u"].__setitem__(1, [float("nan")]),
            lambda d: d["cameras"].clear(),
            lambda d: d["cameras"][1]["pts"].__setitem__(1, 0),
            lambda d: d["cameras"][1]["images"].__setitem__(1, None),
        ):
            data = _stationary(4)
            change(data)
            with self.subTest(change=change), self.assertRaises(ValueError):
                select_keyframes(data, 2)

    @unittest.skipUnless(find_spec("av"), "Requires PyAV")
    def test_replay_preserves_source_frame_and_time(self):
        from examples.make_replay_demo import make_replay_demo
        from robodatakit.replay import build_replay

        with TemporaryDirectory() as root:
            make_replay_demo(Path(root))
            data = build_replay(root, 1, review_config={})
            picks = select_keyframes(data)
            self.assertEqual(len(picks), 8)
            for pick in picks:
                self.assertEqual(pick["time"], data["times"][pick["frame"]])
                for field in ("motion", "visual"):
                    self.assertTrue(0 <= pick[field] <= 1)
