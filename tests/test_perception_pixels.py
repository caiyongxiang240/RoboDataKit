"""Check that only training labels and the supplied RGB image affect pixel detections."""

import json
import unittest

import numpy as np

from robodatakit.perception_pixels import PixelDetector, fit_pixels


def image(color=(65, 89, 210), *, center=80, radius=11):
    pixels = np.zeros((120, 160, 3), dtype=np.uint8)
    pixels[20:90, center - radius : center + radius + 1] = color
    return pixels


def label(distance=2.06):
    return dict(box=[68.5, 19.5, 91.5, 89.5], range_m=distance)


class PixelTests(unittest.TestCase):
    def test_train_and_reload_color_classifier(self):
        blue = image()
        red = image((243, 30, 70))
        examples = [(blue, [label()]), (red, [])]
        model = fit_pixels(iter(examples))
        self.assertEqual(model(red), [])
        self.assertEqual(model(np.zeros_like(blue)), [])
        self.assertEqual(model(blue), model(image((67, 87, 211))))
        self.assertEqual(fit_pixels([(red, [label()])])(blue), [])
        record = model.to_dict()
        restored = PixelDetector.from_dict(json.loads(json.dumps(record)))
        self.assertEqual(restored(blue), model(blue))
        self.assertEqual(restored.to_dict(), record)
        record["colors"].clear()
        self.assertTrue(restored(blue))

    def test_width_median_and_inverse_range(self):
        pixels = image()
        model = fit_pixels((pixels, [label(d)]) for d in (2.06, 2.06, 70))
        (detection,) = model(pixels)
        self.assertEqual(detection["box"], label()["box"])
        self.assertAlmostEqual(detection["range_m"], 2.06)
        self.assertAlmostEqual(model(image(radius=21))[0]["range_m"], 1.06)
        self.assertEqual(detection["score"], 1.0)
        self.assertLess(model(image(radius=5))[0]["score"], 0.5)
        self.assertEqual(model(image(radius=1)), [])

    def test_off_axis_projection_and_clipped_width(self):
        # Only the full horizontal extent can estimate physical width.
        clipped = dict(box=[0, 19.5, 15, 89.5], range_m=20)
        model = fit_pixels([(image(), [label()]), (image(center=7, radius=7), [clipped])])
        expected = 0.06 + 2.0 * (1 + (55 / 110) ** 2)
        for center in (25, 135):
            self.assertAlmostEqual(model(image(center=center))[0]["range_m"], expected)
        self.assertAlmostEqual(model(image())[0]["range_m"], 2.06)

    def test_reject_invalid_data_and_records(self):
        frame = image()
        for examples in (
            [],
            [(frame, [])],
            [(frame, [label(), label()])],
            [(frame, [dict(label(), box=[-1, 0, 8, 10])])],
            [(frame, [label(float("nan"))])],
            [(frame, [label(0)])],
            [(frame, [dict(label(), box=[0, 1, 160, 90])])],
        ):
            with self.assertRaises(ValueError):
                fit_pixels(examples)
        model = fit_pixels([(frame, [label()])])
        for bad in (frame[:, :, 0], frame.astype(float), np.zeros((120, 159, 3), dtype=np.uint8)):
            with self.assertRaises(ValueError):
                model(bad)
        for change in (
            dict(colors=[-1]),
            dict(colors=[4096]),
            dict(fx=0),
            dict(extra=1),
            dict(width_m=False),
        ):
            with self.assertRaises(ValueError):
                PixelDetector.from_dict(dict(model.to_dict(), **change))
