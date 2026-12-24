import unittest
import tensorflow as tf
from io import BytesIO

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

from lab.images import MAX_BYTES, batch, decode, sample, variants
from lab.model import MODEL, analyze, decision, load, overlay


def png(img):
    buf = BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


class InputTests(unittest.TestCase):
    def test_invalid(self):
        for data in (b"broken", bytes(MAX_BYTES + 1), png(Image.new("L", (4001, 3000)))):
            with self.assertRaises(ValueError):
                decode(data)

    def test_transparency(self):
        img = decode(png(Image.new("RGBA", (10, 12))))
        self.assertEqual(img.getpixel((0, 0)), (255, 255, 255))

    def test_grayscale(self):
        x = batch([decode(png(Image.new("L", (20, 22), 128)))])
        self.assertEqual(x.shape, (1, 250, 250, 3))
        self.assertEqual(x.dtype, np.float32)
        np.testing.assert_allclose(x, 128 / 255)

    def test_threshold(self):
        self.assertEqual(decision(.5, .5), "Kadın")
        self.assertEqual(decision(.51, .5), "Erkek")
        with self.assertRaises(ValueError):
            decision(float("nan"), .5)

    def test_empty_map(self):
        img = sample()
        np.testing.assert_array_equal(overlay(img, np.zeros((10, 10))), img)


class IntegrationTests(unittest.TestCase):
    def test_real_model(self):
        probe = load()
        img = sample().resize((320, 360))
        original = np.asarray(img.resize((250, 250)), dtype="float32")[None] / 255
        baseline = tf.keras.models.load_model(MODEL, compile=False)
        expected = float(baseline(original, training=False).numpy()[0, 0])
        scores, cam = analyze(probe, variants(decode(png(img))))
        self.assertAlmostEqual(expected, scores["original"], delta=1e-5)
        self.assertEqual(len(scores), 4)
        self.assertEqual(cam.shape, (11, 11))
        self.assertTrue(np.all((cam >= -1) & (cam <= 1)))

    def test_streamlit(self):
        app = AppTest.from_file("app.py", default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(len(app.metric), 5)
        app.slider[0].set_value(1.0).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "Kadın")


if __name__ == "__main__":
    unittest.main()
