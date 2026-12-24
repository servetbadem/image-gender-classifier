"""Inference and a Grad-CAM probe for the bundled Sequential model."""
import hashlib
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from lab.images import SIZE, batch

MODEL = Path(__file__).resolve().parents[1] / "models" / "model.keras"
SHA256 = "05572bb7f6609453815a7f5f9d037f2089941c936a0d2b7369821e3e553b0430"


def decision(score: float, threshold: float) -> str:
    if not (0 <= score <= 1 and 0 <= threshold <= 1):
        raise ValueError("Skor ve eşik [0, 1] aralığında olmalı.")
    return "Erkek" if score > threshold else "Kadın"


def load():
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Model dosyası beklenen sürümle eşleşmiyor.")
    net = tf.keras.models.load_model(MODEL, compile=False)
    if net.input_shape != (None, *SIZE, 3) or net.output_shape != (None, 1):
        raise ValueError("Beklenmeyen model boyutu.")
    # Use the penultimate activation to recover logits without sigmoid saturation.
    inputs = tf.keras.Input(shape=(*SIZE, 3))
    x = inputs
    for layer in net.layers[:-1]:
        x = layer(x)
        if layer.name == "conv2d_4":
            features = x
    return tf.keras.Model(inputs, [features, x, net.layers[-1](x)])

def analyze(probe, images):
    x = tf.convert_to_tensor(batch(images.values()))
    with tf.GradientTape() as tape:
        tape.watch(x)
        maps, hidden, predictions = probe(x, training=False)
        kernel, bias = probe.get_layer("dense_1").weights
        logit = (hidden @ kernel + bias)[0, 0]
        target = tf.where(logit > 0, logit, -logit)
    gradients = tape.gradient(target, maps)[0]
    weights = tf.reduce_mean(gradients, axis=(0, 1))
    cam = tf.reduce_sum(maps[0] * weights, axis=-1)
    cam = tf.math.divide_no_nan(cam, tf.reduce_max(tf.abs(cam))).numpy()
    scores = predictions.numpy().ravel()
    if not (np.all((scores >= 0) & (scores <= 1)) and np.isfinite(cam).all()):
        raise ValueError("Model geçerli bir sonuç üretmedi.")
    return dict(zip(images, map(float, scores), strict=True)), cam


def overlay(img, cam):
    result = img
    for sign, color in [(1, "#ff612f"), (-1, "#6761ff")]:
        strength = np.maximum(sign * cam, 0)
        mask = Image.fromarray((strength * 180).astype("uint8")).resize(
            SIZE, Image.Resampling.BILINEAR
        )
        result = Image.composite(Image.new("RGB", SIZE, color), result, mask)
    return result
