"""Regenerate the README experiment with python -m lab.preview."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from lab.images import sample, variants
from lab.model import analyze, load, overlay


def main():
    images = variants(sample())
    probe = load()
    scores, cam = analyze(probe, images)
    print(probe.count_params(), scores, cam.shape, cam.max())
    board = Image.new("RGB", (1320, 496), "#0c202c")
    draw = ImageDraw.Draw(board)

    def label(x, y, text, size, color="#f2f8f6"):
        draw.text((x, y), text, fill=color, font=ImageFont.load_default(size=size))

    label(40, 28, "IMAGE  /  GENDER CLASSIFIER                                      CNN    +    GRAD-CAM", 18, "#71d8c3")
    label(38, 64, "What happens when there is no person?", 40)
    names = ["Original", "Mirror", "Grayscale", "Blur", "Signed Grad-CAM"]
    tiles = [*images.values(), overlay(images["original"], cam)]
    values = [f"s = {v:.5f}" for v in scores.values()] + ["11 x 11 feature grid"]
    for i, (name, tile, value) in enumerate(zip(names, tiles, values, strict=True)):
        x = 40 + i * 252
        board.paste(tile.resize((232, 232)), (x, 142))
        label(x, 390, name, 26)
        label(x, 430, value, 21, "#71d8c3")
    board.save(Path(__file__).resolve().parents[1] / "docs" / "experiment.png")


if __name__ == "__main__":
    main()
