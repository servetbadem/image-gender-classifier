"""Image boundary shared by the UI and tests."""
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

SIZE = (250, 250)
MAX_BYTES = 8 * 1024**2
MAX_PIXELS = 12_000_000


def decode(data: bytes) -> Image.Image:
    if len(data) > MAX_BYTES:
        raise ValueError("Dosya 8 MiB sınırını aşıyor.")
    try:
        with Image.open(BytesIO(data), formats=("PNG", "JPEG")) as src:
            if src.width * src.height > MAX_PIXELS:
                raise ValueError("Görüntü en fazla 12 megapiksel olabilir.")
            if getattr(src, "is_animated", False):
                raise ValueError("Tek kareli bir görüntü seçin.")
            oriented = ImageOps.exif_transpose(src).convert("RGBA")
            canvas = Image.new("RGBA", oriented.size, "white")
            canvas.alpha_composite(oriented)
            return canvas.convert("RGB").resize(SIZE)
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("Geçerli bir PNG veya JPEG seçin.") from exc


def sample() -> Image.Image:
    """A deliberately out-of-domain control with no human subject."""
    img = Image.new("RGB", SIZE, "#172c40")
    pen = ImageDraw.Draw(img)
    pen.ellipse((90, 28, 218, 156), fill="#ffb478")
    pen.polygon([(0, 198), (78, 86), (210, 250), (0, 250)], fill="#55c9b3")
    pen.polygon([(54, 250), (191, 127), (250, 195), (250, 250)], fill="#347888")
    return img


def variants(img: Image.Image) -> dict[str, Image.Image]:
    return {
        "original": img,
        "mirror": ImageOps.mirror(img),
        "grayscale": ImageOps.grayscale(img).convert("RGB"),
        "blur": img.filter(ImageFilter.GaussianBlur(3)),
    }


def batch(images) -> np.ndarray:
    return np.stack([np.asarray(im, dtype=np.float32) for im in images]) / 255.0
