import io

import cv2
import numpy as np
from PIL import Image


class InvalidImage(ValueError):
    pass


def decode_image(raw):
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.format not in ("JPEG", "PNG") or image.width * image.height > 16000000:
                raise InvalidImage("Unsupported image")
            rgb = np.asarray(image.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except (OSError, ValueError, Image.DecompressionBombError, cv2.error) as exc:
        raise InvalidImage("Unable to read image") from exc


def preprocess(gray, size):
    rows = np.where(gray.mean(axis=1) < 240)[0]
    cols = np.where(gray.mean(axis=0) < 240)[0]
    if len(rows) >= 50 and len(cols) >= 50:
        crop = gray[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]
        if crop.size >= .6 * gray.size:
            gray = crop
    gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    gray = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(gray)
    return np.repeat(gray[..., None], 3, axis=-1)


def soften_periphery(image):
    """Create a sensitivity-test view while preserving the central chest.

    This geometric border test is not a lung segmentation mask.
    """
    h, w = image.shape[:2]
    y, x = np.ogrid[:h, :w]
    distance = np.minimum(np.minimum(x / max(w - 1, 1), (w - 1 - x) / max(w - 1, 1)),
                          np.minimum(y / max(h - 1, 1), (h - 1 - y) / max(h - 1, 1)))
    weight = np.clip(1 - distance / 0.08, 0, 1)[..., None] * 0.6
    return np.rint(image * (1 - weight) + 127 * weight).astype(np.uint8)
