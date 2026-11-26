"""Перевірка та підготовка зображень."""
import os
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image, ImageOps

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

UPLOAD_MAX_BYTES = int(float(os.getenv("UPLOAD_MAX_MB", "10")) * 1024 * 1024)
IMAGE_MAX_SIDE = int(os.getenv("IMAGE_MAX_SIDE", "1600"))
MAX_PIXELS = int(os.getenv("IMAGE_MAX_PIXELS", "24000000"))
MIN_SIDE = int(os.getenv("IMAGE_MIN_SIDE", "250"))


class ImageError(ValueError):
    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.status = status


@dataclass
class PreparedImage:
    data: bytes
    mime: str
    original: dict
    sent: dict


def prepare(content: bytes, max_side: int = IMAGE_MAX_SIDE) -> PreparedImage:
    if not content:
        raise ImageError("Файл порожній.", 422)
    if len(content) > UPLOAD_MAX_BYTES:
        raise ImageError("Файл перевищує обмеження розміру.", 413)
    try:
        with Image.open(BytesIO(content), formats=("PNG", "JPEG", "WEBP")) as probe:
            width, height = probe.size
            if width * height > MAX_PIXELS:
                raise ImageError("Зображення має забагато пікселів.", 413)
            if min(width, height) < MIN_SIDE:
                raise ImageError("Знімок надто малий. Зробіть фото більшої роздільності.", 422)
            if getattr(probe, "n_frames", 1) != 1:
                raise ImageError("Завантажте одне статичне зображення.", 415)
            probe.verify()
        with Image.open(BytesIO(content)) as source:
            photo = ImageOps.exif_transpose(source).convert("RGBA")
        photo.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", photo.size, "white")
        canvas.paste(photo, mask=photo.getchannel("A"))
        buffer = BytesIO()
        canvas.save(buffer, "PNG", optimize=True)
    except Image.DecompressionBombError as error:
        raise ImageError("Зображення має забагато пікселів.", 413) from error
    except (OSError, SyntaxError) as error:
        raise ImageError("Файл пошкоджено або він не є PNG, JPEG чи WebP.", 415) from error
    data = buffer.getvalue()
    return PreparedImage(data, "image/png",
        {"width": width, "height": height, "bytes": len(content)},
        {"width": canvas.width, "height": canvas.height, "bytes": len(data)})
