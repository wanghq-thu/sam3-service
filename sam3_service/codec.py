from io import BytesIO

import numpy as np
from PIL import Image

from . import api_pb2 as pb

LIMIT = 16 * 1024 * 1024
OPTIONS = (
    ("grpc.max_send_message_length", LIMIT),
    ("grpc.max_receive_message_length", LIMIT),
)


def png(image):
    buf = BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


def mask_png(mask):
    a = np.asarray(mask)
    if a.ndim != 2:
        raise ValueError("mask must be H x W")
    return png(Image.fromarray((a != 0).astype("uint8") * 255))


def decode(data, mask=False):
    try:
        with Image.open(
            BytesIO(data), formats=["PNG"] if mask else ["JPEG", "PNG"]
        ) as im:
            if im.width * im.height > 4096 * 2160 or max(im.size) > 8192:
                raise ValueError("image too large")
            if mask and im.mode not in ("1", "L"):
                raise ValueError("mask must be grayscale PNG")
            return im.convert("L" if mask else "RGB")
    except (OSError, Image.DecompressionBombError, SyntaxError) as e:
        raise ValueError("invalid image") from e


def instance(i, mask, score):
    im = Image.fromarray(np.asarray(mask, dtype=bool).astype("uint8") * 255)
    box = im.getbbox()
    obj = pb.Instance(object_id=i, mask_png=png(im), xyxy=box or [], visible=bool(box))
    if score is not None:
        obj.score = score
    return obj
