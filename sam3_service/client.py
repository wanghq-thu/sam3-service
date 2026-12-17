from dataclasses import dataclass

import grpc
import numpy as np
from PIL import Image

from . import api_pb2 as pb
from . import api_pb2_grpc as rpc
from .codec import OPTIONS, decode, mask_png, png


@dataclass
class Object:
    object_id: int
    mask: np.ndarray
    box: tuple
    score: float | None
    visible: bool


@dataclass
class Result:
    frame_id: int
    objects: list[Object]
    processing_ms: float


def _frame(fid, img):
    if isinstance(img, bytes):
        return pb.Frame(id=fid, rgb=img)
    if isinstance(img, np.ndarray):
        if img.dtype != np.uint8 or img.ndim != 3 or img.shape[-1] != 3:
            raise ValueError("expected H x W x 3 uint8 RGB")
        img = Image.fromarray(img)
    return pb.Frame(id=fid, rgb=png(img.convert("RGB")))


def _result(res):
    return Result(
        res.frame_id,
        [
            Object(
                o.object_id,
                np.asarray(decode(o.mask_png, True)) > 0,
                tuple(o.xyxy),
                o.score if o.HasField("score") else None,
                o.visible,
            )
            for o in res.objects
        ],
        res.processing_ms,
    )


class SAM3Client:
    def __init__(self, address="127.0.0.1:50051"):
        self.channel = grpc.insecure_channel(address, options=OPTIONS)
        self.stub = rpc.SAM3ServiceStub(self.channel)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.channel.close()

    def detect(self, image, prompt, threshold=0.5, frame_id=0, timeout=30):
        return _result(
            self.stub.Detect(
                pb.DetectRequest(
                    frame=_frame(frame_id, image), prompt=prompt, threshold=threshold
                ),
                timeout=timeout,
            )
        )

    def track(self, frames, seeds, timeout=120):
        """frames yields (frame_id, RGB), beginning with the seed image. Deadline covers the whole stream."""

        def requests():
            for i, (fid, rgb) in enumerate(frames):
                req = pb.TrackRequest(frame=_frame(fid, rgb))
                if i == 0:
                    for k, v in seeds.items():
                        req.seeds.add(object_id=k, mask_png=mask_png(v))
                yield req

        call = self.stub.Track(requests(), timeout=timeout)
        try:
            for reply in call:
                yield _result(reply)
        finally:
            call.cancel()
