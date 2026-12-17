import argparse
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import grpc
import numpy as np

from . import api_pb2 as pb
from . import api_pb2_grpc as rpc
from .backend import DemoBackend, TransformersBackend
from .codec import LIMIT, OPTIONS, decode, instance


class Service(rpc.SAM3ServiceServicer):
    def __init__(self, backend, max_frames):
        self.backend = backend
        self.lock = threading.Lock()
        self.slot = threading.BoundedSemaphore(1)
        self.max_frames = max_frames

    def result(self, ctx, fid, objects, start):
        res = pb.Result(frame_id=fid)
        for obj in objects:
            res.objects.append(instance(*obj))
            if res.ByteSize() > LIMIT - 32:
                ctx.abort(
                    grpc.StatusCode.RESOURCE_EXHAUSTED,
                    "result too large, reduce resolution",
                )
        res.processing_ms = (time.perf_counter() - start) * 1000
        return res

    def Detect(self, request, context):
        start = time.perf_counter()
        prompt = request.prompt.strip()
        threshold = request.threshold if request.HasField("threshold") else 0.5
        if not 0 <= threshold <= 1 or not 0 < len(prompt) <= 256:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT, "invalid prompt or threshold"
            )
        try:
            image = decode(request.frame.rgb)
        except ValueError as e:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
        with self.lock:
            objects = self.backend.detect(image, prompt, threshold)
        return self.result(context, request.frame.id, objects, start)

    def Track(self, request_iterator, context):
        if not self.slot.acquire(blocking=False):
            context.abort(
                grpc.StatusCode.RESOURCE_EXHAUSTED, "one active tracker per worker"
            )
        state = None
        last = -1
        size = None
        try:
            for idx, req in enumerate(request_iterator):
                start = time.perf_counter()
                if idx >= self.max_frames:
                    context.abort(
                        grpc.StatusCode.RESOURCE_EXHAUSTED,
                        "frame limit, start a new stream",
                    )
                try:
                    if req.frame.id <= last:
                        raise ValueError("frame ids must increase")
                    if (idx == 0) != bool(req.seeds) or len(req.seeds) > 4:
                        raise ValueError("send 1-4 seed masks on first frame only")
                    image = decode(req.frame.rgb)
                    if size is not None and size != image.size:
                        raise ValueError("frame size changed")
                    size = image.size
                    seeds = {}
                    for seed in req.seeds:
                        mask = decode(seed.mask_png, mask=True)
                        if not seed.object_id or seed.object_id in seeds:
                            raise ValueError("seed IDs must be unique and positive")
                        if mask.size != size or not mask.getbbox():
                            raise ValueError("empty or mismatched seed mask")
                        seeds[seed.object_id] = np.asarray(mask) > 0
                except ValueError as e:
                    context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
                with self.lock:
                    state, objects = self.backend.step(state, image, seeds)
                last = req.frame.id
                yield self.result(context, last, objects, start)
            if last < 0:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, "empty stream")
        finally:
            state = None
            self.slot.release()


def make_server(backend, port=0, max_frames=64):
    server = grpc.server(
        ThreadPoolExecutor(max_workers=4), options=OPTIONS, maximum_concurrent_rpcs=4
    )
    rpc.add_SAM3ServiceServicer_to_server(Service(backend, max_frames), server)
    actual = server.add_insecure_port(f"127.0.0.1:{port}")
    return server, actual


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true")
    group.add_argument("--model-dir")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--port", type=int, default=50051)
    parser.add_argument("--max-frames", type=int, default=64)
    args = parser.parse_args()
    if not 1 <= args.max_frames <= 512 or not 1 <= args.port <= 65535:
        parser.error("invalid frame limit (1-512) or port")
    logging.basicConfig(level=logging.INFO)
    backend = (
        DemoBackend() if args.demo else TransformersBackend(args.model_dir, args.device)
    )
    server, port = make_server(backend, args.port, args.max_frames)
    server.start()
    print(f"{type(backend).__name__} listening on 127.0.0.1:{port}", flush=True)
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        server.stop(1).wait(3)


if __name__ == "__main__":
    main()
