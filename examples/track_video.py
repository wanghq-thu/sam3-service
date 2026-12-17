"""Replay a short video against a running SAM 3 server. Requires opencv-python."""

import argparse
import csv
import queue
import time
from pathlib import Path

import cv2
import numpy as np

from sam3_service import SAM3Client


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument("--address", default="127.0.0.1:50051")
    parser.add_argument("--prompt", default="book spine")
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--rank",
        type=int,
        default=1,
        help="1-based target rank from left to right by box center",
    )
    args = parser.parse_args()
    if not 1 <= args.limit <= 512 or args.rank < 1:
        parser.error("Use a positive target rank and 1 to 512 frames.")
    cap = cv2.VideoCapture(args.video)
    ok, first = cap.read()
    if not ok:
        raise SystemExit("Could not read the video.")
    args.output.mkdir(parents=True, exist_ok=False)
    h, w = first.shape[:2]
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    writer = cv2.VideoWriter(
        str(args.output / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
    )
    if not writer.isOpened():
        raise SystemExit("Could not open the mp4v video writer.")
    try:
        with (
            SAM3Client(args.address) as client,
            (args.output / "timings.csv").open("w", newline="") as report,
        ):
            run(client, cap, first, writer, csv.writer(report), args)
    finally:
        cap.release()
        writer.release()


def run(client, cap, first, writer, report, args):
    def jpeg(frame):
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        return encoded.tobytes()

    encoded = jpeg(first)
    detections = client.detect(encoded, args.prompt, frame_id=0, timeout=90)
    targets = sorted(
        (o for o in detections.objects if o.visible), key=lambda o: o.box[0] + o.box[2]
    )
    if len(targets) < args.rank:
        raise SystemExit(f"Only {len(targets)} visible detections")
    target = targets[args.rank - 1]
    print(
        "detections",
        len(targets),
        "detect_ms",
        round(detections.processing_ms, 1),
        "seed",
        target.object_id,
        target.box,
        flush=True,
    )
    # Feed a single frame at a time. The producer and gRPC reader run on separate threads.
    pending = queue.SimpleQueue()
    report.writerow(
        [
            "frame_id",
            "object_id",
            "visible",
            "pixels",
            "presence",
            "server_ms",
            "rpc_ms",
            "left",
            "top",
            "right",
            "bottom",
        ]
    )
    stream = client.track(
        iter(pending.get, None),
        {target.object_id: target.mask},
        timeout=max(120, args.limit * 3),
    )
    frame = first
    visible = 0
    timings = []
    start = time.perf_counter()
    try:
        for i in range(args.limit):
            if i:
                ok, frame = cap.read()
                if not ok:
                    break
                encoded = jpeg(frame)
            sent = time.perf_counter()
            pending.put((i, encoded))
            result = next(stream)
            wall = 1000 * (time.perf_counter() - sent)
            (obj,) = result.objects
            if (
                result.frame_id != i
                or obj.object_id != target.object_id
                or obj.mask.shape != frame.shape[:2]
            ):
                raise RuntimeError(
                    f"Unexpected frame, target ID or mask dimensions at {i}"
                )
            timings.append((result.processing_ms, wall))
            report.writerow(
                [
                    i,
                    obj.object_id,
                    int(obj.visible),
                    int(obj.mask.sum()),
                    obj.score,
                    round(result.processing_ms, 2),
                    round(wall, 2),
                    *(obj.box or [""] * 4),
                ]
            )
            if obj.visible:
                visible += 1
                frame[obj.mask] = (
                    frame[obj.mask] * 0.52 + np.array([55, 223, 121]) * 0.48
                )
                contours, _ = cv2.findContours(
                    obj.mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(frame, contours, -1, (60, 255, 140), 2)
            label = f"Frame {i}   ID {obj.object_id}   " + (
                "mask" if obj.visible else "empty"
            )
            for color, thickness in [((0, 0, 0), 5), ((255, 255, 255), 2)]:
                cv2.putText(
                    frame,
                    label,
                    (18, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    thickness,
                    cv2.LINE_AA,
                )
            writer.write(frame)
            if i % 50 == 0:
                print(
                    "frame",
                    i,
                    "box",
                    obj.box,
                    "server_ms",
                    round(result.processing_ms),
                    flush=True,
                )
        pending.put(None)
        if next(stream, None) is not None:
            raise RuntimeError("Unexpected extra result")
    finally:
        pending.put(None)
        stream.close()
    elapsed = time.perf_counter() - start
    print(
        "frames",
        len(timings),
        "nonempty",
        visible,
        "wall_s",
        round(elapsed, 2),
        "replay_fps",
        round(len(timings) / elapsed, 2),
    )
    print(
        "P50/P95 [server_ms, rpc_ms]", np.percentile(timings, [50, 95], axis=0).round(2)
    )


if __name__ == "__main__":
    main()
