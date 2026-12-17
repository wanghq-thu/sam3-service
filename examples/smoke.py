"""Localhost end-to-end check. Use --image and --prompt with a real server."""

import argparse

from PIL import Image, ImageChops, ImageDraw

from sam3_service import SAM3Client


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image")
    p.add_argument("--prompt", default="white rectangle")
    p.add_argument("--address", default="127.0.0.1:50051")
    args = p.parse_args()
    if args.image:
        im = Image.open(args.image).convert("RGB")
    else:
        im = Image.new("RGB", (320, 240))
        ImageDraw.Draw(im).rectangle((80, 40, 139, 199), fill="white")
    with SAM3Client(args.address) as c:
        det = c.detect(im, args.prompt, frame_id=20, timeout=90)
        print("detect", len(det.objects), "objects", round(det.processing_ms), "ms")
        if not det.objects:
            raise RuntimeError("no targets detected, check the image and prompt")
        target = max(det.objects, key=lambda o: o.score)
        print("seed", target.object_id, target.box)
        frames = ((20 + i, ImageChops.offset(im, 3 * i, 0)) for i in range(4))
        seen = []
        for result in c.track(frames, {target.object_id: target.mask}):
            obj = result.objects[0]
            print(
                "track",
                result.frame_id,
                obj.object_id,
                obj.box,
                obj.visible,
                round(result.processing_ms),
                "ms",
                flush=True,
            )
            assert obj.visible and obj.object_id == target.object_id
            assert obj.mask.shape == (im.height, im.width)
            seen.append(result.frame_id)
        assert seen == [20, 21, 22, 23]


if __name__ == "__main__":
    main()
