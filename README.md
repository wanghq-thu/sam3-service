# sam3-service

**Find objects by text, then track the masks you choose.** Run SAM 3 on a GPU server and stream frames from a lightweight Python client over gRPC. The client needs no PyTorch installation.

[中文说明](docs/guide.zh-CN.md) · [Python client](#python-client) · [GPU setup](#run-real-inference-on-the-gpu-host) · [Protocol](sam3_service/api.proto)

![SAM 3 segments book spines and tracks three selected books as the camera moves](docs/assets/preview.gif)

**Try the interactive replay** — After cloning or extracting the repository, open [docs/index.html](docs/index.html) in a browser with H.264 support. Drag the divider, toggle a mask or step through a frame at a time. No server or GPU is needed for playback.

The prompt `book spine` returned 21 instances. We seeded one stream with the 5th, 10th and 15th masks from the left. The GIF shows an excerpt. The full 295-frame replay includes the point where the spines go out of view. All three masks are empty from frame 212 onward (zero-based).

The video plays at 30 fps. On one RTX 4090, this run took 671 ms for detection and a median of 437 ms per tracking frame for all three objects combined. These are server processing times for this clip.

## How it works

```mermaid
flowchart LR
    I[RGB + text] --> D[Detect / Sam3Model] --> M[Instance masks]
    M --> A[Client selects target]
    A --> S[First RGB + target mask]
    S --> T[Track / Sam3TrackerVideoModel]
    F[Later RGB frames] --> T
    T --> R[Frame ID + masks + boxes]
```

## Try the transport on CPU

Use Python 3.10 or newer. Run from the checkout.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
sam3-serve --demo
```

In another terminal, run `.venv/bin/python examples/smoke.py`. The demo detects bright pixels and repeats seed masks. It checks serialization and stream handling only.

## Run real inference on the GPU host

Use Python 3.12 and a suitable GPU build of PyTorch. This prototype was tested on a single RTX 4090 with PyTorch 2.10.0+cu128, torchvision 0.25.0+cu128, Transformers 5.23.0 and grpcio 1.80.0. Install a compatible PyTorch build first, then install the GPU extra in an isolated environment. In an existing environment with the same dependencies, use `python -m pip install -e . --no-deps` and check imports.

1. Obtain access to [facebook/sam3](https://huggingface.co/facebook/sam3) under the [SAM license](https://github.com/facebookresearch/sam3/blob/main/LICENSE). Provide a local Transformers snapshot including model.safetensors, configuration, processor and tokenizer files. No weights or access tokens are bundled.
2. Run the server with local weights. It binds only to 127.0.0.1 and does not implement authentication. Use an SSH tunnel for remote clients. Do not expose the port publicly.

```bash
python -m pip install -e '.[gpu]'
export SAM3_DIR=/absolute/path/to/sam3
CUDA_VISIBLE_DEVICES=0 sam3-serve --model-dir "$SAM3_DIR"
```

3. From a client shell with the base package installed, use an image you have permission to process.

```bash
python examples/smoke.py --image /path/to/photo.jpg --prompt "book spine"
```

The smoke test selects the highest scoring detection and translates the input image for four frames. A real application should select an instance by user click, OCR or another application-specific criterion.

## Python client

```python
from pathlib import Path
from PIL import Image
from sam3_service import SAM3Client

paths = sorted(Path("data/frames").glob("*.png"))[:64]
if not paths:
    raise SystemExit("Provide a sequence of zero-padded frame filenames")
first = Image.open(paths[0]).convert("RGB")
with SAM3Client() as client:
    found = client.detect(first, "book spine", frame_id=0)
    if not found.objects:
        raise SystemExit("No candidate")
    selected = max(found.objects, key=lambda item: item.score)
    frames = ((i, p.read_bytes()) for i, p in enumerate(paths))
    for result in client.track(frames, {selected.object_id: selected.mask}):
        obj = result.objects[0]
        print(result.frame_id, obj.object_id, obj.visible, obj.box)
```

## Replay a video

With the server running, install OpenCV on the video client if missing. From the checkout, run

```bash
PYTHONPATH=. python examples/track_video.py data/books.mp4 --rank 1 --limit 64 --output outputs/trial-01
```

Use a fresh output directory. The example detects book spines once and tracks the selected instance. Change `--prompt` for other objects. The rank is one-based, ordered by the horizontal center of each bounding box. The first frame counts toward both the client limit and the server's `--max-frames`. For a longer clip, increase both limits with memory monitoring.

`overlay.mp4` plays at the source frame rate. `timings.csv` includes mask area, bounding box and timings per frame. RPC time starts after JPEG encoding and ends after response decoding. Replay throughput also includes local video I/O and drawing. Neither a stable ID nor a nonempty mask proves that the same object was tracked correctly.

## Protocol and limitations

- [sam3.v1](sam3_service/api.proto) defines Detect (unary) and Track (bidirectional streaming). The client accepts RGB uint8 arrays, PIL images, or JPEG/PNG bytes. Apply EXIF rotation first if needed. Returned masks are boolean arrays at original resolution. Boxes are half-open XYXY. Empty masks have empty boxes.
- Track starts with the exact seed frame and 1–4 original-size binary masks. IDs are positive and unique within a stream. Subsequent frames must have the same resolution and increasing frame IDs. Start a fresh stream after a disconnect or target change. Reuse the most recent **verified** image-mask pair when starting a new segment.
- Detection IDs are local to one response. A tracking score, when available, comes from the presence logit. A nonempty mask does not establish object identity. Recheck identity after occlusion. Depth alignment, OCR, re-identification and robot control remain client responsibilities.
- Loopback transport limits messages to 16 MiB. One tracking stream per worker. GPU calls are serialized. Default 64 frames per stream including the seed, with a 120 s SDK deadline for the whole stream. Limit history before running long sequences. The configurable maximum is 512 frames, subject to host memory. Longer sessions need profiling and bounded history management.
- `processing_ms` measures server processing including waiting for the model lock, decoding and mask encoding. It excludes client encoding and network transit.
- The generated Python stubs are included. Rebuild with the dev extra in a separate environment after editing the proto. The test workflow verifies the generated diff.
- This is an independent research prototype. Choose a license for your own code before inviting reuse. The SAM materials remain subject to their own terms.

References: [SAM 3 image segmentation](https://huggingface.co/docs/transformers/model_doc/sam3), [SAM 3 streaming tracker](https://huggingface.co/docs/transformers/model_doc/sam3_tracker_video), [gRPC Python](https://grpc.io/docs/languages/python/basics/).
