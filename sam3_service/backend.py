"""Loaded once per service. Each stream receives an independent tracker state."""

import numpy as np


class TransformersBackend:
    def __init__(self, path, device):
        import torch
        from transformers import (
            Sam3Model,
            Sam3Processor,
            Sam3TrackerVideoModel,
            Sam3TrackerVideoProcessor,
        )

        self.torch = torch
        self.device = device
        self.dp = Sam3Processor.from_pretrained(path, local_files_only=True)
        self.tp = Sam3TrackerVideoProcessor.from_pretrained(path, local_files_only=True)
        self.detector = (
            Sam3Model.from_pretrained(path, local_files_only=True).to(device).eval()
        )
        self.tracker = (
            Sam3TrackerVideoModel.from_pretrained(path, local_files_only=True)
            .to(device)
            .eval()
        )

    def detect(self, image, prompt, threshold):
        with self.torch.inference_mode():
            inputs = self.dp(images=image, text=prompt, return_tensors="pt").to(
                self.device
            )
            output = self.detector(**inputs)
            result = self.dp.post_process_instance_segmentation(
                output,
                threshold=threshold,
                mask_threshold=0.5,
                target_sizes=inputs.original_sizes.tolist(),
            )[0]
            return [
                (i, m.bool().cpu().numpy(), s.item())
                for i, (m, s) in enumerate(
                    zip(result["masks"], result["scores"], strict=True), 1
                )
            ]

    def step(self, state, image, seeds):
        with self.torch.inference_mode():
            inputs = self.tp(images=image, return_tensors="pt").to(self.device)
            if state is None:
                session = self.tp.init_video_session(
                    inference_device=self.device,
                    processing_device="cpu",
                    video_storage_device="cpu",
                )
                ids = list(seeds)
                self.tp.add_inputs_to_inference_session(
                    inference_session=session,
                    frame_idx=0,
                    obj_ids=ids.copy(),  # Transformers clears the prompt ID list in place.
                    input_masks=list(seeds.values()),
                    original_size=inputs.original_sizes[0],
                )
                state = session, ids
            session, ids = state
            out = self.tracker(inference_session=session, frame=inputs.pixel_values[0])
            masks = (
                self.tp.post_process_masks(
                    [out.pred_masks],
                    original_sizes=inputs.original_sizes,
                    binarize=True,
                )[0]
                .reshape(len(ids), image.height, image.width)
                .cpu()
                .numpy()
            )
            scores = (
                [None] * len(ids)
                if out.object_score_logits is None
                else out.object_score_logits.float().sigmoid().reshape(-1).tolist()
            )
            return state, list(zip(ids, masks, scores, strict=True))


class DemoBackend:
    """Test double: bright pixels for detection, static masks for tracking."""

    def detect(self, image, prompt, threshold):
        mask = np.asarray(image.convert("L")) > 127
        return [(1, mask, 1.0)] if mask.any() else []

    def step(self, state, image, seeds):
        if state is None:
            state = seeds
        return state, [(i, m, None) for i, m in state.items()]
