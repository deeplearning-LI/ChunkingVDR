"""Axial page crops and frozen query and image encoding."""

import torch
from torch.nn import functional as F


QUERY_INSTRUCTION = "Find a document image that matches the given query."
DOCUMENT_INSTRUCTION = "Represent the user's input."


def axial_chunks(image, horizontal_levels=(2, 3, 4), vertical_levels=(2, 3),
                 include_full=True):
    """ACP (Eq. 1), ordered as full page, horizontal bands, vertical columns.

    Integer boundaries use rounding, matching retrieval. Duplicate boxes on
    very small pages are removed. Training excludes the full-page node.
    """
    width, height = image.size
    if min(width, height) < 1:
        raise ValueError("Page images must have positive width and height.")
    seen = {(0, 0, width, height)}
    crops = [image.copy()] if include_full else []
    for axis, levels in (("horizontal", horizontal_levels), ("vertical", vertical_levels)):
        for level in levels:
            if level < 2:
                raise ValueError("ACP partition scales must be at least 2.")
            for part in range(level):
                if axis == "horizontal":
                    box = (0, round(height * part / level), width, round(height * (part + 1) / level))
                else:
                    box = (round(width * part / level), 0, round(width * (part + 1) / level), height)
                x1, y1, x2, y2 = box
                x1, y1 = min(x1, width - 1), min(y1, height - 1)
                box = (x1, y1, max(x1 + 1, x2), max(y1 + 1, y2))
                if box not in seen:
                    seen.add(box)
                    crops.append(image.crop(box))
    if not crops:
        raise ValueError("The page is too small to produce a local ACP chunk.")
    return crops


class FrozenBackbone:
    """Frozen single-vector encoder with the same prompts as retrieval."""

    def __init__(self, args):
        from swift.infer_engine import RequestConfig, TransformersEngine

        self.engine = TransformersEngine(
            args.model, model_type="qwen3_vl_emb", task_type="embedding",
            torch_dtype=getattr(torch, args.torch_dtype), attn_impl=args.attn_impl,
            device_map=args.device, max_batch_size=args.encode_batch_size,
            bidirectional_attention=False,
        )
        self.engine.model.requires_grad_(False)
        self.engine.model.eval()
        self.engine.template.max_pixels = args.max_pixels
        self.engine.template.max_length = args.max_length
        self.request_config = RequestConfig()

    def _encode(self, requests):
        with torch.inference_mode():
            responses = self.engine.infer(requests, self.request_config, use_tqdm=False)
        if len(responses) != len(requests):
            raise RuntimeError("The backbone did not return one embedding per input.")
        embeddings = []
        for response in responses:
            if response is None or not getattr(response, "data", None):
                raise RuntimeError("The backbone returned an empty embedding response.")
            embeddings.append(torch.tensor(response.data[0].embedding, dtype=torch.float32))
        return validate_embeddings(torch.stack(embeddings), len(requests))

    def encode_queries(self, queries):
        from swift.infer_engine import InferRequest

        return self._encode([
            InferRequest(messages=[{"role": "system", "content": QUERY_INSTRUCTION},
                                   {"role": "user", "content": query}])
            for query in queries
        ])

    def encode_images(self, images):
        from swift.infer_engine import InferRequest

        return self._encode([
            InferRequest(messages=[{"role": "system", "content": DOCUMENT_INSTRUCTION},
                                   {"role": "user", "content": "<image>"},
                                   {"role": "assistant", "content": ""}], images=[image])
            for image in images
        ])


def validate_embeddings(values, count):
    values = torch.as_tensor(values, dtype=torch.float32).detach().cpu().clone()
    if (values.ndim != 2 or values.shape[0] != count or values.shape[1] < 1
            or not torch.isfinite(values).all() or (values.norm(dim=-1) <= 1e-12).any()):
        raise ValueError("Expected one finite, nonzero embedding vector per input.")
    return F.normalize(values, dim=-1)
