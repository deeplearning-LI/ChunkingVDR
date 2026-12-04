#!/usr/bin/env python3

import argparse
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


# --------------------------------------------------------------------------- #
# Residual MLP adapter
# --------------------------------------------------------------------------- #

class ResidualMLPAdapter(nn.Module):
    """Residual MLP applied on top of frozen embeddings.

    ``adapted = normalize(x + alpha * MLP(LayerNorm(x)))``
    """

    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int,
        dropout: float = 0.0,
        alpha: float = 0.1,
        train_alpha: bool = False,
        activation: str = "gelu",
    ):
        super().__init__()
        if activation == "gelu":
            act = nn.GELU()
        elif activation == "silu":
            act = nn.SiLU()
        elif activation == "relu":
            act = nn.ReLU()
        else:
            raise ValueError(f"Unsupported activation: {activation}")

        if train_alpha:
            self.alpha = nn.Parameter(torch.tensor(float(alpha)))
        else:
            self.register_buffer("alpha", torch.tensor(float(alpha)), persistent=True)

        self.norm = nn.LayerNorm(embedding_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            act,
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )
        # Near-identity init so the adapter starts as a small perturbation.
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.normalize(x.float(), p=2, dim=-1)
        delta = self.mlp(self.norm(x))
        return F.normalize(x + self.alpha * delta, p=2, dim=-1)


def load_adapter(adapter_path: str, device: torch.device) -> ResidualMLPAdapter:
    path = Path(adapter_path)
    if path.is_dir():
        path = path / "adapter.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Adapter checkpoint not found: {path}")

    payload = torch.load(path, map_location=device)
    config = payload.get("adapter_config")
    if config is None:
        raise ValueError(f"Missing adapter_config in adapter checkpoint: {path}")

    adapter = ResidualMLPAdapter(
        embedding_dim=int(config["embedding_dim"]),
        hidden_dim=int(config["hidden_dim"]),
        dropout=float(config.get("dropout", 0.0)),
        alpha=float(config.get("alpha", 0.1)),
        train_alpha=bool(config.get("train_alpha", False)),
        activation=str(config.get("activation", "gelu")),
    ).to(device)
    adapter.load_state_dict(payload["adapter"])
    adapter.eval()
    return adapter


def apply_adapter(
    adapter: ResidualMLPAdapter,
    embeddings: List[np.ndarray],
    device: torch.device,
) -> np.ndarray:
    if not embeddings:
        return np.zeros((0, adapter.norm.normalized_shape[0]), dtype=np.float32)
    batch = np.stack(embeddings).astype(np.float32)
    tensor = torch.from_numpy(batch).to(device)
    with torch.no_grad():
        adapted = adapter(tensor).detach().cpu().numpy().astype(np.float32)
    norms = np.linalg.norm(adapted, axis=1, keepdims=True)
    return adapted / np.maximum(norms, 1e-12)


# --------------------------------------------------------------------------- #
# Retriever: loads the base model + adapter and exposes encode_*
# --------------------------------------------------------------------------- #

# Task instructions used during training. Keep them identical at inference time
# — the adapter was trained on embeddings produced with exactly these prompts.
_QUERY_INSTRUCTION = "Find a document image that matches the given query."
_DOC_INSTRUCTION = "Represent the user's input."


class Retriever:
    """Load the base Qwen3-VL-Embedding + trained MLP adapter.

    Parameters
    ----------
    model : str
        Path to the base Qwen3-VL-Embedding model directory.
    adapter_path : str
        Path to ``adapter.pt`` (or its parent directory).
    adapter_device : str
        Device for the MLP adapter, e.g. ``"cuda:0"``. The base model is
        placed by ``device_map="auto"``.
    torch_dtype : str
        ``"bfloat16"`` / ``"float16"`` / ``"float32"``.
    max_pixels, max_length, attn_impl : forwarded to the VL template / engine.
    """

    def __init__(
        self,
        model: str,
        adapter_path: str,
        adapter_device: str = "cuda:0",
        torch_dtype: str = "bfloat16",
        max_pixels: int = 2408448,
        max_length: int = 8192,
        attn_impl: str = "flash_attn",
    ):
        from swift.infer_engine import RequestConfig, TransformersEngine

        # 1) Load the adapter first (cheap) so we fail fast on a bad checkpoint.
        device = torch.device(adapter_device if torch.cuda.is_available() else "cpu")
        self.adapter = load_adapter(adapter_path, device)
        self.adapter_device = device

        # 2) Load the frozen base embedding model.
        dtype = getattr(torch, torch_dtype)
        self.engine = TransformersEngine(
            model,
            model_type="qwen3_vl_emb",
            task_type="embedding",
            torch_dtype=dtype,
            attn_impl=attn_impl,
            device_map="auto",
            bidirectional_attention=False,
        )
        self.engine.template.max_pixels = max_pixels
        self.engine.template.max_length = max_length
        self.request_config = RequestConfig()

    # ------------------------- encoding entry points ----------------------- #

    def encode_queries(self, queries: List[str]) -> np.ndarray:
        """Encode text queries. Returns (N, D) L2-normalized float32."""
        from swift.infer_engine import InferRequest

        requests = [
            InferRequest(messages=[
                {"role": "system", "content": _QUERY_INSTRUCTION},
                {"role": "user", "content": q},
            ])
            for q in queries
        ]
        responses = self.engine.infer(requests, self.request_config, use_tqdm=False)
        base_embs = [np.array(r.data[0].embedding, dtype=np.float32)
                     for r in responses if r and getattr(r, "data", None)]
        return apply_adapter(self.adapter, base_embs, self.adapter_device)

    def encode_images(self, images: List[Image.Image]) -> np.ndarray:
        """Encode page images. Returns (N, D) L2-normalized float32."""
        from swift.infer_engine import InferRequest

        requests = [
            InferRequest(
                messages=[
                    {"role": "system", "content": _DOC_INSTRUCTION},
                    {"role": "user", "content": "<image>"},
                    {"role": "assistant", "content": ""},
                ],
                images=[img],
            )
            for img in images
        ]
        responses = self.engine.infer(requests, self.request_config, use_tqdm=False)
        base_embs = [np.array(r.data[0].embedding, dtype=np.float32)
                     for r in responses if r and getattr(r, "data", None)]
        return apply_adapter(self.adapter, base_embs, self.adapter_device)


# --------------------------------------------------------------------------- #
# CLI demo
# --------------------------------------------------------------------------- #

def _load_image(path: str) -> Image.Image:
    img = Image.open(path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inference demo: Qwen3-VL-Embedding + trained MLP adapter.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", type=str, required=True,
                        help="Base Qwen3-VL-Embedding model directory.")
    parser.add_argument("--adapter_path", type=str, required=True,
                        help="Trained adapter.pt (or directory containing it).")
    parser.add_argument("--query", type=str, action="append", required=True,
                        help="Text query. Repeat for multiple queries.")
    parser.add_argument("--images", type=str, nargs="+", required=True,
                        help="Candidate page images.")
    parser.add_argument("--adapter_device", type=str, default="cuda:0")
    parser.add_argument("--torch_dtype", type=str, default="bfloat16",
                        choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--max_pixels", type=int, default=1310720)
    parser.add_argument("--max_length", type=int, default=8192)
    parser.add_argument("--attn_impl", type=str, default="flash_attn")
    parser.add_argument("--topk", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    retriever = Retriever(
        model=args.model,
        adapter_path=args.adapter_path,
        adapter_device=args.adapter_device,
        torch_dtype=args.torch_dtype,
        max_pixels=args.max_pixels,
        max_length=args.max_length,
        attn_impl=args.attn_impl,
    )

    q_emb = retriever.encode_queries(args.query)
    d_emb = retriever.encode_images([_load_image(p) for p in args.images])

    # Cosine similarity (vectors are L2-normalized → dot product).
    scores = q_emb @ d_emb.T

    names = [Path(p).name for p in args.images]
    print(f"\nQuery embedding shape:    {q_emb.shape}")
    print(f"Document embedding shape: {d_emb.shape}\n")
    print(f"Top-{args.topk} page(s) per query:")
    for i, q in enumerate(args.query):
        order = np.argsort(-scores[i])[:args.topk]
        hits = "  ".join(f"{names[j]}={scores[i, j]:.4f}" for j in order)
        print(f"  [Q{i}] {q!r}")
        print(f"      {hits}")


if __name__ == "__main__":
    main()
