#!/usr/bin/env python3
"""Train ChunkingVDR's residual alignment adapter with MN-InfoNCE.

Axial Chunking-Pyramid (ACP) supplies local page views. A frozen embedding
backbone encodes queries and chunks, and a shared residual adapter learns their
alignment with the top-K log-mean-exp score (Eq. 2) and contrastive loss (Eq. 3).
Full-page views are reserved for retrieval with TMR. See the "Train ChunkingVDR" section in README.md for usage.
"""

import argparse
import math
import random

import torch

# Keep the training API available to callers that import it from this entry point.
from utils.adapter import (
    AdapterConfig,
    ResidualAlignmentAdapter,
    export_adapter,
    mn_infonce_loss,
    score_local_chunks,
)
from utils.embedding_cache import CACHE_FORMAT, EmbeddingDataset, build_embedding_cache, read_training_data
from utils.encoding import DOCUMENT_INSTRUCTION, QUERY_INSTRUCTION, FrozenBackbone, axial_chunks
from utils.trainer import STATE_FORMAT, train_adapter, training_config


def _levels(value):
    try:
        levels = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use comma-separated integer partition scales.") from error
    if not levels or any(level < 2 for level in levels) or len(set(levels)) != len(levels):
        raise argparse.ArgumentTypeError("Use distinct ACP partition scales of at least 2.")
    return tuple(sorted(levels))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("cache", "train", "cache_train"), default="cache_train")
    parser.add_argument("--model", help="Base Qwen3-VL-Embedding model directory or model identifier.")
    parser.add_argument("--train_data", help="JSONL with query, positive, and negatives fields.")
    parser.add_argument("--image_root", help="Root for relative image paths; defaults to the JSONL directory.")
    parser.add_argument("--cache_dir", required=True, help="Frozen query and local-chunk embedding cache.")
    parser.add_argument("--output_dir", default="outputs/chunkingvdr", help="Adapter and training state output directory.")
    parser.add_argument("--device", default="cuda:0", help="Backbone/adapter device, e.g. cuda:0 or cpu.")
    parser.add_argument("--torch_dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--attn_impl", choices=("flash_attn", "sdpa", "eager"), default="flash_attn")
    parser.add_argument("--max_pixels", type=int, default=1310720)
    parser.add_argument("--max_length", type=int, default=8192)
    parser.add_argument("--horizontal_levels", type=_levels, default=(2, 3, 4))
    parser.add_argument("--vertical_levels", type=_levels, default=(2, 3))
    parser.add_argument("--dataset_limit", type=int, default=50000, help="Randomly select up to this many queries; 0 uses all.")
    parser.add_argument("--num_negatives", type=int, default=2, help="Number of supplied negative pages per query.")
    parser.add_argument("--encode_batch_size", type=int, default=8, help="Inputs per frozen-backbone inference batch.")
    parser.add_argument("--cache_batch_size", type=int, default=32, help="Query groups per cache shard; independent of training batch size.")
    parser.add_argument("--batch_size", type=int, default=32, help="Query groups per optimizer step.")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max_steps", type=int, default=0, help="Optional total optimizer-step limit; 0 uses all epochs.")
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=2)
    parser.add_argument("--score_temperature", type=float, default=0.1, help="Top-K log-mean-exp temperature (Eq. 2).")
    parser.add_argument("--temperature", type=float, default=0.1, help="Contrastive temperature (Eq. 3).")
    parser.add_argument("--hidden_dim", type=int, default=0, help="Adapter hidden dimension; 0 uses half the embedding dimension.")
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=100, help="Save every N optimizer steps; 0 saves only at the end.")
    restart = parser.add_mutually_exclusive_group()
    restart.add_argument("--resume", help="Resume from training_state.pt, including optimizer and random state.")
    restart.add_argument("--init_adapter", help="Initialize from adapter.pt (or its directory) with a new optimizer.")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.mode in {"cache", "cache_train"} and (not args.model or not args.train_data):
        parser.error("--model and --train_data are required when building the embedding cache")
    positive = ("num_negatives", "encode_batch_size", "cache_batch_size", "batch_size", "epochs",
                "top_k", "score_temperature", "temperature", "learning_rate", "log_steps", "max_pixels", "max_length")
    nonnegative = ("dataset_limit", "max_steps", "hidden_dim", "save_steps", "weight_decay", "grad_clip", "seed")
    for name in positive:
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name} must be positive and finite")
    for name in nonnegative:
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            parser.error(f"--{name} must be nonnegative and finite")
    if not 0 <= args.dropout < 1:
        parser.error("--dropout must be in [0, 1)")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; select --device cpu or run on a CUDA device")
    if args.mode in {"cache", "cache_train"}:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        build_embedding_cache(args)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if args.mode in {"train", "cache_train"}:
        train_adapter(args)


if __name__ == "__main__":
    main()
