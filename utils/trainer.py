"""Adapter optimization, checkpointing and resumption from cached embeddings."""

import json
import math
import random
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from .adapter import AdapterConfig, ResidualAlignmentAdapter, export_adapter, mn_infonce_loss, read_adapter
from .embedding_cache import EmbeddingDataset
from .serialization import atomic_json, atomic_save, json_digest


STATE_FORMAT = "chunkingvdr-training-state-v1"


def _epoch_order(dataset, seed, epoch):
    """Shuffle shards and their queries; training batches can span shard boundaries."""
    generator = torch.Generator().manual_seed(seed + epoch)
    indices = []
    for chunk in torch.randperm(len(dataset.ends), generator=generator).tolist():
        start = dataset.ends[chunk - 1] if chunk else 0
        size = dataset.ends[chunk] - start
        indices.extend(start + index for index in torch.randperm(size, generator=generator).tolist())
    return indices


def training_config(args, dataset, adapter):
    """Persist an explicit set of method settings, without machine-specific paths."""
    return {
        "method": "ChunkingVDR", "objective": "MN-InfoNCE", "optimizer": "AdamW",
        "adapter": asdict(adapter.config), "batch_size": args.batch_size,
        "learning_rate": args.learning_rate, "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip, "top_k": args.top_k,
        "score_temperature": args.score_temperature, "temperature": args.temperature,
        "seed": args.seed, "cache_signature": dataset.manifest["signature"],
        "cache_manifest_sha256": json_digest(dataset.manifest),
        "data": dataset.manifest["settings"],
    }


def _save_training_state(directory, adapter, optimizer, config, step, epoch, offset):
    directory = Path(directory)
    export_adapter(adapter, directory)
    atomic_save({
        "format": STATE_FORMAT, "adapter_config": asdict(adapter.config),
        "adapter": {key: value.detach().cpu().clone() for key, value in adapter.state_dict().items()},
        "optimizer": optimizer.state_dict(), "config": config,
        "step": step, "epoch": epoch, "offset": offset,
        "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }, directory / "training_state.pt")


def train_adapter(args):
    """Train only the shared residual adapter from cached frozen embeddings."""
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    dataset = EmbeddingDataset(args.cache_dir)
    state = None
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state.get("format") != STATE_FORMAT:
            raise ValueError("--resume expects a ChunkingVDR training_state.pt file.")
        adapter = ResidualAlignmentAdapter(AdapterConfig(**state["adapter_config"]))
        adapter.load_state_dict(state["adapter"])
    elif args.init_adapter:
        adapter = read_adapter(args.init_adapter)
    else:
        adapter = ResidualAlignmentAdapter(AdapterConfig(
            embedding_dim=dataset.dimension, hidden_dim=args.hidden_dim or max(1, dataset.dimension // 2),
            dropout=args.dropout,
        ))
    if adapter.config.embedding_dim != dataset.dimension:
        raise ValueError("Adapter and cached embedding dimensions differ.")
    adapter.to(device).train()
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    config = training_config(args, dataset, adapter)
    step, epoch, offset = 0, 0, 0
    if state is not None:
        if state["config"] != config:
            raise ValueError("Resume settings differ from the saved run. Use the same data and training options.")
        optimizer.load_state_dict(state["optimizer"])
        step, epoch, offset = state["step"], state["epoch"], state["offset"]
        if epoch < 0 or step < 0 or not 0 <= offset < len(dataset):
            raise ValueError("Invalid training position in the resume state.")
        torch.set_rng_state(state["torch_rng"])
        random.setstate(state["python_rng"])
        if state["cuda_rng"] and torch.cuda.is_available():
            if len(state["cuda_rng"]) != torch.cuda.device_count():
                raise ValueError("Resume requires the same number of visible CUDA devices.")
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        if not args.resume:
            raise ValueError("Choose an empty --output_dir for a new run, or use --resume.")
        previous_config_path = output_dir / "training_config.json"
        if not previous_config_path.is_file():
            raise ValueError("The output directory does not contain a matching training run.")
        previous_config = json.loads(previous_config_path.read_text())
        previous_config.pop("epochs", None)
        previous_config.pop("max_steps", None)
        if previous_config != config:
            raise ValueError("The output directory belongs to a different training run.")
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    if args.resume and metrics_path.is_file():
        # Rewinding to an earlier checkpoint also rewinds its learning curve.
        records = []
        lines = metrics_path.read_text().splitlines()
        for index, line in enumerate(lines):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                if index == len(lines) - 1:
                    break  # A process may have stopped during the last write.
                raise ValueError("The existing training metrics contain an invalid record.")
            if record["step"] <= step:
                records.append(json.dumps(record) + "\n")
        temporary = metrics_path.with_suffix(".jsonl.tmp")
        temporary.write_text("".join(records), encoding="utf-8")
        temporary.replace(metrics_path)
    atomic_json({**config, "epochs": args.epochs, "max_steps": args.max_steps}, output_dir / "training_config.json")
    planned_steps = math.ceil(len(dataset) / args.batch_size) * args.epochs
    if args.max_steps:
        planned_steps = min(planned_steps, args.max_steps)
    print(f"Training ChunkingVDR: {len(dataset)} queries, dimension {dataset.dimension}, "
          f"batch {args.batch_size}, up to {planned_steps} optimizer steps.", flush=True)
    with metrics_path.open("a", encoding="utf-8") as metrics_file:
        while epoch < args.epochs and (not args.max_steps or step < args.max_steps):
            order = _epoch_order(dataset, args.seed, epoch)
            for start in range(offset, len(order), args.batch_size):
                groups = [dataset[index] for index in order[start:start + args.batch_size]]
                optimizer.zero_grad(set_to_none=True)
                loss, metrics = mn_infonce_loss(adapter, groups, args.top_k, args.score_temperature, args.temperature)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite MN-InfoNCE loss; check cached embeddings and training settings.")
                loss.backward()
                if args.grad_clip:
                    nn.utils.clip_grad_norm_(adapter.parameters(), args.grad_clip, error_if_nonfinite=True)
                optimizer.step()
                step += 1
                next_offset = start + len(groups)
                next_epoch = epoch
                if next_offset == len(dataset):
                    next_epoch, next_offset = epoch + 1, 0
                metrics.update(step=step, epoch=epoch + 1, batch_size=len(groups), alpha=adapter.alpha.detach().item())
                metrics_file.write(json.dumps(metrics) + "\n")
                metrics_file.flush()
                if step == 1 or step % args.log_steps == 0:
                    print(f"Step {step}/{planned_steps}: loss={metrics['loss']:.6f}, "
                          f"score margin={metrics['score_margin']:.4f}", flush=True)
                if args.save_steps and step % args.save_steps == 0:
                    _save_training_state(output_dir / f"checkpoint-{step}", adapter, optimizer,
                                         config, step, next_epoch, next_offset)
                if args.max_steps and step >= args.max_steps:
                    epoch, offset = next_epoch, next_offset
                    break
            else:
                epoch, offset = epoch + 1, 0
                continue
            break
    _save_training_state(output_dir, adapter, optimizer, config, step, epoch, offset)
    print(f"Saved adapter.pt after {step} optimizer steps.", flush=True)
    return adapter
