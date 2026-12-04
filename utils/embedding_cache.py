"""Training examples and shard storage for frozen embeddings."""

import bisect
import json
import random
from collections import OrderedDict
from pathlib import Path

import torch
from PIL import Image

from .encoding import (
    DOCUMENT_INSTRUCTION,
    QUERY_INSTRUCTION,
    FrozenBackbone,
    axial_chunks,
    validate_embeddings,
)
from .serialization import atomic_json, atomic_save, file_digest, json_digest


CACHE_FORMAT = "chunkingvdr-local-embeddings-v1"


def read_training_data(args):
    """Read portable query/positive/negatives JSONL and select training examples."""
    source = Path(args.train_data)
    image_root = Path(args.image_root) if args.image_root else source.parent
    rows = []
    with source.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on training-data line {line_number}.") from error
            if not isinstance(row, dict) or not isinstance(row.get("query"), str) or not row["query"].strip():
                raise ValueError(f"Line {line_number}: query must be a nonempty string.")
            if not isinstance(row.get("positive"), str) or not row["positive"]:
                raise ValueError(f"Line {line_number}: positive must be an image path.")
            negatives = row.get("negatives")
            if (not isinstance(negatives, list) or len(negatives) != args.num_negatives
                    or not all(isinstance(path, str) and path for path in negatives)):
                raise ValueError(f"Line {line_number}: provide exactly {args.num_negatives} negative image paths.")
            paths = [(image_root / name).resolve() for name in [row["positive"], *negatives]]
            if len(set(paths)) != len(paths):
                raise ValueError(f"Line {line_number}: positive and negative pages must be distinct.")
            rows.append({"query": row["query"], "pages": paths})
    if not rows:
        raise ValueError("The training dataset is empty.")
    if 0 < args.dataset_limit < len(rows):
        selected = sorted(random.Random(args.seed).sample(range(len(rows)), args.dataset_limit))
        rows = [rows[index] for index in selected]
    # Invalidate stale caches without saving dataset or image paths in them.
    image_records = []
    for path in sorted({path for row in rows for path in row["pages"]}):
        if not path.is_file():
            raise FileNotFoundError(f"Training page image not found: {path}")
        stat = path.stat()
        image_records.append((str(path), stat.st_size, stat.st_mtime_ns))
    return rows, json_digest({"jsonl_sha256": file_digest(source), "images": image_records})


def _model_identity(model):
    path = Path(model)
    if not path.is_dir():
        return json_digest(model)
    files = sorted(set(path.glob("*.json")) | set(path.glob("*.safetensors")) | set(path.glob("*.bin")))
    return json_digest({"location": str(path.resolve()), "files": [
        (file.name, file.stat().st_size, file.stat().st_mtime_ns) for file in files
    ]})


def build_embedding_cache(args, encoder=None):
    """Encode frozen query and local-chunk representations into resumable shards."""
    rows, data_identity = read_training_data(args)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    settings = {
        "format": CACHE_FORMAT, "data_sha256": data_identity,
        "model_sha256": _model_identity(args.model), "num_examples": len(rows),
        "horizontal_levels": list(args.horizontal_levels), "vertical_levels": list(args.vertical_levels),
        "include_full_page": False, "num_negatives": args.num_negatives,
        "dataset_limit": args.dataset_limit, "seed": args.seed, "torch_dtype": args.torch_dtype,
        "max_pixels": args.max_pixels, "max_length": args.max_length, "attn_impl": args.attn_impl,
        "query_instruction": QUERY_INSTRUCTION, "document_instruction": DOCUMENT_INSTRUCTION,
        "cache_batch_size": args.cache_batch_size, "encode_batch_size": args.encode_batch_size,
        "storage_dtype": "float32",
    }
    signature = json_digest(settings)
    manifest_path = cache_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("signature") != signature:
            raise ValueError("Cache settings or source data changed. Choose a new --cache_dir.")
        if manifest.get("complete"):
            EmbeddingDataset(cache_dir)
            print(f"Frozen embedding cache is ready ({len(rows)} queries).", flush=True)
            return
    else:
        if any(cache_dir.iterdir()):
            raise ValueError("The cache directory is not empty and has no ChunkingVDR manifest.")
        manifest = {"settings": settings, "signature": signature, "complete": False,
                    "embedding_dim": None, "chunks": []}
        atomic_json(manifest, manifest_path)
    completed = 0
    for index, entry in enumerate(manifest["chunks"]):
        expected_count = min(args.cache_batch_size, len(rows) - completed)
        if (entry["file"] != f"chunk-{index:06d}.pt" or entry["count"] != expected_count
                or not (cache_dir / entry["file"]).is_file()
                or file_digest(cache_dir / entry["file"]) != entry["sha256"]):
            raise ValueError("An incomplete cache has a missing or damaged shard. Choose a new --cache_dir.")
        completed += entry["count"]
    if encoder is None and completed < len(rows):
        print("Loading the frozen embedding backbone.", flush=True)
        encoder = FrozenBackbone(args)
    for start in range(completed, len(rows), args.cache_batch_size):
        batch = rows[start:start + args.cache_batch_size]
        query_parts = [
            validate_embeddings(encoder.encode_queries([row["query"] for row in batch[offset:offset + args.encode_batch_size]]),
                                 len(batch[offset:offset + args.encode_batch_size]))
            for offset in range(0, len(batch), args.encode_batch_size)
        ]
        queries = torch.cat(query_parts)
        if manifest["embedding_dim"] is None:
            manifest["embedding_dim"] = queries.shape[1]
        if queries.shape[1] != manifest["embedding_dim"]:
            raise ValueError("Backbone embedding dimensions changed while building the cache.")
        encoded_pages = {}
        groups = []
        for query, row in zip(queries, batch):
            pages = []
            for path in row["pages"]:
                if path not in encoded_pages:
                    with Image.open(path) as image:
                        crops = axial_chunks(image.convert("RGB"), args.horizontal_levels,
                                             args.vertical_levels, include_full=False)
                    parts = []
                    for offset in range(0, len(crops), args.encode_batch_size):
                        part = crops[offset:offset + args.encode_batch_size]
                        parts.append(validate_embeddings(encoder.encode_images(part), len(part)))
                    nodes = torch.cat(parts)
                    if nodes.shape[1] != queries.shape[1]:
                        raise ValueError("Query and image embedding dimensions differ.")
                    encoded_pages[path] = nodes
                pages.append(encoded_pages[path])
            groups.append({"query": query.clone(), "pages": pages})
        filename = f"chunk-{len(manifest['chunks']):06d}.pt"
        path = cache_dir / filename
        atomic_save({"format": CACHE_FORMAT, "signature": signature, "groups": groups}, path)
        manifest["chunks"].append({"file": filename, "count": len(groups), "sha256": file_digest(path)})
        atomic_json(manifest, manifest_path)
        print(f"Cached {start + len(batch)}/{len(rows)} query groups.", flush=True)
    manifest["complete"] = True
    atomic_json(manifest, manifest_path)


class EmbeddingDataset:
    """Random access to query groups, independent of encoding-shard boundaries."""

    def __init__(self, cache_dir):
        self.cache_dir = Path(cache_dir)
        self.manifest = json.loads((self.cache_dir / "manifest.json").read_text())
        settings = self.manifest.get("settings", {})
        if settings.get("format") != CACHE_FORMAT or not self.manifest.get("complete"):
            raise ValueError("Build a complete ChunkingVDR embedding cache before training.")
        if settings.get("include_full_page") is not False:
            raise ValueError("MN-InfoNCE expects local chunks without a full-page view.")
        if self.manifest.get("signature") != json_digest(settings):
            raise ValueError("The cache manifest signature is invalid.")
        self.dimension = int(self.manifest["embedding_dim"])
        self.ends = []
        total = 0
        for index, entry in enumerate(self.manifest["chunks"]):
            if entry["file"] != f"chunk-{index:06d}.pt" or entry["count"] < 1:
                raise ValueError("Invalid cache shard entry.")
            if not (self.cache_dir / entry["file"]).is_file():
                raise ValueError("The embedding cache is missing a shard.")
            total += entry["count"]
            self.ends.append(total)
        if total == 0 or total != settings["num_examples"]:
            raise ValueError("The embedding cache has an invalid example count.")
        self.loaded = OrderedDict()
        self.verified = set()

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        chunk = bisect.bisect_right(self.ends, index)
        if chunk not in self.loaded:
            entry = self.manifest["chunks"][chunk]
            path = self.cache_dir / entry["file"]
            if chunk not in self.verified and file_digest(path) != entry["sha256"]:
                raise ValueError("An embedding cache shard failed its checksum.")
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if (payload.get("format") != CACHE_FORMAT or payload.get("signature") != self.manifest["signature"]
                    or len(payload["groups"]) != entry["count"]):
                raise ValueError("An embedding cache shard does not match its manifest.")
            for group in payload["groups"]:
                if (group["query"].shape != (self.dimension,)
                        or len(group["pages"]) != self.manifest["settings"]["num_negatives"] + 1
                        or any(page.ndim != 2 or page.shape[0] < 1 or page.shape[1] != self.dimension
                               for page in group["pages"])):
                    raise ValueError("Invalid query or local-page dimensions in the embedding cache.")
            self.verified.add(chunk)
            self.loaded[chunk] = payload["groups"]
            if len(self.loaded) > 4:
                self.loaded.popitem(last=False)
        self.loaded.move_to_end(chunk)
        local_index = index - (self.ends[chunk - 1] if chunk else 0)
        return self.loaded[chunk][local_index]
