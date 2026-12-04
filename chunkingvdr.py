#!/usr/bin/env python3
"""
ChunkingVDR for ViDoRe v3-style document image retrieval with optional residual MLP adapter.
"""

import argparse
import hashlib
import io
import json
import math
import pickle
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


VIDORE_V3_COLLECTION_URL = "https://huggingface.co/collections/vidore/vidore-benchmark-v3"


def parse_levels(text: str) -> List[int]:
    levels = sorted({int(x.strip()) for x in str(text).split(",") if x.strip()})
    if not levels or levels[0] <= 0:
        raise ValueError(f"--levels must contain positive integers, got: {text!r}")
    return levels


def parse_optional_levels(text: str) -> List[int]:
    text = str(text).strip()
    if text.lower() in {"", "none", "null", "off", "0"}:
        return []
    return parse_levels(text)


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{seconds:02d}s"
    if minutes:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"


def progress_timing(current: int, total: int, start_time: float, now: Optional[float] = None) -> Tuple[str, str, str]:
    now = time.time() if now is None else now
    elapsed = max(0.0, now - start_time)
    if current <= 0 or total <= 0:
        eta_seconds = 0.0
    else:
        rate = current / max(elapsed, 1e-6)
        eta_seconds = max(0.0, (total - current) / max(rate, 1e-12))
    finish_at = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now + eta_seconds))
    return format_duration(elapsed), format_duration(eta_seconds), finish_at


def should_print_progress(current: int, total: int, start_time: float, last_print_time: float, step: int) -> bool:
    if current <= 0:
        return False
    if current == total:
        return True
    if current % step == 0:
        return True
    return (time.time() - last_print_time) >= 30.0 and (time.time() - start_time) >= 30.0


def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    embeddings = embeddings.astype(np.float32, copy=False)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return embeddings / norms


def _sanitize_name(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in str(text)).strip("_") or "unknown"


def split_config_label(
    levels: List[int],
    horizontal_levels: List[int],
    vertical_levels: List[int],
) -> str:
    """Cache-key component describing the axial pyramid split."""
    h_part = "h" + "-".join(str(x) for x in horizontal_levels) if horizontal_levels else "hnone"
    v_part = "v" + "-".join(str(x) for x in vertical_levels) if vertical_levels else "vnone"
    return "_".join([h_part, v_part, "levels" + "-".join(str(x) for x in levels)])


def model_name_with_chunking(
    base_name: str,
    levels: List[int],
    horizontal_levels: List[int],
    vertical_levels: List[int],
) -> str:
    return "/".join([
        _sanitize_name(base_name),
        _sanitize_name(
            "chunking_vdr_"
            + split_config_label(levels, horizontal_levels, vertical_levels)
        ),
    ])


@dataclass
class AdapterConfig:
    embedding_dim: int
    hidden_dim: int
    dropout: float
    alpha: float
    train_alpha: bool
    activation: str


class ResidualMLPAdapter(nn.Module):
    """Residual MLP applied on top of frozen embeddings."""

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

        self.config = AdapterConfig(
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            alpha=alpha,
            train_alpha=train_alpha,
            activation=activation,
        )
        self.norm = nn.LayerNorm(embedding_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            act,
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )
        if train_alpha:
            self.alpha = nn.Parameter(torch.tensor(float(alpha)))
        else:
            self.register_buffer("alpha", torch.tensor(float(alpha)), persistent=True)

        # Start close to identity so the initial adapter does not disturb the base.
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.normalize(x.float(), p=2, dim=-1)
        delta = self.mlp(self.norm(x))
        return F.normalize(x + self.alpha * delta, p=2, dim=-1)


def build_adapter(
    adapter_name: str,
    embedding_dim: int,
    hidden_dim: int,
    dropout: float,
    alpha: float,
    train_alpha: bool,
    activation: str,
) -> nn.Module:
    if adapter_name != "residual_mlp_adapter":
        raise ValueError(f"Unsupported adapter_name: {adapter_name}")
    return ResidualMLPAdapter(
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
        alpha=alpha,
        train_alpha=train_alpha,
        activation=activation,
    )


def load_adapter_from_config(adapter_name: str, config: dict) -> nn.Module:
    return build_adapter(
        adapter_name=adapter_name,
        embedding_dim=int(config["embedding_dim"]),
        hidden_dim=int(config["hidden_dim"]),
        dropout=float(config.get("dropout", 0.0)),
        alpha=float(config.get("alpha", 0.1)),
        train_alpha=bool(config.get("train_alpha", False)),
        activation=str(config.get("activation", "gelu")),
    )


def _resolve_adapter_path(adapter_path: str) -> Path:
    path = Path(adapter_path)
    if path.is_dir():
        path = path / "adapter.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Adapter checkpoint not found: {path}")
    return path


def _maybe_resolve_adapter_path(adapter_path: str) -> str:
    if not adapter_path:
        return ""
    return str(_resolve_adapter_path(adapter_path))


def _checkpoint_hash(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()[:12]


def _eval_signature(eval_args: Optional[argparse.Namespace] = None) -> str:
    if eval_args is None:
        return "eval"
    return "_".join([
        f"pix{eval_args.max_pixels}",
        f"len{eval_args.max_length}",
        f"dim{eval_args.embedding_dim}",
        str(eval_args.attn_impl),
        str(eval_args.torch_dtype),
    ])


def _default_model_name(
    adapter_path: str,
    eval_args: Optional[argparse.Namespace] = None,
    model: Optional[str] = None,
) -> str:
    if not adapter_path:
        model_name = _sanitize_name(Path(model or "unknown_model").name)
        return "/".join([
            "base",
            model_name,
            _sanitize_name(_eval_signature(eval_args)),
        ])

    path = _resolve_adapter_path(adapter_path)
    checkpoint = path.parent.name
    model_name = _sanitize_name(Path(model or "unknown_model").name)
    ckpt_hash = _checkpoint_hash(path)
    return "/".join([
        "adapter",
        model_name,
        _sanitize_name(checkpoint),
        _sanitize_name(_eval_signature(eval_args)),
        f"sha{ckpt_hash}",
    ])


def _adapter_config(adapter_path: str) -> Optional[Dict]:
    if not adapter_path:
        return None
    config_path = Path(adapter_path).parent / "adapter_config.json"
    if not config_path.exists():
        return None
    return json.loads(config_path.read_text())


class VidoreEvaluator:
    """Wraps ms-swift's TransformersEngine for ViDoRe-style image/text embedding."""

    def __init__(
        self,
        model: str,
        adapters: Optional[List[str]] = None,
        model_name: Optional[str] = None,
        model_type: str = "qwen3_vl_emb",
        batch_size: int = 8,
        cache_dir: Optional[str] = None,
        embedding_dim: int = 2048,
        storage: str = "pkl",
        max_pixels: int = 1048576,
        max_length: int = 8192,
        attn_impl: str = "flash_attn",
        torch_dtype: str = "bfloat16",
        device_map: str = "auto",
    ):
        self.api_base = "transformers"
        self.model_name = model_name or Path(adapters[0] if adapters else model).name
        self.batch_size = batch_size
        self.cache_dir = cache_dir
        self.embedding_dim = embedding_dim
        self.storage = storage

        dtype = getattr(torch, torch_dtype)
        from swift.infer_engine import RequestConfig, TransformersEngine
        print(f"Loading local TransformersEngine: {model}")
        if adapters:
            print(f"Adapters: {adapters}")
        print(f"Model name: {self.model_name}")
        print(f"Storage: {storage}")
        print("bidirectional_attention=False")

        self.engine = TransformersEngine(
            model,
            adapters=adapters,
            model_type=model_type,
            task_type="embedding",
            torch_dtype=dtype,
            attn_impl=attn_impl,
            device_map=device_map,
            max_batch_size=batch_size,
            bidirectional_attention=False,
        )
        self.engine.template.max_pixels = max_pixels
        self.engine.template.max_length = max_length
        self.request_config = RequestConfig()

    def _get_pkl_path(self, dataset_name: str) -> Path:
        d = Path(self.cache_dir) / "vidore_pkl" / dataset_name / self.model_name
        d.mkdir(parents=True, exist_ok=True)
        return d / "corpus.pkl"

    @staticmethod
    def _extract_image_bytes(raw) -> bytes:
        if isinstance(raw, dict) and "bytes" in raw:
            return raw["bytes"]
        if isinstance(raw, bytes):
            return raw
        raise TypeError(f"Unexpected image type: {type(raw)}")

    def _image_bytes_to_pil(self, image_bytes: bytes) -> Image.Image:
        img = Image.open(io.BytesIO(image_bytes))
        if img.mode != "RGB":
            img = img.convert("RGB")
        return img

    TASK_INST_QRY = "Find a document image that matches the given query."

    def _build_text_request(self, text: str):
        from swift.infer_engine import InferRequest
        return InferRequest(messages=[
            {"role": "system", "content": self.TASK_INST_QRY},
            {"role": "user", "content": text},
        ])

    def _build_image_request(self, image: Image.Image):
        from swift.infer_engine import InferRequest
        return InferRequest(
            messages=[
                {"role": "system", "content": "Represent the user's input."},
                {"role": "user", "content": "<image>"},
                {"role": "assistant", "content": ""},
            ],
            images=[image],
        )

    def _extract_embedding(self, response) -> Optional[np.ndarray]:
        if response is None or not getattr(response, "data", None):
            return None
        return np.array(response.data[0].embedding, dtype=np.float32)

    def encode_queries(self, queries: List[str]):
        requests = [self._build_text_request(q) for q in queries]
        responses = self.engine.infer(requests, self.request_config, use_tqdm=True)
        return [self._extract_embedding(r) for r in responses]

    def encode_images(self, images: List[Image.Image]):
        requests = [self._build_image_request(img) for img in images]
        responses = self.engine.infer(requests, self.request_config, use_tqdm=True)
        return [self._extract_embedding(r) for r in responses]

    def _load_corpus(self, dataset_path: str) -> pd.DataFrame:
        corpus_dir = Path(dataset_path) / "corpus"
        dfs = [pd.read_parquet(f) for f in sorted(corpus_dir.glob("*.parquet"))]
        return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

    def _load_queries(self, dataset_path: str) -> pd.DataFrame:
        queries_dir = Path(dataset_path) / "queries"
        dfs = [pd.read_parquet(f) for f in sorted(queries_dir.glob("*.parquet"))]
        return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

    def _load_qrels(self, dataset_path: str) -> pd.DataFrame:
        qrels_dir = Path(dataset_path) / "qrels"
        dfs = [pd.read_parquet(f) for f in sorted(qrels_dir.glob("*.parquet"))]
        return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

    @staticmethod
    def _compute_ndcg(relevances: List[int], k: int) -> float:
        dcg = sum((2 ** rel - 1) / math.log2(i + 2) for i, rel in enumerate(relevances[:k]))
        ideal = sorted(relevances, reverse=True)[:k]
        idcg = sum((2 ** rel - 1) / math.log2(i + 2) for i, rel in enumerate(ideal))
        return dcg / idcg if idcg > 0 else 0.0

    @staticmethod
    def _compute_recall(relevances: List[int], k: int) -> float:
        total_relevant = sum(1 for r in relevances if r > 0)
        if total_relevant == 0:
            return 0.0
        return sum(1 for r in relevances[:k] if r > 0) / total_relevant

    @staticmethod
    def _compute_mrr(relevances: List[int]) -> float:
        for i, rel in enumerate(relevances):
            if rel > 0:
                return 1.0 / (i + 1)
        return 0.0


class VidoreAdapterEvaluator(VidoreEvaluator):
    """VidoreEvaluator variant that optionally applies a residual MLP adapter."""

    def __init__(
        self,
        model: str,
        adapter_path: str,
        adapters: Optional[List[str]] = None,
        model_name: Optional[str] = None,
        model_type: str = "qwen3_vl_emb",
        batch_size: int = 128,
        cache_dir: Optional[str] = None,
        embedding_dim: int = 2048,
        storage: str = "pkl",
        max_pixels: int = 2408448,
        max_length: int = 8192,
        attn_impl: str = "flash_attn",
        torch_dtype: str = "bfloat16",
        device_map: str = "auto",
        adapter_device: str = "cuda:0",
    ):
        self.adapter_path = _maybe_resolve_adapter_path(adapter_path)
        self.adapter_device = torch.device(adapter_device if torch.cuda.is_available() else "cpu")
        if self.adapter_path:
            self.adapter, self.adapter_apply = self._load_adapter(self.adapter_path, self.adapter_device)
            self.adapter.eval()
        else:
            self.adapter = None
            self.adapter_apply = "none"

        super().__init__(
            model=model,
            adapters=adapters,
            model_name=model_name or _default_model_name(self.adapter_path, model=model),
            model_type=model_type,
            batch_size=batch_size,
            cache_dir=cache_dir,
            embedding_dim=embedding_dim,
            storage=storage,
            max_pixels=max_pixels,
            max_length=max_length,
            attn_impl=attn_impl,
            torch_dtype=torch_dtype,
            device_map=device_map,
        )
        if self.adapter is None:
            print("MLP adapter: disabled; using frozen base embeddings only")
        else:
            print(f"MLP adapter: {self.adapter_path}")
            print(f"Adapter device: {self.adapter_device}")
            print(f"Adapter apply: {self.adapter_apply}")

    def _load_corpus(self, dataset_path: str):
        return _load_split_parquet(dataset_path, "corpus")

    def _load_queries(self, dataset_path: str):
        return _load_split_parquet(dataset_path, "queries")

    def _load_qrels(self, dataset_path: str):
        return _load_split_parquet(dataset_path, "qrels")

    @staticmethod
    def _load_adapter(adapter_path: str, device: torch.device):
        payload = torch.load(adapter_path, map_location=device)
        config = payload.get("adapter_config")
        if config is None:
            raise ValueError(f"Missing adapter_config in adapter checkpoint: {adapter_path}")
        adapter_name = payload.get("adapter_name") or "residual_mlp_adapter"
        adapter = load_adapter_from_config(adapter_name, config).to(device)
        adapter.load_state_dict(payload["adapter"])
        return adapter, "both"

    def _apply_adapter(self, embeddings: List[Optional[np.ndarray]]) -> List[Optional[np.ndarray]]:
        if self.adapter is None:
            return embeddings
        valid_indices = [i for i, emb in enumerate(embeddings) if emb is not None]
        if not valid_indices:
            return embeddings

        batch = np.stack([embeddings[i] for i in valid_indices]).astype(np.float32)
        tensor = torch.from_numpy(batch).to(self.adapter_device)
        with torch.no_grad():
            adapted = self.adapter(tensor).detach().cpu().numpy().astype(np.float32)
        adapted = adapted / np.maximum(np.linalg.norm(adapted, axis=1, keepdims=True), 1e-12)

        result = list(embeddings)
        for idx, emb in zip(valid_indices, adapted):
            result[idx] = emb
        return result

    def encode_queries(self, queries: List[str]):
        embeddings = super().encode_queries(queries)
        if self.adapter is not None and self.adapter_apply in {"both", "query"}:
            return self._apply_adapter(embeddings)
        return embeddings

    def encode_images(self, images):
        embeddings = super().encode_images(images)
        if self.adapter is not None and self.adapter_apply in {"both", "doc"}:
            return self._apply_adapter(embeddings)
        return embeddings


class ChunkingVDREvaluator(VidoreAdapterEvaluator):
    """Same as VidoreAdapterEvaluator but with tqdm disabled for clean timing logs."""

    def encode_queries(self, queries: List[str]):
        requests = [self._build_text_request(q) for q in queries]
        responses = self.engine.infer(requests, self.request_config, use_tqdm=False)
        embeddings = [self._extract_embedding(r) for r in responses]
        if self.adapter is not None and self.adapter_apply in {"both", "query"}:
            return self._apply_adapter(embeddings)
        return embeddings

    def encode_images(self, images: List[Image.Image]):
        requests = [self._build_image_request(img) for img in images]
        responses = self.engine.infer(requests, self.request_config, use_tqdm=False)
        embeddings = [self._extract_embedding(r) for r in responses]
        if self.adapter is not None and self.adapter_apply in {"both", "doc"}:
            return self._apply_adapter(embeddings)
        return embeddings


def append_crop(
    image: Image.Image,
    crops: List[Image.Image],
    metas: List[Dict],
    seen_boxes: set,
    box: Tuple[int, int, int, int],
    meta: Dict,
) -> None:
    width, height = image.size
    x1, y1, x2, y2 = box
    x1 = max(0, min(int(x1), width - 1))
    y1 = max(0, min(int(y1), height - 1))
    x2 = max(x1 + 1, min(int(x2), width))
    y2 = max(y1 + 1, min(int(y2), height))
    key = (x1, y1, x2, y2)
    if key in seen_boxes:
        return
    seen_boxes.add(key)
    full_meta = dict(meta)
    full_meta["box_xyxy"] = [x1, y1, x2, y2]
    full_meta["box_norm_xyxy"] = [
        float(x1 / width),
        float(y1 / height),
        float(x2 / width),
        float(y2 / height),
    ]
    crops.append(image.crop(key))
    metas.append(full_meta)


def crop_hybrid_page_blocks(
    image: Image.Image,
    horizontal_levels: List[int],
    vertical_levels: List[int],
) -> Tuple[List[Image.Image], List[Dict]]:
    """Create full page + horizontal bands + vertical columns (no 2D grids)."""
    width, height = image.size
    crops: List[Image.Image] = []
    metas: List[Dict] = []
    seen_boxes = set()

    append_crop(
        image,
        crops,
        metas,
        seen_boxes,
        (0, 0, width, height),
        {
            "block_type": "full_page",
            "level": 1,
            "block_index": 0,
            "num_blocks": 1,
        },
    )

    for level in horizontal_levels:
        for band_idx in range(level):
            y1 = int(round(height * band_idx / level))
            y2 = int(round(height * (band_idx + 1) / level))
            append_crop(
                image,
                crops,
                metas,
                seen_boxes,
                (0, y1, width, y2),
                {
                    "block_type": "horizontal_band",
                    "level": int(level),
                    "band_index": int(band_idx),
                    "num_bands": int(level),
                },
            )

    for level in vertical_levels:
        for col_idx in range(level):
            x1 = int(round(width * col_idx / level))
            x2 = int(round(width * (col_idx + 1) / level))
            append_crop(
                image,
                crops,
                metas,
                seen_boxes,
                (x1, 0, x2, height),
                {
                    "block_type": "vertical_column",
                    "level": int(level),
                    "column_index": int(col_idx),
                    "num_columns": int(level),
                },
            )

    return crops, metas


def _normalize_meta_value(value):
    if isinstance(value, float):
        return round(float(value), 8)
    if isinstance(value, (int, str, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return tuple(_normalize_meta_value(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((str(k), _normalize_meta_value(v)) for k, v in value.items()))
    return str(value)


def page_block_cache_key(page_id: int, meta: Dict) -> Tuple[int, Tuple]:
    ignored = {"corpus_id", "box_xyxy", "chain_anchors"}
    items = tuple(
        sorted(
            (str(k), _normalize_meta_value(v))
            for k, v in meta.items()
            if k not in ignored
        )
    )
    return int(page_id), items


def box_area(box: List[float]) -> float:
    return max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))


def meta_type(meta: Dict) -> str:
    return str(meta.get("block_type", ""))


def node_level(meta: Dict) -> int:
    return int(meta.get("level", meta.get("num_bands", meta.get("num_columns", 0))))


def full_node_index(metas: List[Dict]) -> int:
    for idx, meta in enumerate(metas):
        if meta_type(meta) == "full_page":
            return idx
    areas = [box_area(meta["box_norm_xyxy"]) for meta in metas]
    return int(np.argmax(np.asarray(areas, dtype=np.float32)))


def score_all_blocks_batch(block_embeddings: np.ndarray, qembs: np.ndarray, score_batch_size: int) -> np.ndarray:
    scores = np.empty((qembs.shape[0], block_embeddings.shape[0]), dtype=np.float32)
    for start in range(0, block_embeddings.shape[0], score_batch_size):
        end = min(start + score_batch_size, block_embeddings.shape[0])
        scores[:, start:end] = qembs @ block_embeddings[start:end].T
    return scores


def _load_split_parquet(dataset_path: str, split: str):
    """Load parquet shards for a v3 split.

    Prefers ``test-*.parquet`` shards (matching the HF dataset card) and falls
    back to ``*.parquet`` when only undifferentiated shards are present.
    """
    split_dir = Path(dataset_path) / split
    test_files = sorted(split_dir.glob("test-*.parquet"))
    files = test_files if test_files else sorted(split_dir.glob("*.parquet"))
    if not files:
        return pd.DataFrame()
    dfs = [pd.read_parquet(f) for f in files]
    return pd.concat(dfs, ignore_index=True)


def _is_vidore_v3_dataset_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    if not path.name.startswith("vidore_v3"):
        return False
    return all((path / split).is_dir() for split in ("corpus", "queries", "qrels"))


def _discover_vidore_v3_datasets(vidore_base: str) -> List[Path]:
    base = Path(vidore_base)
    if not base.is_dir():
        raise FileNotFoundError(
            f"ViDoRe v3 dataset root does not exist: {base}. "
            f"Download the collection from {VIDORE_V3_COLLECTION_URL} "
            f"and pass its local path via --vidore_dir."
        )
    datasets = [path for path in sorted(base.iterdir()) if _is_vidore_v3_dataset_dir(path)]
    if not datasets:
        raise FileNotFoundError(
            f"No ViDoRe v3 datasets found under {base}. Each subdataset must be a "
            f"directory whose name starts with 'vidore_v3' and contains corpus/, "
            f"queries/, qrels/. Source: {VIDORE_V3_COLLECTION_URL}"
        )
    return datasets


def prepare_pyramid_pages(
    index: Dict,
    block_embeddings: np.ndarray,
    horizontal_levels: List[int],
    vertical_levels: List[int],
) -> List[Dict]:
    page_to_indices: Dict[int, List[int]] = {}
    for idx, page_id in enumerate(index["page_ids"].tolist()):
        page_to_indices.setdefault(int(page_id), []).append(idx)

    pages = []
    for page_id in sorted(page_to_indices):
        indices = page_to_indices[page_id]
        metas = [index["block_metas"][idx] for idx in indices]
        pages.append({
            "page_id": int(page_id),
            "indices": np.asarray(indices, dtype=np.int64),
            "metas": metas,
            "embeddings": block_embeddings[indices],
            "start": full_node_index(metas),
            "horizontal_levels": [
                level
                for level in sorted(horizontal_levels)
                if any(meta_type(meta) == "horizontal_band" and node_level(meta) == int(level) for meta in metas)
            ],
            "vertical_levels": [
                level
                for level in sorted(vertical_levels)
                if any(meta_type(meta) == "vertical_column" and node_level(meta) == int(level) for meta in metas)
            ],
        })
    return pages


def _route_candidate_steps(
    pages: List[Dict],
    block_type: str,
    levels: List[int],
) -> List[np.ndarray]:
    """Pack each route level's local node indices while preserving page order."""
    steps: List[np.ndarray] = []
    for level in sorted(levels):
        candidates_by_page = [
            [
                idx
                for idx, meta in enumerate(page["metas"])
                if meta_type(meta) == block_type and node_level(meta) == int(level)
            ]
            for page in pages
        ]
        max_candidates = max((len(candidates) for candidates in candidates_by_page), default=0)
        packed = np.full((len(pages), max_candidates), -1, dtype=np.int64)
        for page_idx, candidates in enumerate(candidates_by_page):
            if candidates:
                packed[page_idx, :len(candidates)] = candidates
        steps.append(packed)
    return steps


def prepare_pyramid_batch_topology(
    pages: List[Dict],
    horizontal_levels: List[int],
    vertical_levels: List[int],
) -> Dict:
    """Precompute query-independent topology for TMR.

    No edge weights are stored: TMR selects views at each scale by pure
    cosine ``argmax`` over the candidate set, with no edge / lambda term.
    """
    num_pages = len(pages)
    max_nodes = max((len(page["indices"]) for page in pages), default=0)
    block_indices = np.zeros((num_pages, max_nodes), dtype=np.int64)
    node_mask = np.zeros((num_pages, max_nodes), dtype=bool)
    horizontal_node_mask = np.zeros((num_pages, max_nodes), dtype=bool)
    vertical_node_mask = np.zeros((num_pages, max_nodes), dtype=bool)
    starts = np.zeros(num_pages, dtype=np.int64)

    for page_idx, page in enumerate(pages):
        num_nodes = len(page["indices"])
        block_indices[page_idx, :num_nodes] = page["indices"]
        node_mask[page_idx, :num_nodes] = True
        starts[page_idx] = int(page["start"])
        for idx, meta in enumerate(page["metas"]):
            bt = meta_type(meta)
            if bt == "horizontal_band":
                horizontal_node_mask[page_idx, idx] = True
            elif bt == "vertical_column":
                vertical_node_mask[page_idx, idx] = True

    full_page_node_mask = np.zeros((num_pages, max_nodes), dtype=bool)
    if num_pages > 0:
        full_page_node_mask[np.arange(num_pages), starts] = True

    return {
        "page_ids": np.asarray([page["page_id"] for page in pages], dtype=np.int64),
        "block_indices": block_indices,
        "node_mask": node_mask,
        "horizontal_node_mask": horizontal_node_mask,
        "vertical_node_mask": vertical_node_mask,
        "full_page_node_mask": full_page_node_mask,
        "starts": starts,
        "horizontal_steps": _route_candidate_steps(pages, "horizontal_band", horizontal_levels),
        "vertical_steps": _route_candidate_steps(pages, "vertical_column", vertical_levels),
    }


def _batch_route_scores(
    local_scores: np.ndarray,
    topology: Dict,
    route_steps: List[np.ndarray],
) -> np.ndarray:
    """Evaluate one axial TMR route (horizontal or vertical) for all queries.

    TMR per the paper: at each scale ℓ_k, independently pick the view with
    the highest cosine similarity to the query. There is no edge weight,
    no lambda mixing term, and no greedy-walk dependency across scales —
    each level's argmax is computed in isolation.

    The evidence route starts at the full-page node and accumulates one
    selected view per scale. RouteScore = max(path) + mean(path) + s_full.
    """
    batch_size, num_pages, _max_nodes = local_scores.shape
    batch_grid = np.arange(batch_size, dtype=np.int64)[:, None]
    page_grid = np.arange(num_pages, dtype=np.int64)[None, :]
    starts = topology["starts"][None, :]
    full_scores = local_scores[batch_grid, page_grid, starts]
    path_sum = full_scores.copy()
    path_max = full_scores.copy()
    path_count = np.ones((batch_size, num_pages), dtype=np.int32)

    for packed_candidates in route_steps:
        if packed_candidates.shape[1] == 0:
            continue
        valid_candidates = packed_candidates >= 0
        pages_with_candidates = np.any(valid_candidates, axis=1)
        if not np.any(pages_with_candidates):
            continue

        safe_candidates = np.maximum(packed_candidates, 0)
        candidate_scores = local_scores[
            batch_grid[:, :, None],
            page_grid[:, :, None],
            safe_candidates[None, :, :],
        ]

        # TMR: pure argmax over candidate cosine scores. Mask invalid slots
        # with -inf so argmax never picks them.
        candidate_scores = np.where(
            valid_candidates[None, :, :], candidate_scores, -np.inf
        )
        best_positions = np.argmax(candidate_scores, axis=2)
        chosen_nodes = safe_candidates[page_grid, best_positions]
        chosen_scores = local_scores[batch_grid, page_grid, chosen_nodes]

        update_mask = np.broadcast_to(pages_with_candidates[None, :], chosen_scores.shape)
        path_sum = np.where(update_mask, path_sum + chosen_scores, path_sum)
        path_max = np.where(update_mask, np.maximum(path_max, chosen_scores), path_max)
        path_count += update_mask.astype(np.int32)

    path_mean = (path_sum / path_count.astype(np.float32)).astype(np.float32, copy=False)
    return (
        path_max.astype(np.float64)
        + path_mean.astype(np.float64)
        + full_scores.astype(np.float64)
    )


def pyramid_page_scores_batch(
    block_scores: np.ndarray,
    topology: Dict,
) -> np.ndarray:
    """TMR page-score aggregation. Returns shape (batch, num_pages).

    Runs both the horizontal and vertical routes and aggregates with ``max``.
    """
    # np.take keeps the node dimension contiguous; advanced indexing here
    # would put the query dimension innermost and change float32 reduction order.
    local_scores = np.take(block_scores, topology["block_indices"], axis=1)

    horizontal_scores = _batch_route_scores(
        local_scores,
        topology,
        topology["horizontal_steps"],
    )
    vertical_scores = _batch_route_scores(
        local_scores,
        topology,
        topology["vertical_steps"],
    )
    return np.maximum(horizontal_scores, vertical_scores)


class ChunkingVDRPipeline:
    """Build, persist, and load the axial-pyramid page-block embedding cache."""

    def __init__(
        self,
        *,
        evaluator: ChunkingVDREvaluator,
        levels: List[int],
        cache_dir: str,
        model_name: str,
        batch_size: int,
        horizontal_levels: List[int],
        vertical_levels: List[int],
        base_index_model_name: Optional[str] = None,
        adapter_reuse_batch_size: int = 4096,
    ) -> None:
        self.evaluator = evaluator
        self.levels = levels
        self.cache_dir = cache_dir
        self.model_name = model_name
        self.batch_size = batch_size
        self.horizontal_levels = sorted(horizontal_levels)
        self.vertical_levels = sorted(vertical_levels)
        self.base_index_model_name = base_index_model_name
        if adapter_reuse_batch_size <= 0:
            raise ValueError("adapter_reuse_batch_size must be positive")
        self.adapter_reuse_batch_size = adapter_reuse_batch_size

    def _load_corpus(self, dataset_path: str) -> pd.DataFrame:
        return self.evaluator._load_corpus(dataset_path)

    def _load_queries(self, dataset_path: str) -> pd.DataFrame:
        return self.evaluator._load_queries(dataset_path)

    def _load_qrels(self, dataset_path: str) -> pd.DataFrame:
        return self.evaluator._load_qrels(dataset_path)

    def _extract_image(self, raw) -> Image.Image:
        image_bytes = self.evaluator._extract_image_bytes(raw)
        return self.evaluator._image_bytes_to_pil(image_bytes)

    def _index_dir(self, dataset_name: str) -> Path:
        level_part = split_config_label(self.levels, self.horizontal_levels, self.vertical_levels)
        path = (
            Path(self.cache_dir)
            / "chunking_vdr"
            / dataset_name
            / self.model_name
            / "split_hybrid"
            / level_part
        )
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _index_path(self, dataset_name: str) -> Path:
        return self._index_dir(dataset_name) / "page_blocks.pkl"

    def _index_path_for_model(self, dataset_name: str, model_name: str) -> Path:
        level_part = split_config_label(self.levels, self.horizontal_levels, self.vertical_levels)
        return (
            Path(self.cache_dir)
            / "chunking_vdr"
            / dataset_name
            / model_name
            / "split_hybrid"
            / level_part
            / "page_blocks.pkl"
        )

    def _materialize_from_base_index(self, dataset_name: str, target_index_path: Path) -> bool:
        """Build an adapter index from a matching cached base-model index."""
        if not self.base_index_model_name or self.base_index_model_name == self.model_name:
            return False
        adapter = getattr(self.evaluator, "adapter", None)
        adapter_apply = getattr(self.evaluator, "adapter_apply", "none")
        if adapter is None:
            return False

        source_path = self._index_path_for_model(dataset_name, self.base_index_model_name)
        if not source_path.is_file():
            return False
        try:
            with source_path.open("rb") as f:
                source = pickle.load(f)
        except (OSError, pickle.PickleError, EOFError, ValueError, TypeError):
            return False
        expected_split = split_config_label(self.levels, self.horizontal_levels, self.vertical_levels)
        required_fields = {"page_ids", "block_embeddings", "block_metas"}
        if (
            source.get("format") != "chunking-vdr-v1"
            or source.get("split_mode") != "hybrid"
            or source.get("split_config") != expected_split
            or not required_fields.issubset(source)
        ):
            return False

        base_embeddings = np.asarray(source["block_embeddings"])
        if (
            base_embeddings.ndim != 2
            or base_embeddings.shape[0] == 0
            or len(source["page_ids"]) != base_embeddings.shape[0]
            or len(source["block_metas"]) != base_embeddings.shape[0]
        ):
            return False
        expected_dim = getattr(getattr(adapter, "config", None), "embedding_dim", None)
        if expected_dim is not None and int(expected_dim) != int(base_embeddings.shape[1]):
            print(
                f"  Base index reuse skipped: adapter_dim={expected_dim}, "
                f"base_index_dim={base_embeddings.shape[1]}",
                flush=True,
            )
            return False

        total = int(base_embeddings.shape[0])
        reuse_start = time.time()
        print(
            f"  Fast adapter cache reuse: source={source_path}, blocks={total}, "
            f"adapter_batch_size={self.adapter_reuse_batch_size}",
            flush=True,
        )
        if adapter_apply in {"both", "doc"}:
            adapted_chunks: List[np.ndarray] = []
            for start in range(0, total, self.adapter_reuse_batch_size):
                end = min(start + self.adapter_reuse_batch_size, total)
                input_embeddings = [
                    np.asarray(embedding, dtype=np.float32)
                    for embedding in base_embeddings[start:end]
                ]
                adapted = self.evaluator._apply_adapter(input_embeddings)
                if any(embedding is None for embedding in adapted):
                    raise RuntimeError(f"Adapter returned an empty embedding while reusing {source_path}")
                adapted_chunks.append(
                    normalize_embeddings(np.stack(adapted)).astype(np.float16)
                )
                print(
                    f"  Applying adapter to base cache: blocks={end}/{total}, "
                    f"elapsed={format_duration(time.time() - reuse_start)}",
                    flush=True,
                )
            block_embeddings = np.concatenate(adapted_chunks, axis=0)
        else:
            block_embeddings = base_embeddings.astype(np.float16, copy=True)

        payload = dict(source)
        payload.update({
            "block_embeddings": block_embeddings,
            "embedding_dim": int(block_embeddings.shape[-1]),
            "model_name": self.model_name,
            "reused_blocks": total,
            "base_index_reuse": True,
            "base_index_source": str(source_path),
            "base_index_source_dtype": str(base_embeddings.dtype),
        })
        target_index_path.parent.mkdir(parents=True, exist_ok=True)
        with target_index_path.open("wb") as f:
            pickle.dump(payload, f)
        print(
            f"  Fast adapter cache complete: blocks={total}, "
            f"elapsed={format_duration(time.time() - reuse_start)} -> {target_index_path}",
            flush=True,
        )
        return True

    def has_index(self, dataset_name: str) -> bool:
        return self._index_path(dataset_name).is_file()

    def _find_partial_reuse_indexes(self, dataset_name: str, target_index_path: Path) -> List[Tuple[Path, Dict]]:
        dataset_root = Path(self.cache_dir) / "chunking_vdr" / dataset_name
        search_root = dataset_root / self.model_name
        candidate_pattern = "split_hybrid/*/page_blocks.pkl"
        if not search_root.is_dir():
            return []

        sources: List[Tuple[int, Path, Dict]] = []
        for candidate in sorted(search_root.glob(candidate_pattern)):
            if candidate.resolve() == target_index_path.resolve():
                continue
            try:
                with candidate.open("rb") as f:
                    payload = pickle.load(f)
            except (OSError, pickle.PickleError, EOFError, ValueError, TypeError):
                continue
            if payload.get("format") != "chunking-vdr-v1":
                continue
            if payload.get("split_mode") != "hybrid":
                continue
            if str(payload.get("model_name", "")) != str(self.model_name):
                continue
            if int(payload.get("embedding_dim", 0)) <= 0:
                continue
            if "page_ids" not in payload or "block_embeddings" not in payload or "block_metas" not in payload:
                continue
            score = int(payload.get("num_blocks", len(payload.get("block_metas", []))))
            sources.append((score, candidate, payload))
        sources.sort(key=lambda item: item[0], reverse=True)
        return [(candidate, payload) for _score, candidate, payload in sources]

    @staticmethod
    def _build_partial_reuse_lookup(sources: List[Tuple[Path, Dict]]) -> Dict[Tuple[int, Tuple], np.ndarray]:
        lookup: Dict[Tuple[int, Tuple], np.ndarray] = {}
        for _path, payload in sources:
            page_ids = np.asarray(payload["page_ids"], dtype=np.int64)
            embeddings = np.asarray(payload["block_embeddings"])
            metas = payload["block_metas"]
            for idx, (page_id, meta) in enumerate(zip(page_ids.tolist(), metas)):
                key = page_block_cache_key(int(page_id), meta)
                if key not in lookup:
                    lookup[key] = embeddings[idx]
        return lookup

    def index_dataset(self, dataset_path: str, overwrite: bool = False) -> None:
        dataset_name = Path(dataset_path).name
        print(f"\n{'=' * 60}")
        print(f"ChunkingVDR indexing: {dataset_name}")
        print(f"{'=' * 60}")
        index_path = self._index_path(dataset_name)
        if index_path.is_file() and not overwrite:
            print(f"  Index already exists, skipping: {index_path}")
            return
        if self._materialize_from_base_index(dataset_name, index_path):
            return

        reuse_lookup: Dict[Tuple[int, Tuple], np.ndarray] = {}
        reuse_sources = self._find_partial_reuse_indexes(dataset_name, index_path)
        if reuse_sources:
            reuse_lookup = self._build_partial_reuse_lookup(reuse_sources)
            print(
                f"  Partial hybrid block reuse enabled: sources={len(reuse_sources)}, "
                f"cached_unique_blocks={len(reuse_lookup)}, "
                f"largest_source={reuse_sources[0][0]}",
                flush=True,
            )

        corpus_df = self._load_corpus(dataset_path)
        print(f"  Corpus pages: {len(corpus_df)}")
        if corpus_df.empty:
            print("  Empty corpus, skipping.")
            return

        import gc

        rows = [row for _, row in corpus_df.iterrows()]
        page_ids: List[int] = []
        block_embeddings: List[np.ndarray] = []
        block_metas: List[Dict] = []
        pending_images: List[Image.Image] = []
        pending_page_ids: List[int] = []
        pending_metas: List[Dict] = []
        skipped = 0
        total_pages = len(rows)
        index_start_time = time.time()
        last_index_print_time = index_start_time
        encoded_batches = 0
        reused_blocks = 0
        print(
            f"  Building page blocks: pages=0/{total_pages}, "
            f"levels={self.levels}, "
            f"horizontal={self.horizontal_levels}, vertical={self.vertical_levels}, "
            f"elapsed=0s, eta=unknown",
            flush=True,
        )

        def flush_pending() -> None:
            nonlocal encoded_batches
            if not pending_images:
                return
            encoded_batches += 1
            batch_start_time = time.time()
            print(
                f"  Encoding image blocks without tqdm: batch={encoded_batches}, "
                f"blocks={len(pending_images)}",
                flush=True,
            )
            embeddings = self.evaluator.encode_images(pending_images)
            valid_embs, valid_ids, valid_metas = [], [], []
            for emb, page_id, meta in zip(embeddings, pending_page_ids, pending_metas):
                if emb is None:
                    continue
                valid_embs.append(emb)
                valid_ids.append(page_id)
                valid_metas.append(meta)
            if valid_embs:
                embs = normalize_embeddings(np.stack(valid_embs))
                block_embeddings.append(embs.astype(np.float16))
                page_ids.extend(valid_ids)
                block_metas.extend(valid_metas)
            pending_images.clear()
            pending_page_ids.clear()
            pending_metas.clear()
            if encoded_batches % 50 == 0:
                gc.collect()
            print(
                f"  Encoding image blocks complete: batch={encoded_batches}, "
                f"encoded_total={len(page_ids)}, elapsed={format_duration(time.time() - batch_start_time)}",
                flush=True,
            )

        for page_idx, row in enumerate(rows, start=1):
            try:
                page = self._extract_image(row["image"])
                corpus_id = int(row["corpus_id"])
                crops, metas = crop_hybrid_page_blocks(
                    page,
                    horizontal_levels=self.horizontal_levels,
                    vertical_levels=self.vertical_levels,
                )
            except (TypeError, KeyError, OSError, ValueError):
                skipped += 1
                if should_print_progress(page_idx, total_pages, index_start_time, last_index_print_time, step=50):
                    now = time.time()
                    elapsed_text, eta_text, finish_at = progress_timing(page_idx, total_pages, index_start_time, now)
                    print(
                        f"  Building page blocks: pages={page_idx}/{total_pages}, "
                        f"blocks_encoded={len(page_ids)}, pending={len(pending_images)}, skipped={skipped}, "
                        f"elapsed={elapsed_text}, eta={eta_text}, finish_at={finish_at}",
                        flush=True,
                    )
                    last_index_print_time = now
                continue
            for crop, meta in zip(crops, metas):
                meta = dict(meta)
                meta["corpus_id"] = corpus_id
                cached_embedding = reuse_lookup.get(page_block_cache_key(corpus_id, meta))
                if cached_embedding is not None:
                    block_embeddings.append(np.asarray(cached_embedding, dtype=np.float16)[None, :])
                    page_ids.append(corpus_id)
                    block_metas.append(meta)
                    reused_blocks += 1
                    continue
                pending_images.append(crop)
                pending_page_ids.append(corpus_id)
                pending_metas.append(meta)
            if len(pending_images) >= self.batch_size:
                flush_pending()
            if should_print_progress(page_idx, total_pages, index_start_time, last_index_print_time, step=50):
                now = time.time()
                elapsed_text, eta_text, finish_at = progress_timing(page_idx, total_pages, index_start_time, now)
                print(
                    f"  Building page blocks: pages={page_idx}/{total_pages}, "
                    f"blocks_encoded={len(page_ids)}, reused={reused_blocks}, "
                    f"pending={len(pending_images)}, skipped={skipped}, "
                    f"elapsed={elapsed_text}, eta={eta_text}, finish_at={finish_at}",
                    flush=True,
                )
                last_index_print_time = now
        flush_pending()
        final_elapsed_text, _final_eta_text, final_finish_at = progress_timing(
            total_pages,
            total_pages,
            index_start_time,
            time.time(),
        )
        print(
            f"  Building page blocks complete: pages={total_pages}/{total_pages}, "
            f"blocks_encoded={len(page_ids)}, reused={reused_blocks}, skipped={skipped}, "
            f"elapsed={final_elapsed_text}, finish_at={final_finish_at}",
            flush=True,
        )

        if not block_embeddings:
            raise RuntimeError(f"No page block embeddings were encoded for {dataset_name}")
        embeddings = np.concatenate(block_embeddings, axis=0)
        payload = {
            "format": "chunking-vdr-v1",
            "dataset": dataset_name,
            "levels": self.levels,
            "split_mode": "hybrid",
            "split_config": split_config_label(self.levels, self.horizontal_levels, self.vertical_levels),
            "hybrid_horizontal_levels": self.horizontal_levels,
            "hybrid_vertical_levels": self.vertical_levels,
            "page_ids": np.array(page_ids, dtype=np.int64),
            "block_embeddings": embeddings,
            "block_metas": block_metas,
            "embedding_dim": int(embeddings.shape[-1]),
            "num_pages": int(len(set(page_ids))),
            "num_blocks": int(embeddings.shape[0]),
            "skipped_pages": int(skipped),
            "reused_blocks": int(reused_blocks),
            "model_name": self.model_name,
        }
        with index_path.open("wb") as f:
            pickle.dump(payload, f)
        print(
            f"  Saved ChunkingVDR index: pages={payload['num_pages']}, "
            f"blocks={payload['num_blocks']}, skipped={skipped} -> {index_path}"
        )

    def load_index(self, dataset_name: str) -> Dict:
        index_path = self._index_path(dataset_name)
        if not index_path.is_file():
            raise FileNotFoundError(f"ChunkingVDR index not found: {index_path}")
        with index_path.open("rb") as f:
            payload = pickle.load(f)
        payload["block_embeddings"] = normalize_embeddings(payload["block_embeddings"].astype(np.float32))
        payload["page_ids"] = np.asarray(payload["page_ids"], dtype=np.int64)
        return payload


class ChunkingVDRAxialPipeline(ChunkingVDRPipeline):
    """Index ViDoRe v3 pages into axial pyramid blocks and score with TMR."""

    def __init__(
        self,
        *,
        evaluator: ChunkingVDREvaluator,
        levels: List[int],
        cache_dir: str,
        model_name: str,
        batch_size: int,
        horizontal_levels: List[int],
        vertical_levels: List[int],
        base_index_model_name: Optional[str] = None,
        adapter_reuse_batch_size: int = 4096,
    ) -> None:
        super().__init__(
            evaluator=evaluator,
            levels=levels,
            cache_dir=cache_dir,
            model_name=model_name,
            batch_size=batch_size,
            horizontal_levels=horizontal_levels,
            vertical_levels=vertical_levels,
            base_index_model_name=base_index_model_name,
            adapter_reuse_batch_size=adapter_reuse_batch_size,
        )
        self.pyramid_horizontal_levels = sorted(horizontal_levels)
        self.pyramid_vertical_levels = sorted(vertical_levels)

    def index_all(self, vidore_base: str, overwrite: bool = False) -> None:
        for dataset_path in _discover_vidore_v3_datasets(vidore_base):
            self.index_dataset(str(dataset_path), overwrite=overwrite)

    def evaluate_all(self, vidore_base: str, num_samples: int = 0, score_batch_size: int = 65536) -> List[Dict]:
        results = []
        for dataset_path in _discover_vidore_v3_datasets(vidore_base):
            result = self.evaluate_dataset(
                str(dataset_path),
                num_samples=num_samples,
                score_batch_size=score_batch_size,
            )
            if result:
                results.append(result)
        return results

    def evaluate_dataset(self, dataset_path: str, num_samples: int = 0, score_batch_size: int = 65536) -> Dict:
        dataset_name = Path(dataset_path).name
        print(f"\n{'=' * 60}")
        print(f"Axial Page-Pyramid (TMR) evaluating: {dataset_name}")
        print(f"{'=' * 60}")
        index = self.load_index(dataset_name)
        block_embeddings = index["block_embeddings"]
        pages = prepare_pyramid_pages(
            index,
            block_embeddings,
            self.pyramid_horizontal_levels,
            self.pyramid_vertical_levels,
        )
        num_pages = len(pages)
        topology_start = time.time()
        topology = prepare_pyramid_batch_topology(
            pages,
            self.pyramid_horizontal_levels,
            self.pyramid_vertical_levels,
        )
        topology_elapsed = time.time() - topology_start
        del pages
        print(
            f"  Precomputed page topology: pages={num_pages}, "
            f"max_nodes={topology['block_indices'].shape[1]}, "
            f"elapsed={format_duration(topology_elapsed)}",
            flush=True,
        )

        queries_df = self._load_queries(dataset_path)
        qrels_df = self._load_qrels(dataset_path)
        if num_samples > 0:
            queries_df = queries_df[:num_samples]
            qrels_df = qrels_df[qrels_df["query_id"].isin(queries_df["query_id"])]

        print(f"  Index pages: {num_pages}, blocks: {index['num_blocks']}")
        print(f"  Queries: {len(queries_df)}")
        print(f"  Qrels: {len(qrels_df)}")
        print(
            f"  Pyramid config: h={self.pyramid_horizontal_levels}, "
            f"v={self.pyramid_vertical_levels}",
            flush=True,
        )
        if len(queries_df) == 0:
            return {}

        qrels_lookup: Dict[int, Dict[int, float]] = {}
        for _, row in qrels_df.iterrows():
            qrels_lookup.setdefault(int(row["query_id"]), {})[int(row["corpus_id"])] = float(row["score"])

        query_texts = [str(row["query"]) for _, row in queries_df.iterrows()]
        query_ids = [int(row["query_id"]) for _, row in queries_df.iterrows()]
        query_encode_start = time.time()
        print(f"  Encoding queries without tqdm: queries={len(query_texts)}", flush=True)
        query_embs = self.evaluator.encode_queries(query_texts)
        query_encode_elapsed = time.time() - query_encode_start
        print(
            f"  Encoding queries complete: queries={len(query_texts)}, "
            f"elapsed={format_duration(query_encode_elapsed)}",
            flush=True,
        )
        query_embs = [
            emb / max(float(np.linalg.norm(emb)), 1e-12) if emb is not None else None
            for emb in query_embs
        ]

        ks = [1, 3, 5, 10, 20]
        ndcg_sums = {k: 0.0 for k in ks}
        recall_sums = {k: 0.0 for k in ks}
        mrr_sum = 0.0
        total = 0
        eval_start_time = time.time()
        last_eval_print_time = eval_start_time
        total_queries = len(query_ids)
        print(
            f"  Axial pyramid evaluating: queries=0/{total_queries}, "
            f"pages={num_pages}, blocks={block_embeddings.shape[0]}, "
            f"query_batch_size={self.batch_size}, score_batch_size={score_batch_size}",
            flush=True,
        )

        for batch_start in range(0, total_queries, self.batch_size):
            batch_end = min(batch_start + self.batch_size, total_queries)
            valid_items = []
            for query_idx in range(batch_start + 1, batch_end + 1):
                qid = query_ids[query_idx - 1]
                qemb = query_embs[query_idx - 1]
                if qemb is None or qid not in qrels_lookup:
                    continue
                valid_items.append((query_idx, qid, qemb))

            if valid_items:
                qemb_batch = np.stack(
                    [item[2].astype(np.float32, copy=False) for item in valid_items],
                    axis=0,
                )
                all_scores_batch = score_all_blocks_batch(block_embeddings, qemb_batch, score_batch_size)
                page_scores_batch = pyramid_page_scores_batch(
                    all_scores_batch,
                    topology,
                )

                for page_score_row, (_query_idx, qid, _qemb) in zip(page_scores_batch, valid_items):
                    ranking = np.argsort(-page_score_row, kind="stable")
                    ranked_page_ids = topology["page_ids"][ranking].tolist()
                    relevances = [qrels_lookup[qid].get(pid, 0) for pid in ranked_page_ids]

                    for k in ks:
                        ndcg_sums[k] += VidoreEvaluator._compute_ndcg(relevances, k)
                        recall_sums[k] += VidoreEvaluator._compute_recall(relevances, k)
                    mrr_sum += VidoreEvaluator._compute_mrr(relevances)
                    total += 1

            if should_print_progress(batch_end, total_queries, eval_start_time, last_eval_print_time, step=self.batch_size):
                now = time.time()
                print(
                    f"  Axial pyramid evaluating: queries={batch_end}/{total_queries}, "
                    f"evaluated={total}, skipped={batch_end - total}, "
                    f"batch_valid={len(valid_items)}, elapsed={format_duration(now - eval_start_time)}",
                    flush=True,
                )
                last_eval_print_time = now

        print(
            f"  Axial pyramid evaluating complete: queries={total_queries}/{total_queries}, "
            f"evaluated={total}, skipped={total_queries - total}, "
            f"elapsed={format_duration(time.time() - eval_start_time)}",
            flush=True,
        )

        score_elapsed = time.time() - eval_start_time
        total_inference_elapsed = query_encode_elapsed + score_elapsed
        avg_query_ms = (total_inference_elapsed / total * 1000.0) if total > 0 else 0.0
        throughput_qps = (total / total_inference_elapsed) if total_inference_elapsed > 0 else 0.0

        results = {
            "dataset": dataset_name,
            "total_queries": int(total),
            "total_corpus": int(num_pages),
            "total_blocks": int(index["num_blocks"]),
            "blocks_per_page_avg": float(index["num_blocks"] / max(num_pages, 1)),
            "mrr": float(mrr_sum / total) if total > 0 else 0.0,
            "timing": {
                "encode_time_sec": float(query_encode_elapsed),
                "score_time_sec": float(score_elapsed),
                "total_inference_time_sec": float(total_inference_elapsed),
                "avg_query_time_ms": float(avg_query_ms),
                "throughput_qps": float(throughput_qps),
            },
        }
        for k in ks:
            results[f"ndcg@{k}"] = float(ndcg_sums[k] / total) if total > 0 else 0.0
            results[f"recall@{k}"] = float(recall_sums[k] / total) if total > 0 else 0.0
        return results


FRENCH_DATASETS = {"vidore_v3_energy", "vidore_v3_finance_fr", "vidore_v3_physics"}


def _dataset_lang(name: str) -> str:
    return "fr" if name in FRENCH_DATASETS else "en"


def _group_avg(results: List[Dict], ks: List[int]) -> Dict:
    if not results:
        return {}
    avg = {}
    for metric in ["ndcg", "recall"]:
        for k in ks:
            avg[f"{metric}@{k}"] = sum(r[f"{metric}@{k}"] for r in results) / len(results)
    avg["mrr"] = sum(r["mrr"] for r in results) / len(results)
    avg["num_datasets"] = len(results)
    return avg


def save_results(all_results: List[Dict], output_path: str, model_info: Dict):
    ks = [1, 3, 5, 10, 20]
    en_results = [r for r in all_results if _dataset_lang(r["dataset"]) == "en"]
    fr_results = [r for r in all_results if _dataset_lang(r["dataset"]) == "fr"]

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    save_data = {
        "timestamp": datetime.now().isoformat(),
        "model_info": model_info,
        "datasets": all_results,
        "english_avg": _group_avg(en_results, ks),
        "french_avg": _group_avg(fr_results, ks),
        "all_avg": _group_avg(all_results, ks),
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(save_data, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to: {output_path}")
    md_path = Path(output_path).with_suffix(".md")
    _save_md_report(all_results, en_results, fr_results, md_path, model_info)


def load_existing_results(output_path: str) -> List[Dict]:
    path = Path(output_path)
    if not path.exists():
        return []
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError:
        print(f"Warning: cannot parse existing result file, starting fresh: {path}")
        return []
    return data.get("datasets", [])


def merge_dataset_results(existing: List[Dict], new_results: List[Dict]) -> List[Dict]:
    merged = {r["dataset"]: r for r in existing if r}
    for result in new_results:
        if result:
            merged[result["dataset"]] = result
    return [merged[name] for name in sorted(merged)]


def _md_avg_section(title: str, results: List[Dict], ks: List[int], lines: list):
    if not results:
        return
    avg = _group_avg(results, ks)
    lines += [
        "", f"## {title}", "",
        "| Metric | " + " | ".join(f"@{k}" for k in ks) + " | MRR |",
        "|--------|" + "|".join("------:" for _ in ks) + "|------:|",
    ]
    for metric in ["ndcg", "recall"]:
        vals = " | ".join(f"{avg[f'{metric}@{k}']:.4f}" for k in ks)
        lines.append(f"| {metric.upper()} | {vals} | {avg['mrr']:.4f} |" if metric == "recall"
                     else f"| {metric.upper()} | {vals} | |")
    lines.append(f"| MRR | {' | '.join('' for _ in ks)} | {avg['mrr']:.4f} |")


def _save_md_report(all_results: List[Dict], en_results: List[Dict],
                    fr_results: List[Dict], md_path: Path, model_info: Dict):
    model_name = model_info.get("model_name", "unknown")
    model_type = model_info.get("model_type", "unknown")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ks = [1, 3, 5, 10, 20]

    lines = [
        "# Vidore Evaluation Report", "",
        f"- **Model**: {model_name} ({model_type})",
        f"- **Date**: {timestamp}", "",
        "## Per-Dataset Results", "",
        "| Dataset | Lang | Queries | Corpus | "
        + " | ".join(f"NDCG@{k}" for k in ks)
        + " | " + " | ".join(f"Recall@{k}" for k in ks)
        + " | MRR |",
        "|---------|------|--------:|-------:|"
        + "|".join("------:" for _ in ks)
        + "|" + "|".join("------:" for _ in ks)
        + "|------:|",
    ]
    for r in all_results:
        lang = _dataset_lang(r["dataset"])
        ndcg_vals = " | ".join(f"{r[f'ndcg@{k}']:.4f}" for k in ks)
        recall_vals = " | ".join(f"{r[f'recall@{k}']:.4f}" for k in ks)
        lines.append(
            f"| {r['dataset']} | {lang} | {r['total_queries']} | {r['total_corpus']} "
            f"| {ndcg_vals} | {recall_vals} | {r['mrr']:.4f} |"
        )

    if len(en_results) > 1:
        _md_avg_section("English Datasets Average", en_results, ks, lines)
    if len(fr_results) > 1:
        _md_avg_section("French Datasets Average", fr_results, ks, lines)
    if len(all_results) > 1:
        _md_avg_section("All Datasets Average", all_results, ks, lines)

    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report saved to: {md_path}")


def _print_avg(label: str, results: List[Dict], ks: List[int]):
    if not results:
        return
    avg = _group_avg(results, ks)
    print(f"\n{'='*60}")
    print(f"{label} ({len(results)} datasets)")
    print(f"{'Metric':<12}" + "".join(f"{'@'+str(k):>8}" for k in ks) + f"{'MRR':>8}")
    print("-" * (12 + 8 * len(ks) + 8))
    for metric in ["ndcg", "recall"]:
        print(f"{metric.upper():<12}" + "".join(
            f"{avg[f'{metric}@{k}']:>8.4f}" for k in ks) + (f"{avg['mrr']:>8.4f}" if metric == "recall" else f"{'':>8}"))
    print(f"{'MRR':<12}" + "".join(f"{'':>8}" for _ in ks) + f"{avg['mrr']:>8.4f}")
    print(f"{'='*60}")


def print_results(all_results: List[Dict]):
    ks = [1, 3, 5, 10, 20]
    for r in all_results:
        lang = _dataset_lang(r["dataset"])
        print(f"\n{'='*60}")
        print(f"Dataset: {r['dataset']} [{lang.upper()}]")
        print(f"Queries: {r['total_queries']}, Corpus: {r['total_corpus']}")
        print(f"{'Metric':<12}" + "".join(f"{'@'+str(k):>8}" for k in ks) + f"{'MRR':>8}")
        print("-" * (12 + 8 * len(ks) + 8))
        print(f"{'NDCG':<12}" + "".join(f"{r[f'ndcg@{k}']:>8.4f}" for k in ks) + f"{'':>8}")
        print(f"{'Recall':<12}" + "".join(f"{r[f'recall@{k}']:>8.4f}" for k in ks) + f"{r['mrr']:>8.4f}")

    if len(all_results) > 1:
        en_results = [r for r in all_results if _dataset_lang(r["dataset"]) == "en"]
        fr_results = [r for r in all_results if _dataset_lang(r["dataset"]) == "fr"]
        _print_avg("English Datasets Average", en_results, ks)
        _print_avg("French Datasets Average", fr_results, ks)
        _print_avg("All Datasets Average", all_results, ks)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=(
            "ChunkingVDR inference "
            "for ViDoRe v3. Dataset: " + VIDORE_V3_COLLECTION_URL
        ),
    )
    parser.add_argument("--mode", choices=["index", "eval", "index_eval"], default="index_eval",
                        help="index: build block index only; eval: evaluate only; index_eval: both.")
    parser.add_argument("--model", type=str, default="",
                        help="Path to the Qwen3-VL-Embedding (or compatible) model directory.")
    parser.add_argument("--adapter_path", type=str, default="reproducibility/weights/ChunkingVDR-8b_Adapter/adapter.pt",
                        help="Optional residual MLP adapter.pt from the training pipeline. Empty = base embeddings.")
    parser.add_argument("--adapters", nargs="*", default=[],
                        help="Optional ms-swift LoRA adapter path(s).")
    parser.add_argument("--model_type", type=str, default="qwen3_vl_emb")
    parser.add_argument("--model_name", type=str, default=None,
                        help="Override the cached-model identity string (otherwise derived from adapter/model).")
    parser.add_argument(
        "--vidore_dir", type=str, default="",
        help=f"Local root of ViDoRe v3 subdatasets. Download from {VIDORE_V3_COLLECTION_URL}.",
    )
    parser.add_argument("--dataset", type=str, default="",
                        help="Evaluate/index a single v3 subdataset (directory name under --vidore_dir). Empty = all.")
    parser.add_argument("--levels", type=str, default="1,2,3,4",
                        help="Top-to-bottom split counts recorded in the cache (cosmetic for axial pyramid).")
    parser.add_argument("--pyramid_horizontal_levels", type=str, default="2,3,4",
                        help="Horizontal band counts walked by TMR. Empty string disables the H route.")
    parser.add_argument("--pyramid_vertical_levels", type=str, default="2,3",
                        help="Vertical column counts walked by TMR. Empty string disables the V route.")
    parser.add_argument("--batch_size", type=int, default=128,
                        help="Query batch size for encoding and block scoring.")
    parser.add_argument(
        "--reuse_base_index", action=argparse.BooleanOptionalAction, default=True,
        help="Build adapter page-block caches from a matching base-model cache instead of rerunning the encoder.",
    )
    parser.add_argument("--adapter_reuse_batch_size", type=int, default=4096,
                        help="Adapter batch size when materializing an index from a base-model cache.")
    parser.add_argument("--score_batch_size", type=int, default=128,
                        help="Block vectors scored at once per query batch.")
    parser.add_argument("--cache_dir", type=str, default="./cache/vdb",
                        help="Where to store/load page-block index caches.")
    parser.add_argument("--output_file", type=str, default=None,
                        help="Path for eval_results.json. Default: ./results/vidore/v3/chunkingvdr/eval_results.json")
    parser.add_argument("--times_file", type=str, default=None,
                        help="Path for per-dataset query timing stats. Default: <output_file parent dir>/times.json.")
    parser.add_argument("--num_samples", type=int, default=0,
                        help="Evaluate on the first N queries (0 = all).")
    parser.add_argument("--embedding_dim", type=int, default=4096)
    parser.add_argument("--max_pixels", type=int, default=1310720)
    parser.add_argument("--max_length", type=int, default=8192)
    parser.add_argument("--attn_impl", type=str, default="flash_attn")
    parser.add_argument("--torch_dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--device_map", type=str, default="auto")
    parser.add_argument("--adapter_device", type=str, default="cuda:0")
    parser.add_argument("--overwrite_index", action="store_true")
    parser.add_argument("--overwrite_results", action="store_true")
    args = parser.parse_args()
    if args.adapter_reuse_batch_size <= 0:
        parser.error("--adapter_reuse_batch_size must be positive")
    return args


def main() -> None:
    args = _parse_args()

    dataset_arg = args.dataset or None
    if dataset_arg:
        selected_dataset = Path(args.vidore_dir) / dataset_arg
        if not _is_vidore_v3_dataset_dir(selected_dataset):
            raise FileNotFoundError(
                f"Dataset directory is missing or has an invalid ViDoRe v3 layout: "
                f"{selected_dataset}. Source: {VIDORE_V3_COLLECTION_URL}"
            )
        selected_datasets = [selected_dataset]
    else:
        selected_datasets = _discover_vidore_v3_datasets(args.vidore_dir)
    print(
        f"Resolved ViDoRe v3 selection: root={args.vidore_dir}, "
        f"datasets={len(selected_datasets)}\n  "
        + "\n  ".join(path.name for path in selected_datasets),
        flush=True,
    )

    levels = parse_levels(args.levels)
    horizontal_levels = parse_optional_levels(args.pyramid_horizontal_levels)
    vertical_levels = parse_optional_levels(args.pyramid_vertical_levels)
    if not horizontal_levels and not vertical_levels:
        raise ValueError(
            "At least one of --pyramid_horizontal_levels / --pyramid_vertical_levels must be non-empty."
        )
    args.adapter_path = _maybe_resolve_adapter_path(args.adapter_path)
    base_model_name = args.model_name or _default_model_name(args.adapter_path, args, args.model)
    base_encoder_model_name = _default_model_name("", args, args.model)
    base_index_model_name = model_name_with_chunking(
        base_encoder_model_name, levels, horizontal_levels, vertical_levels,
    )
    base_page_model_name = model_name_with_chunking(
        base_model_name, levels, horizontal_levels, vertical_levels,
    )
    cache_split_config = split_config_label(levels, horizontal_levels, vertical_levels)
    adapter_checkpoint_hash = (
        _checkpoint_hash(Path(args.adapter_path)) if args.adapter_path else None
    )

    output_path = (
        Path(args.output_file) if args.output_file
        else Path("results") / "vidore" / "v3" / "chunkingvdr" / "eval_results.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        "Resolved pyramid embedding config:\n"
        f"  adapter_path={args.adapter_path or 'None (base embeddings)'}\n"
        f"  cache_model_name={base_page_model_name}\n"
        f"  reusable_base_index_model={base_index_model_name if args.reuse_base_index else 'disabled'}\n"
        f"  index_split_config={cache_split_config}\n"
        f"  result_output_path={output_path}",
        flush=True,
    )

    evaluator = ChunkingVDREvaluator(
        model=args.model,
        adapter_path=args.adapter_path,
        adapters=args.adapters,
        model_name=base_page_model_name,
        model_type=args.model_type,
        batch_size=args.batch_size,
        cache_dir=args.cache_dir,
        embedding_dim=args.embedding_dim,
        storage="pkl",
        max_pixels=args.max_pixels,
        max_length=args.max_length,
        attn_impl=args.attn_impl,
        torch_dtype=args.torch_dtype,
        device_map=args.device_map,
        adapter_device=args.adapter_device,
    )
    pipeline = ChunkingVDRAxialPipeline(
        evaluator=evaluator,
        levels=levels,
        cache_dir=args.cache_dir,
        model_name=base_page_model_name,
        batch_size=args.batch_size,
        horizontal_levels=horizontal_levels,
        vertical_levels=vertical_levels,
        base_index_model_name=base_index_model_name if args.reuse_base_index else None,
        adapter_reuse_batch_size=args.adapter_reuse_batch_size,
    )

    dataset_path = str(Path(args.vidore_dir) / dataset_arg) if dataset_arg else None

    if args.mode in {"index", "index_eval"}:
        if dataset_arg:
            pipeline.index_dataset(dataset_path, overwrite=args.overwrite_index)
        else:
            pipeline.index_all(args.vidore_dir, overwrite=args.overwrite_index)
        if args.mode == "index":
            print("\nIndexing complete.")
            return

    if dataset_arg:
        all_results = [
            pipeline.evaluate_dataset(dataset_path, num_samples=args.num_samples, score_batch_size=args.score_batch_size)
        ]
    else:
        all_results = pipeline.evaluate_all(
            args.vidore_dir,
            num_samples=args.num_samples,
            score_batch_size=args.score_batch_size,
        )
    all_results = [r for r in all_results if r]
    if not all_results:
        print("No results to save.")
        return

    model_info = {
        "model": args.model,
        "adapter_path": args.adapter_path or None,
        "adapter_checkpoint_hash": adapter_checkpoint_hash,
        "adapter_config": _adapter_config(args.adapter_path),
        "vidore_dir": args.vidore_dir,
        "num_samples": args.num_samples,
        "pyramid_horizontal_levels": horizontal_levels,
        "pyramid_vertical_levels": vertical_levels,
        "embedding_dim": args.embedding_dim,
        "torch_dtype": args.torch_dtype,
    }
    existing_results = [] if args.overwrite_results else load_existing_results(str(output_path))
    merged_results = merge_dataset_results(existing_results, all_results)
    save_results(merged_results, str(output_path), model_info=model_info)
    print_results(merged_results)
    print(f"\nSaved results to: {output_path}")

    times_path = (
        Path(args.times_file) if args.times_file else output_path.parent / "times.json"
    )
    times_payload = {
        "model_name": "chunkingvdr",
        "eval_results_file": str(output_path),
        "per_dataset": {},
        "totals": {},
    }
    total_q = 0
    total_encode = total_score = total_inference = 0.0
    for r in all_results:
        timing = r.get("timing") or {}
        ds_name = r.get("dataset", "?")
        times_payload["per_dataset"][ds_name] = {
            "total_queries": int(r.get("total_queries", 0)),
            "encode_time_sec": float(timing.get("encode_time_sec", 0.0)),
            "score_time_sec": float(timing.get("score_time_sec", 0.0)),
            "total_inference_time_sec": float(timing.get("total_inference_time_sec", 0.0)),
            "avg_query_time_ms": float(timing.get("avg_query_time_ms", 0.0)),
            "throughput_qps": float(timing.get("throughput_qps", 0.0)),
        }
        nq = int(r.get("total_queries", 0))
        enc = float(timing.get("encode_time_sec", 0.0))
        sco = float(timing.get("score_time_sec", 0.0))
        inf = float(timing.get("total_inference_time_sec", enc + sco))
        total_q += nq
        total_encode += enc
        total_score += sco
        total_inference += inf

    times_payload["totals"] = {
        "total_queries": int(total_q),
        "encode_time_sec": float(total_encode),
        "score_time_sec": float(total_score),
        "total_inference_time_sec": float(total_inference),
        "avg_query_time_ms": float(total_inference / total_q * 1000.0) if total_q > 0 else 0.0,
        "throughput_qps": float(total_q / total_inference) if total_inference > 0 else 0.0,
    }
    times_path.parent.mkdir(parents=True, exist_ok=True)
    with times_path.open("w", encoding="utf-8") as f:
        json.dump(times_payload, f, indent=2, ensure_ascii=False)
    print(f"Saved timing stats to: {times_path}")
    print(
        f"  Total queries: {total_q}, avg {times_payload['totals']['avg_query_time_ms']:.2f} ms/query, "
        f"throughput {times_payload['totals']['throughput_qps']:.2f} qps"
    )


if __name__ == "__main__":
    main()
