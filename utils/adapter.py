"""Residual alignment adapter, MN-InfoNCE objective and inference checkpoints."""

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .serialization import atomic_save


@dataclass
class AdapterConfig:
    embedding_dim: int
    hidden_dim: int
    dropout: float = 0.5
    alpha: float = 0.1
    train_alpha: bool = True
    activation: str = "gelu"


class ResidualAlignmentAdapter(nn.Module):
    """Shared alignment: normalize(x + alpha * MLP(LayerNorm(x)))."""

    def __init__(self, config: AdapterConfig):
        super().__init__()
        self.config = config
        activations = {"gelu": nn.GELU, "silu": nn.SiLU, "relu": nn.ReLU}
        if config.activation not in activations:
            raise ValueError(f"Unsupported activation: {config.activation}")
        if config.embedding_dim < 1 or config.hidden_dim < 1:
            raise ValueError("Adapter dimensions must be positive.")
        self.norm = nn.LayerNorm(config.embedding_dim)
        self.mlp = nn.Sequential(
            nn.Linear(config.embedding_dim, config.hidden_dim),
            activations[config.activation](),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.embedding_dim),
        )
        alpha = torch.tensor(float(config.alpha))
        if config.train_alpha:
            self.alpha = nn.Parameter(alpha)
        else:
            self.register_buffer("alpha", alpha)
        # Initially preserve the frozen backbone's representations.
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.normalize(x.float(), dim=-1)
        return F.normalize(x + self.alpha * self.mlp(self.norm(x)), dim=-1)


def score_local_chunks(query, chunks, top_k, score_temperature):
    """Eq. (2): temperature-scaled log of the mean top-K exponentiated scores."""
    if top_k < 1 or score_temperature <= 0:
        raise ValueError("top_k and score_temperature must be positive.")
    if chunks.ndim != 2 or chunks.shape[0] == 0:
        raise ValueError("Each page must contain at least one local chunk.")
    similarities = chunks @ query
    k = min(top_k, similarities.numel())
    top_scores = similarities.topk(k).values
    return score_temperature * (torch.logsumexp(top_scores / score_temperature, dim=0) - math.log(k))


def mn_infonce_loss(adapter, groups, top_k, score_temperature, temperature):
    """Eq. (3); first page is positive, remaining pages are supplied negatives."""
    if not groups or temperature <= 0:
        raise ValueError("MN-InfoNCE needs a nonempty batch and a positive temperature.")
    device = next(adapter.parameters()).device
    queries = adapter(torch.stack([group["query"] for group in groups]).to(device))
    losses, positives, negatives = [], [], []
    for query, group in zip(queries, groups):
        pages = group["pages"]
        if len(pages) < 2:
            raise ValueError("Each query needs a positive page and at least one negative page.")
        lengths = [len(page) for page in pages]
        adapted = adapter(torch.cat(pages).to(device)).split(lengths)
        scores = torch.stack([
            score_local_chunks(query, chunks, top_k, score_temperature) for chunks in adapted
        ])
        target = torch.zeros(1, dtype=torch.long, device=device)
        losses.append(F.cross_entropy((scores / temperature).unsqueeze(0), target))
        positives.append(scores[0].detach())
        negatives.append(scores[1:].mean().detach())
    loss = torch.stack(losses).mean()
    positive = torch.stack(positives).mean().item()
    negative = torch.stack(negatives).mean().item()
    return loss, {"loss": loss.detach().item(), "positive_score": positive,
                  "negative_score": negative, "score_margin": positive - negative}


def export_adapter(adapter, output_dir):
    """Save the FP32 inference checkpoint accepted by infer.py/chunkingvdr.py."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_save({
        "adapter": {key: value.detach().cpu().clone() for key, value in adapter.state_dict().items()},
        "adapter_name": "residual_mlp_adapter",
        "adapter_config": asdict(adapter.config),
    }, output_dir / "adapter.pt")


def read_adapter(path):
    path = Path(path)
    if path.is_dir():
        path = path / "adapter.pt"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("adapter_name") != "residual_mlp_adapter":
        raise ValueError("Expected a residual alignment adapter checkpoint.")
    adapter = ResidualAlignmentAdapter(AdapterConfig(**payload["adapter_config"]))
    adapter.load_state_dict(payload["adapter"])
    return adapter
