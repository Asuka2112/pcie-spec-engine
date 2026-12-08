"""Recurrent multi-token draft head with three target-layer feature taps."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class DraftHead(nn.Module):
    def __init__(self, hidden_size: int, vocab_size: int, token_ids: torch.Tensor, width: int = 256):
        super().__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.width = width
        self.register_buffer("token_ids", token_ids.sort().values.to(dtype=torch.long))
        self.feature_norm = nn.LayerNorm(hidden_size * 3)
        self.feature_fusion = nn.Linear(hidden_size * 3, width, bias=False)
        self.embedding = nn.Embedding(vocab_size, width)
        self.transition = nn.GRUCell(width, width)
        self.state_norm = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, self.token_ids.numel(), bias=False)

    def initial_state(self, features: torch.Tensor) -> torch.Tensor:
        features = features.to(device=self.token_ids.device, dtype=self.feature_fusion.weight.dtype)
        return self.feature_fusion(self.feature_norm(features)).tanh()

    def step(self, state: torch.Tensor, parent_tokens: torch.Tensor):
        state = self.transition(self.embedding(parent_tokens), state)
        return state, self.lm_head(self.state_norm(state))

    def rollout(self, features: torch.Tensor, parents: torch.Tensor) -> torch.Tensor:
        state = self.initial_state(features)
        logits = []
        for parent in parents.unbind(dim=1):
            state, step_logits = self.step(state, parent)
            logits.append(step_logits)
        return torch.stack(logits, dim=1)

    def local_labels(self, labels: torch.Tensor) -> torch.Tensor:
        index = torch.searchsorted(self.token_ids, labels.contiguous()).clamp_max(self.token_ids.numel() - 1)
        return index.masked_fill(self.token_ids[index] != labels, -100)

    def objective(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        local = self.local_labels(labels).flatten()
        loss = F.cross_entropy(logits.flatten(0, 1).float(), local, reduction="sum", ignore_index=-100)
        return loss / (local != -100).sum().clamp_min(1)

    def checkpoint(self, path, *, layers):
        torch.save({
            "hidden_size": self.hidden_size, "vocab_size": self.vocab_size,
            "width": self.width, "layers_zero_based": list(layers),
            "token_ids": self.token_ids.cpu(), "state": self.state_dict(),
        }, path)

    @classmethod
    def from_checkpoint(cls, path, device):
        data = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(data["hidden_size"], data["vocab_size"], data["token_ids"], data["width"])
        model.load_state_dict(data["state"])
        return model.to(device).eval(), data["layers_zero_based"]
