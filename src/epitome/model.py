"""A seeker-aware empathy model written from scratch in PyTorch.

The response and the seeker post are encoded by a shared embedding and two
BiLSTMs. Each response token then attends to the seeker's tokens (cross-
attention), so the model can check whether the reply refers to what the seeker
actually said. Attention pooling gives one vector per mechanism, and three
heads predict the level (0, 1, 2) of Emotional Reactions, Interpretations and
Explorations. An optional token-level head predicts which response words are
annotated as rationales, which acts as extra supervision.
"""
from __future__ import annotations

import torch
from torch import nn


class AttnPool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.score = nn.Linear(dim, 1, bias=False)

    def forward(self, h, mask):
        e = self.score(torch.tanh(self.proj(h))).squeeze(-1).masked_fill(~mask, float("-inf"))
        e = torch.where(mask.any(1, keepdim=True), e, torch.zeros_like(e))
        a = torch.softmax(e, -1)
        return torch.bmm(a.unsqueeze(1), h).squeeze(1)


class CrossAttention(nn.Module):
    """Scaled dot-product attention from response tokens (queries) to seeker tokens."""

    def __init__(self, dim: int):
        super().__init__()
        self.q, self.k, self.v = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.scale = dim ** -0.5

    def forward(self, r, s, s_mask):
        scores = torch.bmm(self.q(r), self.k(s).transpose(1, 2)) * self.scale
        scores = scores.masked_fill(~s_mask.unsqueeze(1), float("-inf"))
        has = s_mask.any(1).view(-1, 1, 1)
        scores = torch.where(has, scores, torch.zeros_like(scores))
        out = torch.bmm(torch.softmax(scores, -1), self.v(s))
        return out * has  # no seeker text -> no context vector


class EmpathyNet(nn.Module):
    def __init__(self, vocab: int, mechanisms: list[str], emb: int = 128, hidden: int = 96,
                 use_seeker: bool = True, dropout: float = 0.3):
        super().__init__()
        self.mechanisms, self.use_seeker = mechanisms, use_seeker
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.r_lstm = nn.LSTM(emb, hidden, batch_first=True, bidirectional=True)
        d = 2 * hidden
        if use_seeker:
            self.s_lstm = nn.LSTM(emb, hidden, batch_first=True, bidirectional=True)
            self.cross = CrossAttention(d)
            self.fuse = nn.Linear(2 * d, d)
        self.drop = nn.Dropout(dropout)
        self.pools = nn.ModuleDict({m: AttnPool(d) for m in mechanisms})
        self.heads = nn.ModuleDict({m: nn.Linear(d, 3) for m in mechanisms})
        self.rationale = nn.ModuleDict({m: nn.Linear(d, 1) for m in mechanisms})

    def forward(self, resp, seeker=None):
        r_mask = resp != 0
        h, _ = self.r_lstm(self.drop(self.emb(resp)))
        if self.use_seeker:
            s_mask = seeker != 0
            s, _ = self.s_lstm(self.drop(self.emb(seeker)))
            c = self.cross(h, s, s_mask)
            h = torch.relu(self.fuse(torch.cat([h, c], -1)))
        h = self.drop(h)
        logits = {m: self.heads[m](self.pools[m](h, r_mask)) for m in self.mechanisms}
        token_logits = {m: self.rationale[m](h).squeeze(-1) for m in self.mechanisms}
        return logits, token_logits
