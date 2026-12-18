"""Tokenizer, vocabulary and rationale masks for the from-scratch model."""
from __future__ import annotations

import re
from collections import Counter

import torch

TOKEN_RE = re.compile(r"[:;=][-']?[()dpDP]+|[a-z0-9]+(?:'[a-z]+)?|[^\sa-z0-9]")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class Vocab:
    def __init__(self, texts, min_freq: int = 2, max_size: int = 20000):
        counts = Counter(t for s in texts for t in tokenize(s))
        self.itos = ["<pad>", "<unk>"] + [w for w, c in counts.most_common(max_size) if c >= min_freq]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str, max_len: int) -> list[int]:
        ids = [self.stoi.get(t, 1) for t in tokenize(text)][:max_len]
        return ids + [0] * (max_len - len(ids))

    def batch(self, texts, max_len: int) -> torch.Tensor:
        return torch.tensor([self.encode(t, max_len) for t in texts], dtype=torch.long)


def rationale_mask(response: str, rationale: str, max_len: int) -> list[int]:
    """1 for response tokens that fall inside an annotated rationale span, else 0.

    Rationales are stored as '|'-separated substrings of the response.
    """
    toks = tokenize(response)[:max_len]
    mask = [0] * max_len
    for span in (s for s in rationale.split("|") if s.strip()):
        st = tokenize(span)
        if not st:
            continue
        for i in range(len(toks) - len(st) + 1):
            if toks[i:i + len(st)] == st:
                for k in range(i, i + len(st)):
                    mask[k] = 1
    return mask
