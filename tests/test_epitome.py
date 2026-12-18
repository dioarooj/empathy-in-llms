"""Unit tests for the empathy-mechanism model and helpers. Run: python -m pytest tests/"""
import numpy as np
import pandas as pd
import torch

from src.epitome.analyze import ols_bootstrap, partial_spearman
from src.epitome.model import CrossAttention, EmpathyNet
from src.epitome.text import Vocab, rationale_mask, tokenize

MECHS = ["ER", "IP", "EX"]


def test_tokenize():
    assert tokenize("I'm so sorry :( are you OK?") == ["i'm", "so", "sorry", ":(", "are", "you", "ok", "?"]


def test_rationale_mask_marks_spans():
    resp = "I'm so sorry. Do you want to talk about it?"
    mask = rationale_mask(resp, "Do you want to talk about it?|", 12)
    toks = tokenize(resp)
    assert [t for t, m in zip(toks, mask) if m] == ["do", "you", "want", "to", "talk", "about", "it", "?"]
    assert rationale_mask(resp, "", 12) == [0] * 12


def test_model_shapes_and_empty_seeker():
    net = EmpathyNet(40, MECHS).eval()
    resp = torch.randint(1, 40, (3, 10))
    seeker = torch.randint(1, 40, (3, 12))
    seeker[1] = 0  # no seeker text must not give NaN
    logits, tok = net(resp, seeker)
    for m in MECHS:
        assert logits[m].shape == (3, 3) and tok[m].shape == (3, 10)
        assert torch.isfinite(logits[m]).all()


def test_cross_attention_ignores_seeker_padding():
    torch.manual_seed(0)
    att = CrossAttention(8)
    r, s = torch.randn(1, 4, 8), torch.randn(1, 6, 8)
    mask = torch.tensor([[True] * 3 + [False] * 3])
    s2 = s.clone()
    s2[0, 3:] = 99.0
    assert torch.allclose(att(r, s, mask), att(r, s2, mask), atol=1e-6)


def test_model_overfits_tiny_batch():
    torch.manual_seed(0)
    net = EmpathyNet(30, MECHS, dropout=0.0)
    resp, seeker = torch.randint(1, 30, (6, 8)), torch.randint(1, 30, (6, 8))
    y = {m: torch.tensor([0, 1, 2, 0, 1, 2]).roll(i) for i, m in enumerate(MECHS)}
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(150):
        logits, _ = net(resp, seeker)
        loss = sum(torch.nn.functional.cross_entropy(logits[m], y[m]) for m in MECHS)
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    logits, _ = net(resp, seeker)
    assert all((logits[m].argmax(1) == y[m]).all() for m in MECHS)


def test_vocab():
    v = Vocab(["a a b"], min_freq=2)
    assert v.encode("a b", 4) == [v.stoi["a"], 1, 0, 0]


def test_partial_spearman_removes_confound():
    rng = np.random.default_rng(0)
    z = rng.normal(size=2000)
    x, y = z + 0.1 * rng.normal(size=2000), z + 0.1 * rng.normal(size=2000)
    assert np.corrcoef(x, y)[0, 1] > 0.9
    assert abs(partial_spearman(x, y, z)) < 0.1


def test_ols_bootstrap_recovers_signs():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 2))
    y = 2 * X[:, 0] - 1 * X[:, 1] + 0.1 * rng.normal(size=500)
    out = ols_bootstrap(X, y, ["a", "b"], n=200)
    assert out["coefficients"]["a"]["beta"] > 0 > out["coefficients"]["b"]["beta"]
    assert out["r2"] > 0.95
