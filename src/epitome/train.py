"""Train and evaluate empathy-mechanism classifiers on EPITOME with grouped 5-fold
cross-validation (all replies to the same seeker post stay in one fold).

Variants:
  tfidf          TF-IDF word n-grams of seeker and response + logistic regression
  full           from-scratch EmpathyNet: multi-task, seeker cross-attention, rationale supervision
  no_rationale   full without the rationale loss
  no_seeker      full without the seeker post
  single_task    one network per mechanism (seeker + rationale)

    python -m src.epitome.train                  # all variants
    python -m src.epitome.train --variants full tfidf
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from torch import nn

from .data import MECHANISMS, load_epitome
from .model import EmpathyNet
from .text import Vocab, rationale_mask

R_LEN, S_LEN = 64, 96
VARIANTS = {
    "full": {"use_seeker": True, "rationale": 0.5, "multitask": True},
    "no_rationale": {"use_seeker": True, "rationale": 0.0, "multitask": True},
    "no_seeker": {"use_seeker": False, "rationale": 0.5, "multitask": True},
    "single_task": {"use_seeker": True, "rationale": 0.5, "multitask": False},
}
OUT = Path("results/epitome")


# ---------------------------------------------------------------- TF-IDF baseline
def tfidf_fit_predict(tr: pd.DataFrame, te_seeker, te_resp) -> dict:
    vr = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    vs = TfidfVectorizer(ngram_range=(1, 1), min_df=2, sublinear_tf=True, max_features=5000)
    xtr = hstack([vr.fit_transform(tr.response_post), vs.fit_transform(tr.seeker_post)]).tocsr()
    xte = hstack([vr.transform(te_resp), vs.transform(te_seeker)]).tocsr()
    out = {}
    for m in MECHANISMS:
        clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(xtr, tr[m])
        out[m] = clf.predict(xte)
    return out


# ---------------------------------------------------------------- neural model
def tensors(df: pd.DataFrame, vocab: Vocab):
    t = {"resp": vocab.batch(df.response_post, R_LEN), "seeker": vocab.batch(df.seeker_post, S_LEN)}
    for m in MECHANISMS:
        if m in df:
            t[m] = torch.tensor(df[m].values)
            t[f"{m}_rat"] = torch.tensor([rationale_mask(r, s, R_LEN) for r, s in
                                          zip(df.response_post, df[f"{m}_rationale"])], dtype=torch.float)
    return t


def predict_proba(model: EmpathyNet, t: dict, batch: int = 256) -> dict:
    model.eval()
    out = {m: [] for m in model.mechanisms}
    with torch.no_grad():
        for i in range(0, len(t["resp"]), batch):
            logits, _ = model(t["resp"][i:i + batch], t["seeker"][i:i + batch])
            for m in model.mechanisms:
                out[m].append(torch.softmax(logits[m], -1))
    return {m: torch.cat(v).numpy() for m, v in out.items()}


def fit_net(tr: pd.DataFrame, cfg: dict, mechanisms: list[str], seed: int,
            epochs: int = 12, lr: float = 2e-3, batch: int = 32):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    # 10% of the training seekers for choosing the epoch
    seekers = tr.sp_id.unique()
    dev_ids = set(rng.choice(seekers, max(1, len(seekers) // 10), replace=False))
    dv, tr = tr[tr.sp_id.isin(dev_ids)], tr[~tr.sp_id.isin(dev_ids)]
    vocab = Vocab(pd.concat([tr.response_post, tr.seeker_post]))
    ttr, tdv = tensors(tr, vocab), tensors(dv, vocab)
    model = EmpathyNet(len(vocab), mechanisms, use_seeker=cfg["use_seeker"])
    weights = {}
    for m in mechanisms:
        c = np.bincount(tr[m], minlength=3)
        w = (c.sum() / np.maximum(c, 1)) ** 0.5
        weights[m] = torch.tensor(w / w.mean(), dtype=torch.float)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(tr) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    best, state, history = -1.0, None, []
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(tr))
        for i in range(0, len(tr), batch):
            idx = perm[i:i + batch]
            logits, tok = model(ttr["resp"][idx], ttr["seeker"][idx])
            mask = (ttr["resp"][idx] != 0).float()
            loss = 0.0
            for m in mechanisms:
                loss = loss + nn.functional.cross_entropy(logits[m], ttr[m][idx], weight=weights[m])
                if cfg["rationale"]:
                    bce = nn.functional.binary_cross_entropy_with_logits(
                        tok[m], ttr[f"{m}_rat"][idx], reduction="none")
                    loss = loss + cfg["rationale"] * (bce * mask).sum() / mask.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        p = predict_proba(model, tdv)
        f1 = float(np.mean([f1_score(dv[m], p[m].argmax(1), average="macro", labels=[0, 1, 2],
                                     zero_division=0) for m in mechanisms]))
        history.append(round(f1, 4))
        if f1 > best:
            best, state = f1, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return model, vocab, history


def net_fit_predict(tr, te, cfg, seed) -> dict:
    groups = [MECHANISMS] if cfg["multitask"] else [[m] for m in MECHANISMS]
    out = {}
    for mechs in groups:
        model, vocab, _ = fit_net(tr, cfg, mechs, seed)
        p = predict_proba(model, tensors(te[["seeker_post", "response_post"]], vocab))
        out.update({m: p[m].argmax(1) for m in mechs})
    return out


def scores(df, pred) -> dict:
    return {m: {"macro_f1": float(f1_score(df[m], pred[m], average="macro", labels=[0, 1, 2], zero_division=0)),
                "accuracy": float(accuracy_score(df[m], pred[m]))} for m in MECHANISMS}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["tfidf", *VARIANTS])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    df = load_epitome()
    OUT.mkdir(parents=True, exist_ok=True)
    folds = list(GroupKFold(n_splits=args.folds).split(df, groups=df.sp_id))
    for v in args.variants:
        t0, per_fold = time.time(), []
        for k, (a, b) in enumerate(folds):
            tr, te = df.iloc[a], df.iloc[b]
            pred = (tfidf_fit_predict(tr, te.seeker_post, te.response_post) if v == "tfidf"
                    else net_fit_predict(tr, te, VARIANTS[v], seed=k))
            per_fold.append(scores(te, pred))
            print(f"{v} fold {k}: " + "  ".join(f"{m} {per_fold[-1][m]['macro_f1']:.3f}" for m in MECHANISMS),
                  flush=True)
        summary = {"variant": v, "folds": args.folds, "n": len(df), "per_fold": per_fold,
                   "seconds": round(time.time() - t0, 1), "mean": {}, "std": {}}
        for m in MECHANISMS:
            for metric in ("macro_f1", "accuracy"):
                vals = [f[m][metric] for f in per_fold]
                summary["mean"].setdefault(m, {})[metric] = round(float(np.mean(vals)), 4)
                summary["std"].setdefault(m, {})[metric] = round(float(np.std(vals)), 4)
        avg = [np.mean([f[m]["macro_f1"] for m in MECHANISMS]) for f in per_fold]
        summary["mean"]["average_macro_f1"] = round(float(np.mean(avg)), 4)
        summary["std"]["average_macro_f1"] = round(float(np.std(avg)), 4)
        (OUT / f"cv_{v}.json").write_text(json.dumps(summary, indent=2))
        print(v, json.dumps(summary["mean"]), flush=True)


if __name__ == "__main__":
    main()
