"""Score every reply in the study (human listeners and LLMs) for the three empathy
mechanisms, using EmpathyNet trained on all EPITOME annotations.

Three networks with different seeds are trained and their probabilities averaged.
For each mechanism the output has the predicted level (0, 1, 2) and the expected
level (sum of level x probability), a continuous score between 0 and 2.

    python -m src.epitome.apply      # needs results/items.csv and results/replies.jsonl
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import MECHANISMS, load_epitome
from .train import VARIANTS, fit_net, predict_proba, tensors

SEEDS = (0, 1, 2)


def main() -> None:
    items = pd.read_csv("results/items.csv")
    replies = pd.read_json("results/replies.jsonl", lines=True)
    rows = replies.merge(items[["item_id", "utterance"]], on="item_id")
    inputs = pd.DataFrame({"seeker_post": rows.utterance.astype(str), "response_post": rows.reply.astype(str)})
    df = load_epitome()
    probs, curves = [], {}
    for seed in SEEDS:
        model, vocab, history = fit_net(df, VARIANTS["full"], MECHANISMS, seed)
        probs.append(predict_proba(model, tensors(inputs, vocab)))
        curves[seed] = history
        print(f"seed {seed}: dev macro-F1 by epoch {history}", flush=True)
    out = rows[["item_id", "system"]].copy()
    for m in MECHANISMS:
        p = np.mean([pr[m] for pr in probs], axis=0)
        out[m] = p.argmax(1)
        out[f"{m}_score"] = (p * np.arange(3)).sum(1).round(4)
    out.to_csv("results/epitome_scores.csv", index=False)
    Path("results/epitome").mkdir(parents=True, exist_ok=True)
    Path("results/epitome/apply_training.json").write_text(json.dumps(
        {"seeds": list(SEEDS), "trained_on": len(df), "dev_macro_f1_by_epoch": curves}, indent=2))
    print(out.groupby("system")[[f"{m}_score" for m in MECHANISMS]].mean().round(3))


if __name__ == "__main__":
    torch.set_num_threads(max(1, torch.get_num_threads()))
    main()
