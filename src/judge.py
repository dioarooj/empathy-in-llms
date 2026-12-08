"""Step 2: rate every reply with an LLM judge on Empathy, Relevance and Fluency (1-5),
the three dimensions used in the original EmpatheticDialogues human evaluation.

A control condition pairs each opener with a human reply from a *different*
conversation. A trustworthy judge must rate these low on relevance and empathy.

    python -m src.judge
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import JUDGE, SEED

PROMPT = """You are evaluating how a listener replied to a speaker in a conversation.

Speaker: "{utterance}"
Listener: "{reply}"

Rate the listener's reply on three scales from 1 (very poor) to 5 (excellent):
- Empathy: does the reply show understanding of the speaker's feelings?
- Relevance: does the reply fit what the speaker said?
- Fluency: is the reply natural and easy to understand?

Answer with JSON only, for example {{"empathy": 3, "relevance": 4, "fluency": 5}}."""


def parse(text: str) -> dict:
    out = {}
    for k in ("empathy", "relevance", "fluency"):
        m = re.search(rf'"?{k}"?\s*[:=]\s*([1-5])', text, re.I)
        out[k] = int(m.group(1)) if m else np.nan
    return out


def main(batch_size: int = 16) -> None:
    items = pd.read_csv("results/items.csv")
    replies = pd.read_json("results/replies.jsonl", lines=True)
    # Control: human replies shuffled across conversations.
    rng = np.random.default_rng(SEED)
    human = replies[replies.system == "human"].copy()
    perm = rng.permutation(len(human))
    shuffled = human.copy()
    shuffled["reply"] = human.reply.values[perm]
    shuffled["system"] = "control/shuffled-human"
    rows = pd.concat([replies, shuffled]).merge(items[["item_id", "utterance"]], on="item_id")

    tok = AutoTokenizer.from_pretrained(JUDGE, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(JUDGE, torch_dtype=torch.float16, device_map="auto").eval()

    texts = []
    for i in range(0, len(rows), batch_size):
        chunk = rows.iloc[i:i + batch_size]
        prompts = [tok.apply_chat_template(
            [{"role": "user", "content": PROMPT.format(utterance=r.utterance, reply=r.reply)}],
            tokenize=False, add_generation_prompt=True) for r in chunk.itertuples()]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=40, do_sample=False, pad_token_id=tok.pad_token_id)
        texts += tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        if (i // batch_size) % 20 == 0:
            print(f"judged {i + len(chunk)}/{len(rows)}", flush=True)

    scores = pd.DataFrame([parse(t) for t in texts])
    out = pd.concat([rows[["item_id", "system"]].reset_index(drop=True), scores], axis=1)
    out["raw_judgement"] = texts
    out.to_csv("results/judgements.csv", index=False)
    print("parse failures:", int(scores.isna().any(axis=1).sum()))


if __name__ == "__main__":
    main()
