"""Step 1: generate replies from each candidate model under each system prompt.

    python -m src.generate
Writes results/replies.jsonl (one row per item x system).
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from .config import CANDIDATES, MAX_NEW_TOKENS, SEED, SYSTEM_PROMPTS
from .data import load_openers

OUT = Path("results/replies.jsonl")


def generate(model_id: str, system: str, utterances: list[str], batch_size: int = 16) -> list[str]:
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map="auto").eval()
    outs = []
    for i in range(0, len(utterances), batch_size):
        chats = [[{"role": "system", "content": system}, {"role": "user", "content": u}]
                 for u in utterances[i:i + batch_size]]
        prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in chats]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        outs += [t.strip() for t in tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)]
    del model
    torch.cuda.empty_cache()
    return outs


def main() -> None:
    set_seed(SEED)
    items = load_openers()
    OUT.parent.mkdir(exist_ok=True)
    items.to_csv("results/items.csv", index=False)
    with OUT.open("w") as f:
        for _, r in items.iterrows():  # human references
            f.write(json.dumps({"item_id": int(r.item_id), "system": "human", "reply": r.human_reply}) + "\n")
        for name, model_id in CANDIDATES.items():
            for cond, sys_prompt in SYSTEM_PROMPTS.items():
                replies = generate(model_id, sys_prompt, items.utterance.tolist())
                for iid, rep in zip(items.item_id, replies):
                    f.write(json.dumps({"item_id": int(iid), "system": f"{name}/{cond}", "reply": rep}) + "\n")
                print(f"done: {name}/{cond}", flush=True)


if __name__ == "__main__":
    main()
