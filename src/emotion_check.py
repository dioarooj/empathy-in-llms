"""Step 3: classify the emotion of every reply with the project-1 model.

Gives two behavioural measures that do not depend on an LLM judge:
- cheerful mismatch: share of replies to a *negative* situation classified as joy
- question rate: share of replies that ask the speaker something (a known marker
  of empathic listening)

    python -m src.emotion_check
"""
import pandas as pd
from transformers import pipeline

from .config import EMOTION_MODEL


def main() -> None:
    items = pd.read_csv("results/items.csv")
    replies = pd.read_json("results/replies.jsonl", lines=True).merge(
        items[["item_id", "utterance", "valence"]], on="item_id")
    clf = pipeline("text-classification", model=EMOTION_MODEL, device=0, truncation=True, max_length=128)
    inputs = [{"text": u, "text_pair": r} for u, r in zip(replies.utterance, replies.reply)]
    preds = clf(inputs, batch_size=64)
    replies["reply_emotion"] = [p["label"] for p in preds]
    replies["asks_question"] = replies.reply.str.contains(r"\?")
    replies["n_words"] = replies.reply.str.split().str.len()
    replies[["item_id", "system", "valence", "reply_emotion", "asks_question", "n_words"]].to_csv(
        "results/emotion_check.csv", index=False)


if __name__ == "__main__":
    main()
