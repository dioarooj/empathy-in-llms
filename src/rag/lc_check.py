"""Check the LangGraph agent against the hand-written agent with the real model (GPU).

    python -m src.rag.lc_check

Runs the full agent (retrieval + critique-and-revise) on the 192 study
conversations three ways with Qwen2.5-1.5B-Instruct and greedy decoding:
  hand, batched     the original agent, 16 prompts per generate call (as in run.py)
  hand, one by one  the original agent, one prompt per call
  LangGraph         the graph in lc_agent.py, one prompt per call
and reports how often the final replies are identical. Writes results/rag/langgraph_check.json.
"""
from __future__ import annotations

import json
import time

import numpy as np

from ..data import load_openers
from ..epitome.data import load_epitome
from .agent import EmpathyAgent, Example
from .lc_agent import ChatFromGenerate, build_graph, make_tools
from .retrieval import DenseRetriever
from .run import LLM, OUT, Chat, NetCritic, pairs, split_epitome


def main() -> None:
    train = pairs("train")
    items = load_openers()
    corpus = [Example(u, r, e) for u, r, e in zip(train.utterance, train.reply, train.emotion)]
    retriever = DenseRetriever(train.utterance.tolist())
    critic = NetCritic(split_epitome(load_epitome())[0], seeds=[0])
    utt = items.utterance.tolist()
    chat = Chat(LLM, batch_size=16)
    runs, seconds = {}, {}

    t0 = time.perf_counter()
    runs["hand, batched"] = [t.final for t in EmpathyAgent(chat, critic, retriever, corpus).run(utt)]
    seconds["hand, batched"] = time.perf_counter() - t0
    chat.batch_size = 1
    t0 = time.perf_counter()
    runs["hand, one by one"] = [t.final for t in EmpathyAgent(chat, critic, retriever, corpus).run(utt)]
    seconds["hand, one by one"] = time.perf_counter() - t0
    graph = build_graph(ChatFromGenerate(generate_fn=chat), make_tools(retriever, corpus, critic))
    t0 = time.perf_counter()
    states = [graph.invoke({"utterance": u}) for u in utt]
    runs["LangGraph"] = [s["reply"] for s in states]
    seconds["LangGraph"] = time.perf_counter() - t0

    same = lambda a, b: round(float(np.mean([x == y for x, y in zip(runs[a], runs[b])])), 4)
    out = {"llm": LLM, "items": len(utt),
           "identical_final_replies": {"LangGraph vs hand, one by one": same("LangGraph", "hand, one by one"),
                                       "LangGraph vs hand, batched": same("LangGraph", "hand, batched"),
                                       "hand one by one vs hand batched": same("hand, one by one", "hand, batched")},
           "mean_words": {k: round(float(np.mean([len(r.split()) for r in v])), 2) for k, v in runs.items()},
           "seconds_t4": {k: round(v, 1) for k, v in seconds.items()},
           "langgraph_mean_revisions": round(float(np.mean([s["revisions"] for s in states])), 3)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "langgraph_check.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
