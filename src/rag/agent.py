"""A retrieval-augmented reply generator and a critique-and-revise agent with tools.

The earlier experiments showed what small models miss when they try to be
empathetic: they write long, sympathetic statements, while human listeners
write short replies that ask about the other person ("explorations"). This
module tests two ways to close that gap:

* RAG: before replying, retrieve replies that real listeners gave to the most
  similar situations (EmpatheticDialogues training split) and show them to the
  model as examples.
* Agent: RAG, then a loop in which the model's draft is checked with tools and
  revised. Tools:
    retrieve_examples(utterance, k)  human listener replies to similar situations
    score_empathy(utterance, reply)  EmpathyNet (trained on EPITOME annotations):
                                     emotional reactions, interpretations, explorations
    count_words(reply)
  The controller is a fixed policy, not free-form tool calling: a 1.5B model is
  not reliable at choosing tools, and a fixed policy makes the loop testable.
  Every tool call and its result is logged in a trace.

The LLM and the critic are passed in as functions, so the loop runs with a fake
model in tests and with a real one on a GPU.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

# A batch generator: list of chat messages per item -> one reply per item.
Generate = Callable[[list[list[dict]]], list[str]]
# A batch critic: (utterances, replies) -> list of {"ER": s, "IP": s, "EX": s}, each 0..2.
Critic = Callable[[list[str], list[str]], list[dict]]

SYSTEM = ("You are a friendly social robot talking with a person. Listen carefully, "
          "acknowledge how they feel, and respond with warmth and understanding. "
          "Reply in one to three sentences.")


class Retriever(Protocol):
    def search(self, queries: list[str], k: int): ...


@dataclass
class Example:
    utterance: str
    reply: str
    emotion: str = ""


def examples_block(examples: list[Example]) -> str:
    lines = ["Here is how real people replied when someone told them about a similar situation:"]
    for i, e in enumerate(examples, 1):
        lines.append(f'{i}. Person: "{e.utterance}"\n   Reply: "{e.reply}"')
    lines.append("Use them only as a guide to tone and length. Do not copy them.")
    return "\n".join(lines)


def draft_messages(utterance: str, examples: list[Example] | None) -> list[dict]:
    system = SYSTEM if not examples else SYSTEM + "\n\n" + examples_block(examples)
    return [{"role": "system", "content": system}, {"role": "user", "content": utterance}]


@dataclass
class Policy:
    """When a draft is good enough, and what feedback to give when it is not."""
    min_explorations: float = 0.6
    min_warmth: float = 0.6         # emotional reactions + interpretations
    max_words: int = 40
    max_revisions: int = 2

    def feedback(self, scores: dict, words: int) -> list[str]:
        notes = []
        if scores["ER"] + scores["IP"] < self.min_warmth:
            notes.append("Acknowledge what they are feeling in your own words.")
        if scores["EX"] < self.min_explorations:
            notes.append("Ask one gentle, open question about how they feel or what happened.")
        if words > self.max_words:
            notes.append(f"Keep it under {self.max_words - 5} words.")
        return notes


def revise_messages(utterance: str, draft: str, notes: list[str]) -> list[dict]:
    instruction = (f'The person said: "{utterance}"\n'
                   f'Your draft reply was: "{draft}"\n'
                   "Improve the reply:\n- " + "\n- ".join(notes) +
                   "\nWrite only the new reply, nothing else.")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": instruction}]


def count_words(text: str) -> int:
    return len(text.split())


def clean(reply: str) -> str:
    """Strip quotes or a 'Reply:' prefix that small models sometimes add."""
    r = reply.strip()
    for prefix in ("Reply:", "New reply:", "Improved reply:"):
        if r.lower().startswith(prefix.lower()):
            r = r[len(prefix):].strip()
    if len(r) > 1 and r[0] == r[-1] == '"':
        r = r[1:-1].strip()
    return r


@dataclass
class Trace:
    utterance: str
    steps: list[dict] = field(default_factory=list)
    final: str = ""
    revisions: int = 0


class EmpathyAgent:
    def __init__(self, generate: Generate, critic: Critic, retriever: Retriever | None,
                 corpus: list[Example], k: int = 3, policy: Policy | None = None):
        self.generate, self.critic, self.retriever = generate, critic, retriever
        self.corpus, self.k = corpus, k
        self.policy = policy or Policy()

    # tools ------------------------------------------------------------------
    def retrieve_examples(self, utterances: list[str]) -> list[list[Example]]:
        if self.retriever is None:
            return [[] for _ in utterances]
        idx, _ = self.retriever.search(utterances, self.k)
        return [[self.corpus[j] for j in row] for row in idx]

    # loop -------------------------------------------------------------------
    def run(self, utterances: list[str], revise: bool = True) -> list[Trace]:
        traces = [Trace(u) for u in utterances]
        examples = self.retrieve_examples(utterances)
        for t, ex in zip(traces, examples):
            t.steps.append({"tool": "retrieve_examples", "k": len(ex),
                            "result": [e.reply for e in ex]})
        drafts = [clean(r) for r in self.generate([draft_messages(u, e) for u, e in zip(utterances, examples)])]
        for t, d in zip(traces, drafts):
            t.steps.append({"step": "draft", "reply": d})
            t.final = d
        if not revise:
            return traces
        open_items = list(range(len(traces)))
        for round_ in range(self.policy.max_revisions + 1):
            if not open_items:
                break
            scores = self.critic([traces[i].utterance for i in open_items],
                                 [traces[i].final for i in open_items])
            to_revise, notes_by_item = [], {}
            for i, s in zip(open_items, scores):
                words = count_words(traces[i].final)
                traces[i].steps.append({"tool": "score_empathy", "result": {k: round(float(v), 3) for k, v in s.items()}})
                traces[i].steps.append({"tool": "count_words", "result": words})
                notes = self.policy.feedback(s, words)
                if notes and round_ < self.policy.max_revisions:
                    to_revise.append(i)
                    notes_by_item[i] = notes
            if not to_revise:
                break
            new = self.generate([revise_messages(traces[i].utterance, traces[i].final, notes_by_item[i])
                                 for i in to_revise])
            for i, r in zip(to_revise, new):
                traces[i].steps.append({"step": "revise", "feedback": notes_by_item[i], "reply": clean(r)})
                traces[i].final = clean(r)
                traces[i].revisions += 1
            open_items = to_revise
        return traces
