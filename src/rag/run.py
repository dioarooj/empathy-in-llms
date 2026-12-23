"""Run the retrieval and agent experiment end to end (GPU; about 30 minutes on a free Colab T4).

    python -m src.rag.run

1. Builds a corpus of real listener replies from the EmpatheticDialogues
   *training* split (the 192 study conversations come from the test split).
2. Evaluates four retrievers on the validation split and picks the best one,
   then reports all of them on the test split.
3. Trains two EmpathyNet critics on disjoint halves of EPITOME: one is the
   agent's tool, the other (3-seed ensemble) only scores the final replies, so
   the agent cannot be graded by the same model it was optimised against.
4. Generates replies with Qwen2.5-1.5B-Instruct under five conditions:
   empathic prompt, + 3 random human examples, + 3 retrieved examples (RAG),
   critique-and-revise agent without retrieval, and the full agent (RAG + loop).
5. Scores everything with the held-out critic, the Phi-3.5 judge from the main
   study, length and questions, and writes results/rag/.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

from ..config import SEED
from ..data import _read_split, load_openers
from ..epitome.data import MECHANISMS, load_epitome
from ..epitome.train import VARIANTS, fit_net, predict_proba, tensors
from .agent import EmpathyAgent, Example, count_words, draft_messages
from .retrieval import BM25, DenseRetriever, HybridRetriever, TfidfRetriever, label_metrics

OUT = Path("results/rag")
LLM = "Qwen/Qwen2.5-1.5B-Instruct"
K = 3


# ------------------------------------------------------------------ data

def pairs(split: str) -> pd.DataFrame:
    """Opening turn and the listener's first reply of every conversation."""
    df = _read_split(split)
    first = df[df.utterance_idx == 1].set_index("conv_id")
    reply = df[df.utterance_idx == 2].set_index("conv_id")["utterance"].rename("reply")
    p = first.join(reply, how="inner").reset_index()
    words = p.reply.str.split().str.len()
    p = p[p.utterance.str.len().between(20, 400) & words.between(3, 40)]
    return p.drop_duplicates("utterance").reset_index(drop=True)


# ------------------------------------------------------------------ retrieval

def evaluate_retrievers(corpus: pd.DataFrame, queries: pd.DataFrame, retrievers: dict, k: int = 5) -> dict:
    out = {}
    labels = corpus.emotion.to_numpy()
    for name, r in retrievers.items():
        t0 = time.perf_counter()
        idx, _ = r.search(queries.utterance.tolist(), k)
        ms = (time.perf_counter() - t0) * 1000 / len(queries)
        m = label_metrics(labels[idx], queries.emotion.to_numpy(), k)
        val = corpus.emotion.map(_valence).to_numpy()
        m["valence_precision@5"] = float((val[idx] == queries.emotion.map(_valence).to_numpy()[:, None]).mean())
        m["ms_per_query"] = round(ms, 3)
        out[name] = {kk: round(v, 4) if isinstance(v, float) else v for kk, v in m.items()}
    rng = np.random.default_rng(SEED)
    rand = rng.integers(0, len(corpus), size=(len(queries), k))
    out["random"] = {kk: round(v, 4) for kk, v in label_metrics(labels[rand], queries.emotion.to_numpy(), k).items()}
    return out


def _valence(e):
    from ..config import valence
    return valence(e)


# ------------------------------------------------------------------ critics

def split_epitome(df: pd.DataFrame, seed: int = SEED):
    seekers = df.sp_id.unique()
    rng = np.random.default_rng(seed)
    a = set(rng.choice(seekers, len(seekers) // 2, replace=False))
    return df[df.sp_id.isin(a)], df[~df.sp_id.isin(a)]


class NetCritic:
    def __init__(self, train: pd.DataFrame, seeds):
        self.nets = [fit_net(train, VARIANTS["full"], MECHANISMS, s)[:2] for s in seeds]

    def __call__(self, utterances, replies):
        x = pd.DataFrame({"seeker_post": list(utterances), "response_post": list(replies)})
        probs = []
        for net, vocab in self.nets:
            probs.append(predict_proba(net.cpu(), tensors(x, vocab)))
        out = []
        for i in range(len(x)):
            out.append({m: float((np.mean([p[m][i] for p in probs], 0) * np.arange(3)).sum()) for m in MECHANISMS})
        return out


# ------------------------------------------------------------------ LLM

class Chat:
    def __init__(self, model_id: str, max_new_tokens: int = 80, batch_size: int = 16):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16, device_map="auto").eval()
        self.max_new_tokens, self.batch_size = max_new_tokens, batch_size
        self.calls, self.seconds = 0, 0.0

    def __call__(self, chats: list[list[dict]]) -> list[str]:
        t0 = time.perf_counter()
        outs = []
        for i in range(0, len(chats), self.batch_size):
            prompts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
                       for c in chats[i:i + self.batch_size]]
            enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.model.device)
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                          pad_token_id=self.tok.pad_token_id)
            outs += [t.strip() for t in self.tok.batch_decode(gen[:, enc.input_ids.shape[1]:],
                                                               skip_special_tokens=True)]
        self.calls += len(chats)
        self.seconds += time.perf_counter() - t0
        return outs


def judge(rows: pd.DataFrame) -> pd.DataFrame:
    """Phi-3.5 ratings with the prompt of the main study (src/judge.py)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from ..config import JUDGE
    from ..judge import PROMPT, parse
    tok = AutoTokenizer.from_pretrained(JUDGE, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(JUDGE, torch_dtype=torch.float16, device_map="auto").eval()
    texts = []
    for i in range(0, len(rows), 16):
        chunk = rows.iloc[i:i + 16]
        prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(utterance=r.utterance, reply=r.reply)}],
                                           tokenize=False, add_generation_prompt=True) for r in chunk.itertuples()]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=40, do_sample=False, pad_token_id=tok.pad_token_id)
        texts += tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    del model
    torch.cuda.empty_cache()
    return pd.DataFrame([parse(t) for t in texts])


# ------------------------------------------------------------------ analysis

def overlap(a: str, b: str) -> float:
    x, y = set(a.lower().split()), set(b.lower().split())
    return len(x & y) / max(1, len(x | y))


def boot_ci(x, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    m = rng.choice(x, (n, len(x))).mean(1)
    return [round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]


def main() -> None:
    torch.manual_seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    train, valid, test = pairs("train"), pairs("valid"), pairs("test")
    items = load_openers()
    assert not set(items.conv_id) & set(train.conv_id), "study items must not be in the corpus"
    corpus = [Example(u, r, e) for u, r, e in zip(train.utterance, train.reply, train.emotion)]
    docs = train.utterance.tolist()

    t0 = time.perf_counter()
    bm25 = BM25(docs)
    build = {"bm25_s": time.perf_counter() - t0}
    t0 = time.perf_counter(); tfidf = TfidfRetriever(docs); build["tfidf_s"] = time.perf_counter() - t0
    t0 = time.perf_counter(); dense = DenseRetriever(docs); build["dense_s"] = time.perf_counter() - t0
    retrievers = {"bm25": bm25, "tfidf": tfidf, "dense": dense, "hybrid": HybridRetriever([bm25, dense])}
    retrieval = {"corpus": len(train), "build_seconds": {k: round(v, 2) for k, v in build.items()},
                 "validation": evaluate_retrievers(train, valid, retrievers),
                 "test": evaluate_retrievers(train, test, retrievers)}
    best = max(retrievers, key=lambda n: retrieval["validation"][n]["ndcg@5"])
    retrieval["chosen_on_validation"] = best
    (OUT / "retrieval.json").write_text(json.dumps(retrieval, indent=2) + "\n")
    print(json.dumps(retrieval, indent=2), flush=True)

    epi = load_epitome()
    half_tool, half_eval = split_epitome(epi)
    tool_critic = NetCritic(half_tool, seeds=[0])
    eval_critic = NetCritic(half_eval, seeds=[1, 2, 3])

    chat = Chat(LLM)
    utt = items.utterance.tolist()
    rng = np.random.default_rng(SEED)
    systems, traces_out, cost = {}, {}, {}

    def timed(name, fn):
        c0, s0 = chat.calls, chat.seconds
        result = fn()
        cost[name] = {"llm_calls_per_reply": round((chat.calls - c0) / len(utt), 2),
                      "gpu_seconds_per_reply": round((chat.seconds - s0) / len(utt), 3)}
        return result

    systems["empathic"] = timed("empathic", lambda: chat([draft_messages(u, None) for u in utt]))
    rand_ex = [[corpus[j] for j in rng.integers(0, len(corpus), K)] for _ in utt]
    systems["random-examples"] = timed("random-examples", lambda: chat([draft_messages(u, e) for u, e in zip(utt, rand_ex)]))
    rag = EmpathyAgent(chat, tool_critic, retrievers[best], corpus, K)
    tr = timed("rag", lambda: rag.run(utt, revise=False))
    systems["rag"] = [t.final for t in tr]
    retrieved = [t.steps[0]["result"] for t in tr]
    agent_plain = EmpathyAgent(chat, tool_critic, None, corpus, K)
    tr = timed("agent-no-retrieval", lambda: agent_plain.run(utt))
    systems["agent-no-retrieval"] = [t.final for t in tr]
    traces_out["agent-no-retrieval"] = tr
    agent = EmpathyAgent(chat, tool_critic, retrievers[best], corpus, K)
    tr = timed("agent", lambda: agent.run(utt))
    systems["agent"] = [t.final for t in tr]
    traces_out["agent"] = tr
    systems["human"] = items.human_reply.tolist()
    del chat
    torch.cuda.empty_cache()

    rows = pd.concat([pd.DataFrame({"item_id": items.item_id, "utterance": utt, "system": s, "reply": r})
                      for s, r in systems.items()], ignore_index=True)
    rows["reply"] = rows.reply.astype(str)
    sc = pd.DataFrame(eval_critic(rows.utterance.tolist(), rows.reply.tolist()))
    rows = pd.concat([rows, sc], axis=1)
    rows["mechanisms"] = rows[MECHANISMS].sum(1)
    rows["words"] = rows.reply.map(count_words)
    rows["question"] = rows.reply.str.contains(r"\?").astype(float)
    rows = pd.concat([rows, judge(rows)], axis=1)
    rows.to_csv(OUT / "per_item.csv", index=False)  # per-item file, not committed

    order = ["human", "empathic", "random-examples", "rag", "agent-no-retrieval", "agent"]
    summary = {}
    for s in order:
        g = rows[rows.system == s]
        summary[s] = {m: round(float(g[m].mean()), 3) for m in MECHANISMS + ["mechanisms", "words", "question", "empathy", "relevance", "fluency"]}
        summary[s]["mechanisms_ci"] = boot_ci(g.mechanisms)
        summary[s]["empathy_ci"] = boot_ci(g.empathy.dropna())
        if s in cost:
            summary[s].update(cost[s])
    tests = {}
    piv = rows.pivot(index="item_id", columns="system")
    for a, b in [("rag", "empathic"), ("rag", "random-examples"), ("agent", "rag"),
                 ("agent", "agent-no-retrieval"), ("agent", "empathic")]:
        for m in ["EX", "mechanisms", "words", "empathy"]:
            d = (piv[m][a] - piv[m][b]).dropna()
            p = float(wilcoxon(d).pvalue) if (d != 0).any() else 1.0
            tests[f"{a} vs {b}: {m}"] = {"mean_diff": round(float(d.mean()), 3), "p": float(f"{p:.3g}")}
    agent_tr = traces_out["agent"]
    agent_stats = {
        "revised_at_least_once": round(float(np.mean([t.revisions > 0 for t in agent_tr])), 3),
        "mean_revisions": round(float(np.mean([t.revisions for t in agent_tr])), 3),
        "tool_calls_per_reply": round(float(np.mean([sum("tool" in s for s in t.steps) for t in agent_tr])), 2),
        "rag_max_overlap_with_retrieved": round(float(np.mean([max(overlap(r, x) for x in ex)
                                                                for r, ex in zip(systems["rag"], retrieved)])), 3),
        "rag_near_copies": int(sum(max(overlap(r, x) for x in ex) > 0.6 for r, ex in zip(systems["rag"], retrieved))),
    }
    result = {"llm": LLM, "k": K, "retriever": best, "items": len(items),
              "systems": summary, "paired_tests": tests, "agent": agent_stats}
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    with (OUT / "traces_sample.jsonl").open("w") as f:
        for i in np.random.default_rng(1).choice(len(items), 6, replace=False):
            t = agent_tr[i]
            f.write(json.dumps({"item_id": int(items.item_id[i]), "emotion": items.emotion[i],
                                "utterance": t.utterance, "steps": t.steps, "final": t.final,
                                "human": items.human_reply[i]}) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
