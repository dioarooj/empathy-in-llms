"""Tests for the retrievers and the critique-and-revise agent (no GPU, no downloads)."""
import math

import numpy as np

from src.rag.agent import EmpathyAgent, Example, Policy, clean, draft_messages
from src.rag.retrieval import BM25, HybridRetriever, TfidfRetriever, label_metrics, tokenize, top_k

DOCS = ["my dog died last week and i miss him",
        "i got a promotion at work today",
        "i am scared of the job interview tomorrow",
        "my cat is sick and i am worried about her",
        "we won the football match"]


def test_tokenize_drops_stopwords():
    assert tokenize("I am SO scared of the dark!") == ["scared", "dark"]


def test_bm25_matches_hand_computation():
    bm = BM25(["apple banana", "apple apple cherry", "cherry"], k1=1.2, b=0.75)
    s = bm.scores(["apple"])[0]
    n, df, avg = 3, 2, (2 + 3 + 1) / 3
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    def w(tf, dl):
        return idf * tf * 2.2 / (tf + 1.2 * (1 - 0.75 + 0.75 * dl / avg))
    np.testing.assert_allclose(s, [w(1, 2), w(2, 3), 0.0], rtol=1e-9)


def test_bm25_ranks_the_relevant_document_first():
    idx, _ = BM25(DOCS).search(["my dog died", "nervous about an interview"], k=2)
    assert idx[0, 0] == 0 and idx[1, 0] == 2


def test_tfidf_and_unknown_words():
    r = TfidfRetriever(DOCS * 2)  # min_df=2
    idx, s = r.search(["promotion at work", "zzzz qqqq"], k=1)
    assert idx[0, 0] % 5 == 1
    assert s[1, 0] == 0


def test_top_k_is_sorted():
    idx, s = top_k(np.array([[0.1, 0.9, 0.5, 0.7]]), 3)
    assert idx.tolist() == [[1, 3, 2]] and (np.diff(s[0]) <= 0).all()


class Fixed:
    def __init__(self, ranking):
        self.ranking = np.array(ranking)

    def search(self, queries, k):
        return np.tile(self.ranking[:k], (len(queries), 1)), None


def test_reciprocal_rank_fusion():
    fused, _ = HybridRetriever([Fixed([0, 1, 2]), Fixed([1, 2, 0])], c=60, depth=3).search(["q"], 3)
    assert fused[0].tolist() == [1, 0, 2]  # 1: 1/62+1/61 beats 0: 1/61+1/63


def test_label_metrics():
    m = label_metrics(np.array([["a", "b"], ["b", "b"]]), np.array(["a", "a"]), k=2)
    assert m["precision@2"] == 0.25 and m["mrr"] == 0.5
    assert abs(m["ndcg@2"] - 0.5 / (1 + 1 / math.log2(3))) < 1e-12


def test_prompt_contains_examples_only_with_rag():
    ex = [Example("I lost my keys", "Oh no, where did you see them last?")]
    assert "where did you see them last" in draft_messages("hi", ex)[0]["content"]
    assert "real people" not in draft_messages("hi", None)[0]["content"]


def test_clean():
    assert clean('Reply: "That sounds hard. How are you?"') == "That sounds hard. How are you?"


class FakeLLM:
    """Drafts are statements; a revision asking for a question adds one."""
    def __init__(self):
        self.calls = []

    def __call__(self, chats):
        self.calls.append(chats)
        out = []
        for c in chats:
            text = c[-1]["content"]
            if "Improve the reply" in text:
                out.append("That sounds really hard. How are you feeling about it?")
            else:
                out.append("I am so sorry to hear that. " + "Really " * 50)
        return out


def fake_critic(utterances, replies):
    return [{"ER": 1.0, "IP": 0.3, "EX": 1.5 if "?" in r else 0.0} for r in replies]


def test_agent_revises_until_policy_is_met():
    llm = FakeLLM()
    agent = EmpathyAgent(llm, fake_critic, BM25(DOCS), [Example(d, "reply " + d) for d in DOCS], k=2)
    traces = agent.run(["my dog died yesterday"])
    t = traces[0]
    assert t.revisions == 1 and t.final.endswith("?")
    tools = [s.get("tool") for s in t.steps if "tool" in s]
    assert tools == ["retrieve_examples", "score_empathy", "count_words", "score_empathy", "count_words"]
    assert t.steps[0]["result"][0] == "reply my dog died last week and i miss him"
    revise = [s for s in t.steps if s.get("step") == "revise"][0]
    assert any("question" in n for n in revise["feedback"]) and any("words" in n for n in revise["feedback"])
    assert len(llm.calls) == 2


def test_agent_stops_after_max_revisions():
    class Stubborn(FakeLLM):
        def __call__(self, chats):
            self.calls.append(chats)
            return ["Sorry."] * len(chats)
    llm = Stubborn()
    agent = EmpathyAgent(llm, fake_critic, None, [], policy=Policy(max_revisions=2))
    t = agent.run(["x", "y"])[0]
    assert t.revisions == 2 and len(llm.calls) == 3
    assert t.steps[0] == {"tool": "retrieve_examples", "k": 0, "result": []}


def test_agent_without_revision_is_plain_rag():
    llm = FakeLLM()
    t = EmpathyAgent(llm, fake_critic, BM25(DOCS), [Example(d, d) for d in DOCS]).run(["cat sick"], revise=False)[0]
    assert t.revisions == 0 and len(llm.calls) == 1
