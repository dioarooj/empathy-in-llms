"""Retrievers over a corpus of real human listener replies, and how to evaluate them.

Three retrievers and a fusion:
  BM25         written from scratch on a sparse term-document matrix (Okapi BM25, k1=1.2, b=0.75)
  TF-IDF       cosine similarity of word uni- and bigrams (scikit-learn)
  Dense        sentence embeddings (sentence-transformers, all-MiniLM-L6-v2), cosine
  Hybrid       reciprocal rank fusion of BM25 and dense (Cormack et al., 2009)

Every retriever has the same interface: ``search(queries, k) -> (indices, scores)``.
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
from scipy import sparse

TOKEN = re.compile(r"[a-z0-9']+")
STOP = frozenset(
    "a an the and or but if of to in on at for with by from as is am are was were be been being "
    "i me my we our you your he him his she her it its they them their this that these those "
    "so just do did does have has had will would can could".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        toks = [tokenize(d) for d in docs]
        self.vocab = {w: i for i, w in enumerate(sorted({w for t in toks for w in t}))}
        rows, cols, vals = [], [], []
        for j, t in enumerate(toks):
            for w, c in Counter(t).items():
                rows.append(self.vocab[w]); cols.append(j); vals.append(c)
        tf = sparse.csr_matrix((vals, (rows, cols)), shape=(len(self.vocab), len(docs)), dtype=float)
        lengths = np.array([len(t) for t in toks], float)
        avg = lengths.mean() if len(lengths) else 1.0
        df = np.diff(tf.indptr)  # documents containing each term (CSR rows are terms)
        n = len(docs)
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        # Precompute the BM25 weight of every (term, doc) pair.
        tf = tf.tocoo()
        norm = k1 * (1 - b + b * lengths[tf.col] / avg)
        w = tf.data * (k1 + 1) / (tf.data + norm) * self.idf[tf.row]
        self.weights = sparse.csr_matrix((w, (tf.row, tf.col)), shape=tf.shape)

    def query_matrix(self, queries: list[str]) -> sparse.csr_matrix:
        rows, cols = [], []
        for i, q in enumerate(queries):
            for w in set(tokenize(q)):
                if w in self.vocab:
                    rows.append(i); cols.append(self.vocab[w])
        return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)),
                                 shape=(len(queries), len(self.vocab)))

    def scores(self, queries: list[str]) -> np.ndarray:
        return np.asarray((self.query_matrix(queries) @ self.weights).todense())

    def search(self, queries: list[str], k: int = 5):
        return top_k(self.scores(queries), k)


class TfidfRetriever:
    def __init__(self, docs: list[str]):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                   tokenizer=tokenize, token_pattern=None, lowercase=False)
        self.matrix = self.vec.fit_transform(docs)

    def scores(self, queries: list[str]) -> np.ndarray:
        return np.asarray((self.vec.transform(queries) @ self.matrix.T).todense())

    def search(self, queries: list[str], k: int = 5):
        return top_k(self.scores(queries), k)


class DenseRetriever:
    MODEL = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self, docs: list[str], encoder=None, batch_size: int = 256):
        if encoder is None:
            from sentence_transformers import SentenceTransformer
            encoder = SentenceTransformer(self.MODEL)
        self.encoder, self.batch_size = encoder, batch_size
        self.matrix = self.encode(docs)

    def encode(self, texts: list[str]) -> np.ndarray:
        e = np.asarray(self.encoder.encode(list(texts), batch_size=self.batch_size,
                                           normalize_embeddings=True), dtype=np.float32)
        return e / np.linalg.norm(e, axis=1, keepdims=True).clip(1e-9)

    def scores(self, queries: list[str]) -> np.ndarray:
        return self.encode(queries) @ self.matrix.T

    def search(self, queries: list[str], k: int = 5):
        return top_k(self.scores(queries), k)


class HybridRetriever:
    """Reciprocal rank fusion: score = sum over retrievers of 1 / (c + rank)."""

    def __init__(self, retrievers: list, c: int = 60, depth: int = 100):
        self.retrievers, self.c, self.depth = retrievers, c, depth

    def search(self, queries: list[str], k: int = 5):
        fused = [dict() for _ in queries]
        for r in self.retrievers:
            idx, _ = r.search(queries, self.depth)
            for qi, row in enumerate(idx):
                for rank, d in enumerate(row, start=1):
                    fused[qi][d] = fused[qi].get(d, 0.0) + 1.0 / (self.c + rank)
        out_i = np.zeros((len(queries), k), int)
        out_s = np.zeros((len(queries), k))
        for qi, f in enumerate(fused):
            best = sorted(f.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
            out_i[qi] = [d for d, _ in best]
            out_s[qi] = [s for _, s in best]
        return out_i, out_s


def top_k(scores: np.ndarray, k: int):
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.take_along_axis(scores, part, 1).argsort(axis=1)[:, ::-1]
    idx = np.take_along_axis(part, order, 1)
    return idx, np.take_along_axis(scores, idx, 1)


# ------------------------------------------------------------------ evaluation

def label_metrics(retrieved_labels: np.ndarray, query_labels: np.ndarray, k: int) -> dict:
    """Ranking metrics where a hit is a retrieved document with the query's label.

    precision@k, MRR (first hit within the retrieved list) and nDCG@k with
    binary gains. Retrieving situations with the same emotion is what makes a
    human example useful as a guide for the reply.
    """
    hits = retrieved_labels[:, :k] == np.asarray(query_labels)[:, None]
    first = np.where(hits.any(1), hits.argmax(1) + 1, np.inf)
    discounts = 1 / np.log2(np.arange(2, k + 2))
    dcg = (hits * discounts).sum(1)
    ideal = discounts.sum()  # every class has far more than k documents
    return {f"precision@{k}": float(hits.mean()),
            "mrr": float(np.mean(1 / first)),
            f"ndcg@{k}": float(np.mean(dcg / ideal))}
