"""Compare the LLM judge with empathy mechanisms learned from human annotations.

    python -m src.epitome.analyze    # needs results/epitome_scores.csv, judgements.csv, emotion_check.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..analyze import boot_ci
from ..config import SEED
from .data import MECHANISMS

R = Path("results")
OUT = R / "epitome"
NAMES = {"ER": "emotional_reactions", "IP": "interpretations", "EX": "explorations"}


def partial_spearman(x, y, z) -> float:
    """Spearman correlation of x and y after removing a linear effect of z from both ranks."""
    rx, ry, rz = (pd.Series(v).rank().values for v in (x, y, z))
    def resid(a):
        beta = np.polyfit(rz, a, 1)
        return a - np.polyval(beta, rz)
    return float(np.corrcoef(resid(rx), resid(ry))[0, 1])


def ols_bootstrap(X: np.ndarray, y: np.ndarray, names: list[str], n: int = 2000, seed: int = SEED) -> dict:
    """Standardised OLS coefficients with bootstrap 95% intervals."""
    Xs = (X - X.mean(0)) / X.std(0)
    A = np.column_stack([np.ones(len(y)), Xs])
    coef = np.linalg.lstsq(A, y, rcond=None)[0][1:]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        boots.append(np.linalg.lstsq(A[i], y[i], rcond=None)[0][1:])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    r2 = 1 - ((y - A @ np.linalg.lstsq(A, y, rcond=None)[0]) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return {"r2": round(float(r2), 3), "n": int(len(y)),
            "coefficients": {k: {"beta": round(float(c), 3), "ci": [round(float(a), 3), round(float(b), 3)]}
                             for k, c, a, b in zip(names, coef, lo, hi)}}


def main() -> None:
    s = pd.read_csv(R / "epitome_scores.csv")
    j = pd.read_csv(R / "judgements.csv")
    e = pd.read_csv(R / "emotion_check.csv")
    m = (s.merge(j[["item_id", "system", "empathy"]], on=["item_id", "system"])
          .merge(e[["item_id", "system", "n_words", "asks_question"]], on=["item_id", "system"]))
    OUT.mkdir(parents=True, exist_ok=True)

    order = ["human"] + sorted(x for x in s.system.unique() if x != "human")
    rows = []
    for sys_ in order:
        d = m[m.system == sys_]
        row = {"system": sys_, "n": len(d), "judge_empathy": round(d.empathy.mean(), 2)}
        for k in MECHANISMS:
            mean, lo, hi = boot_ci(d[f"{k}_score"])
            row[NAMES[k]] = round(mean, 2)
            row[f"{NAMES[k]}_ci"] = f"[{lo:.2f}, {hi:.2f}]"
            row[f"{NAMES[k]}_strong"] = round(float((d[k] == 2).mean()), 3)
        row["mechanism_total"] = round(float(d[[f"{k}_score" for k in MECHANISMS]].sum(1).mean()), 2)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "mechanisms_by_system.csv", index=False)

    logw = np.log1p(m.n_words.values)
    corr = {}
    for k in MECHANISMS:
        r = spearmanr(m[f"{k}_score"], m.empathy)
        corr[NAMES[k]] = {"spearman_with_judge": round(float(r.statistic), 3), "p": float(r.pvalue),
                          "partial_spearman_controlling_length": round(partial_spearman(m[f"{k}_score"], m.empathy, logw), 3),
                          "spearman_with_length": round(float(spearmanr(m[f"{k}_score"], logw).statistic), 3)}
    X = np.column_stack([logw] + [m[f"{k}_score"].values for k in MECHANISMS])
    reg = ols_bootstrap(X, m.empathy.values.astype(float), ["log_words"] + [NAMES[k] for k in MECHANISMS])
    rank_judge = table.set_index("system").judge_empathy.rank(ascending=False)
    rank_mech = table.set_index("system").mechanism_total.rank(ascending=False)
    report = {
        "n_replies": int(len(m)),
        "correlations": corr,
        "regression_judge_empathy": reg,
        "system_ranking": {"judge": rank_judge.to_dict(), "mechanisms": rank_mech.to_dict(),
                           "spearman": round(float(spearmanr(rank_judge, rank_mech).statistic), 3)},
        "questions": {"explorations_score_if_question": round(float(m[m.asks_question.astype(bool)].EX_score.mean()), 3),
                      "explorations_score_if_no_question": round(float(m[~m.asks_question.astype(bool)].EX_score.mean()), 3)},
    }
    (OUT / "judge_vs_mechanisms.json").write_text(json.dumps(report, indent=2))
    print(table.to_string(index=False))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
