"""Step 4: aggregate scores with bootstrap 95% confidence intervals, test the effect
of the empathic system prompt, and draw the figures.

    python -m src.analyze
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from .config import SEED

R = Path("results")
DIMS = ["empathy", "relevance", "fluency"]


def boot_ci(x, n=2000, seed=SEED):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n, len(x))).mean(1)
    return x.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def main() -> None:
    j = pd.read_csv(R / "judgements.csv")
    e = pd.read_csv(R / "emotion_check.csv")
    order = (["human"] + sorted(s for s in j.system.unique() if "/" in s and not s.startswith("control"))
             + ["control/shuffled-human"])

    rows = []
    for s in order:
        d = j[j.system == s]
        row = {"system": s, "n": len(d)}
        for k in DIMS:
            m, lo, hi = boot_ci(d[k])
            row[k] = round(m, 2)
            row[f"{k}_ci"] = f"[{lo:.2f}, {hi:.2f}]"
        es = e[e.system == s]
        if len(es):
            neg = es[es.valence == "negative"]
            row["cheerful_mismatch"] = round((neg.reply_emotion == "joy").mean(), 3)
            row["question_rate"] = round(es.asks_question.mean(), 3)
            row["mean_words"] = round(es.n_words.mean(), 1)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(R / "summary.csv", index=False)
    (R / "SUMMARY.md").write_text(table.to_markdown(index=False) + "\n")
    print(table.to_string(index=False))

    # Paired test: empathic vs plain prompt, per model, on empathy scores.
    tests = {}
    for model in sorted({s.split("/")[0] for s in order if "/" in s and not s.startswith("control")}):
        a = j[j.system == f"{model}/plain"].set_index("item_id").empathy
        b = j[j.system == f"{model}/empathic"].set_index("item_id").empathy
        ab = pd.concat([a, b], axis=1, keys=["plain", "empathic"]).dropna()
        stat = wilcoxon(ab.empathic, ab.plain) if (ab.empathic != ab.plain).any() else None
        tests[model] = {"mean_plain": round(ab.plain.mean(), 2), "mean_empathic": round(ab.empathic.mean(), 2),
                        "diff": round((ab.empathic - ab.plain).mean(), 2),
                        "wilcoxon_p": float(stat.pvalue) if stat else None, "n": len(ab)}
    (R / "prompt_effect.json").write_text(json.dumps(tests, indent=2))
    print(json.dumps(tests, indent=2))


    # Judge bias checks: reply length, ceiling effect, questions.
    m = j.merge(e[["item_id", "system", "n_words", "reply_emotion", "asks_question"]], on=["item_id", "system"])
    models = m[m.system.str.contains("/")]
    human = m[m.system == "human"]
    def rho(d):
        r = spearmanr(d.n_words, d.empathy)
        return {"rho": round(float(r.statistic), 3), "p": float(r.pvalue), "n": len(d)}
    bins = pd.cut(m.n_words, [0, 10, 20, 40, 10_000], labels=["1-10", "11-20", "21-40", "41+"])
    bias = {
        "spearman_length_vs_empathy": {"all_replies": rho(m), "model_replies": rho(models), "human_replies": rho(human)},
        "empathy_by_reply_length_words": {k: {"mean": round(g.empathy.mean(), 2), "n": len(g)}
                                          for k, g in m.groupby(bins, observed=True)},
        "share_of_replies_with_max_empathy_score": (m.empathy == 5).groupby(m.system).mean().round(3).to_dict(),
        "mean_empathy_by_whether_reply_asks_question": {
            "no_question": round(m[~m.asks_question.astype(bool)].empathy.mean(), 2),
            "asks_question": round(m[m.asks_question.astype(bool)].empathy.mean(), 2)},
    }
    (R / "judge_bias.json").write_text(json.dumps(bias, indent=2))
    e.groupby(["system", "reply_emotion"]).size().unstack(fill_value=0).to_csv(R / "reply_emotions.csv")
    print(json.dumps(bias, indent=2))

    from .figures import main as draw
    draw()

if __name__ == "__main__":
    main()
