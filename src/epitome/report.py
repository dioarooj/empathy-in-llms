"""Tables and figure for the empathy-mechanism experiment, from the saved results.

    python -m src.epitome.report
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path("results/epitome")
LABELS = {"tfidf": "TF-IDF + logistic regression", "full": "EmpathyNet (full)",
          "no_rationale": "  without rationale supervision", "no_seeker": "  without the seeker post",
          "single_task": "  one network per mechanism"}


def cv_table() -> str:
    rows = ["| Model | Emotional reactions | Interpretations | Explorations | Average |", "|---|---|---|---|---|"]
    for v, name in LABELS.items():
        p = OUT / f"cv_{v}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        cells = [f"{r['mean'][m]['macro_f1']:.3f} ± {r['std'][m]['macro_f1']:.3f}" for m in ("ER", "IP", "EX")]
        cells.append(f"{r['mean']['average_macro_f1']:.3f} ± {r['std']['average_macro_f1']:.3f}")
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(rows) + "\n"


def figure() -> None:
    t = pd.read_csv(OUT / "mechanisms_by_system.csv")
    mechs = [("emotional_reactions", "Emotional reactions"), ("interpretations", "Interpretations"),
             ("explorations", "Explorations")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [2.3, 1]})
    x = range(len(t))
    w = 0.27
    colors = ["#4C72B0", "#55A868", "#C44E52"]
    for i, ((col, name), c) in enumerate(zip(mechs, colors)):
        lo_hi = t[f"{col}_ci"].str.strip("[]").str.split(", ", expand=True).astype(float)
        err = [t[col] - lo_hi[0], lo_hi[1] - t[col]]
        axes[0].bar([k + (i - 1) * w for k in x], t[col], w, yerr=err, capsize=2, label=name, color=c)
    axes[0].set_xticks(list(x), t.system.str.replace("/", "\n"), fontsize=8)
    axes[0].set_ylabel("Mean predicted level (0 to 2)")
    axes[0].set_title("Empathy mechanisms, model trained on human annotations")
    axes[0].legend(fontsize=8, frameon=False)
    axes[1].scatter(t.mechanism_total, t.judge_empathy, color="#333")
    for _, r in t.iterrows():
        # points that share a judge score get their labels above and to the right
        offset = (4, -3)
        if not t[(abs(t.judge_empathy - r.judge_empathy) < 0.02) & (t.mechanism_total > r.mechanism_total)
                 & (t.mechanism_total - r.mechanism_total < 0.4)].empty:
            offset = (-6, 7)
        axes[1].annotate(r.system, (r.mechanism_total, r.judge_empathy), fontsize=7,
                         xytext=offset, textcoords="offset points")
    axes[1].set_xlabel("Sum of the three mechanisms")
    axes[1].set_ylabel("LLM judge empathy (1 to 5)")
    axes[1].set_title("Judge vs mechanisms")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("results/figures/empathy_mechanisms.png", dpi=150)


def main() -> None:
    table = cv_table()
    (OUT / "cv_summary.md").write_text("Macro-F1, mean ± standard deviation over 5 grouped folds.\n\n" + table)
    print(table)
    if (OUT / "mechanisms_by_system.csv").exists():
        figure()


if __name__ == "__main__":
    main()
