"""Draw the figures from the saved result tables (no GPU needed).

    python -m src.figures
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path("results")
F = R / "figures"
GREY, LIGHT, DARK, HUMAN = "#9a9a9a", "#9db4d6", "#2b5c9e", "#3a8a5f"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def colour(s: str) -> str:
    return DARK if s.endswith("empathic") else LIGHT if s.endswith("plain") else HUMAN if s == "human" else GREY


def judge_scores(t: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    for ax, k in zip(axes, ["empathy", "relevance", "fluency"]):
        ci = np.array([[float(v) for v in c.strip("[]").split(", ")] for c in t[f"{k}_ci"]])
        err = np.abs(ci.T - t[k].values)
        ax.barh(range(len(t)), t[k], xerr=err, color=[colour(s) for s in t.system], capsize=3)
        ax.set_xlim(1, 5.05)
        ax.set_title(k.capitalize())
        ax.invert_yaxis()
    axes[0].set_yticks(range(len(t)), t.system)
    fig.suptitle("Judge ratings (Phi-3.5-mini, 1 to 5), means with bootstrap 95% CIs", y=0.98)
    fig.tight_layout()
    fig.savefig(F / "judge_scores.png", dpi=150)


def length_bias(b: dict) -> None:
    d = b["empathy_by_reply_length_words"]
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.bar(list(d), [v["mean"] for v in d.values()], color=DARK)
    for i, v in enumerate(d.values()):
        ax.text(i, v["mean"] + 0.05, f'{v["mean"]:.2f}\nn={v["n"]}', ha="center", va="bottom", fontsize=8)
    ax.set_ylim(1, 5.6)
    ax.set_xlabel("Reply length (words)")
    ax.set_ylabel("Mean judged empathy")
    ax.set_title("Longer replies receive higher empathy ratings")
    fig.tight_layout()
    fig.savefig(F / "length_bias.png", dpi=150)


def cheerful(t: pd.DataFrame) -> None:
    s = t.dropna(subset=["cheerful_mismatch"])
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.barh(range(len(s)), s.cheerful_mismatch * 100, color=[colour(x) for x in s.system])
    ax.set_yticks(range(len(s)), s.system)
    ax.invert_yaxis()
    ax.set_xlabel("% of replies to negative situations classified as joy")
    fig.tight_layout()
    fig.savefig(F / "cheerful_mismatch.png", dpi=150)


def main() -> None:
    F.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(R / "summary.csv")
    judge_scores(t)
    cheerful(t)
    length_bias(json.loads((R / "judge_bias.json").read_text()))


if __name__ == "__main__":
    main()
