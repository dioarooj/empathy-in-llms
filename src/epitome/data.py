"""EPITOME data: Reddit mental-health support replies annotated by trained crowdworkers
for three empathy communication mechanisms (Sharma et al., 2020):

- Emotional Reactions (ER): expressing warmth, compassion or concern;
- Interpretations (IP): communicating an understanding of the seeker's feelings or experience;
- Explorations (EX): improving understanding by exploring the seeker's feelings or situation.

Each is rated 0 (none), 1 (weak) or 2 (strong), and annotators mark the words
(rationales) that justify the rating. The three files contain the same 3,084
seeker-response pairs in the same order.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

BASE = "https://raw.githubusercontent.com/behavioral-data/Empathy-Mental-Health/master/dataset/"
FILES = {"ER": "emotional-reactions-reddit.csv", "IP": "interpretations-reddit.csv",
         "EX": "explorations-reddit.csv"}
MECHANISMS = list(FILES)
RAW = Path("data/raw/epitome")


def load_epitome() -> pd.DataFrame:
    """One row per seeker-response pair with the level and rationale of each mechanism."""
    RAW.mkdir(parents=True, exist_ok=True)
    frames = {}
    for mech, name in FILES.items():
        path = RAW / name
        if not path.exists():
            r = requests.get(BASE + name, timeout=120)
            r.raise_for_status()
            path.write_bytes(r.content)
        frames[mech] = pd.read_csv(path)
    base = frames["ER"][["sp_id", "rp_id", "seeker_post", "response_post"]].copy()
    for mech, f in frames.items():
        if not (f.rp_id.values == base.rp_id.values).all():
            raise ValueError(f"{mech} file is not aligned with the ER file")
        base[mech] = f.level.astype(int).values
        base[f"{mech}_rationale"] = f.rationales.fillna("").astype(str).values
    base["seeker_post"] = base.seeker_post.fillna("").astype(str)
    base["response_post"] = base.response_post.fillna("").astype(str)
    return base
