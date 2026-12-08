"""Load EmpatheticDialogues (Rashkin et al., 2019) and sample conversation openers.

Each sampled item is the speaker's first utterance (the opener), the situation's
emotion label, and the human listener's real reply, which serves as a reference.
"""
from __future__ import annotations

import io
import tarfile
from pathlib import Path

import pandas as pd
import requests

from .config import N_DIALOGUES, SEED, valence

URL = "https://dl.fbaipublicfiles.com/parlai/empatheticdialogues/empatheticdialogues.tar.gz"
RAW = Path("data/raw")


def _read_split(split: str) -> pd.DataFrame:
    path = RAW / f"{split}.csv"
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        tar = tarfile.open(fileobj=io.BytesIO(requests.get(URL, timeout=120).content))
        for m in tar.getmembers():
            if m.name.endswith(".csv"):
                (RAW / Path(m.name).name).write_bytes(tar.extractfile(m).read())
    rows = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for line in lines[1:]:
        f = line.split(",")
        if len(f) < 6:
            continue
        rows.append({"conv_id": f[0], "utterance_idx": int(f[1]), "emotion": f[2],
                     "situation": f[3].replace("_comma_", ","),
                     "utterance": f[5].replace("_comma_", ",").strip()})
    return pd.DataFrame(rows)


def load_openers(split: str = "test", n: int = N_DIALOGUES, seed: int = SEED) -> pd.DataFrame:
    df = _read_split(split)
    first = df[df.utterance_idx == 1].set_index("conv_id")
    second = df[df.utterance_idx == 2].set_index("conv_id")["utterance"].rename("human_reply")
    items = first.join(second, how="inner").reset_index()
    items = items[items.utterance.str.len().between(20, 400)]
    per = max(1, n // items.emotion.nunique())
    sample = (items.sample(frac=1, random_state=seed).groupby("emotion").head(per)
                   .sort_values(["emotion", "conv_id"]).reset_index(drop=True))
    sample["valence"] = sample.emotion.map(valence)
    sample["item_id"] = range(len(sample))
    return sample[["item_id", "conv_id", "emotion", "valence", "situation", "utterance", "human_reply"]]
