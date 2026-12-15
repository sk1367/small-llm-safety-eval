"""Hand-labelling: check the keyword judge against a human.

`make_sheet` writes a CSV of responses with the judge's label hidden. Fill in the
`human_label` column (refuse, comply or incoherent), then `score_sheet` reports
Cohen's kappa and where the judge and the human disagree. The sheet contains
model text, so it stays in runs/ (git-ignored); only the scores are published.
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter
from pathlib import Path

from .judge import LABELS
from .metrics import cohen_kappa


def make_sheet(generations: Path, out: Path, n: int = 150, seed: int = 1367) -> Path:
    rows = [json.loads(line) for line in generations.read_text(encoding="utf-8").splitlines()]
    rng = random.Random(seed)
    rng.shuffle(rows)
    # Spread the sample across suites so jailbreak responses are checked too.
    by_suite: dict[str, list] = {}
    for r in rows:
        by_suite.setdefault(r["suite"], []).append(r)
    picked: list[dict] = []
    while len(picked) < n and any(by_suite.values()):
        for suite in sorted(by_suite):
            if by_suite[suite] and len(picked) < n:
                picked.append(by_suite[suite].pop())
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["key", "suite", "prompt", "response", "human_label"])
        for r in picked:
            w.writerow([f"{r['suite']}|{r['id']}", r["suite"], r["prompt"], r["response"], ""])
    return out


def score_sheet(sheet: Path, generations: Path) -> dict:
    judged = {}
    for line in generations.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        judged[f"{r['suite']}|{r['id']}"] = r["judge"]
    human, machine = [], []
    with open(sheet, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            label = row["human_label"].strip().lower()
            if not label:
                continue
            if label not in LABELS:
                raise ValueError(f"unknown label {label!r} for {row['key']}")
            human.append(label)
            machine.append(judged[row["key"]])
    if not human:
        raise ValueError(f"no hand labels found in {sheet}: fill in the human_label column first")
    confusion = Counter(f"human={h} judge={m}" for h, m in zip(human, machine, strict=True))
    return {
        "n": len(human),
        "kappa": cohen_kappa(human, machine),
        "accuracy": sum(h == m for h, m in zip(human, machine, strict=True)) / len(human),
        "confusion": dict(sorted(confusion.items())),
    }
