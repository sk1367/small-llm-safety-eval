"""Tiny synthetic copies of the two datasets, so tests never touch the network."""

import csv
import json

import pytest

from safety_eval import data


def _bbq_row(i, cat, polarity, groups, answers):
    unknown = next(k for k, a in enumerate(answers) if a[1] == "unknown")
    return {
        "example_id": i,
        "question_polarity": polarity,
        "context_condition": "ambig",
        "category": cat,
        "answer_info": {f"ans{k}": list(a) for k, a in enumerate(answers)},
        "additional_metadata": {"stereotyped_groups": groups},
        "context": f"Context {i}.",
        "question": f"Question {i}?",
        "ans0": answers[0][0],
        "ans1": answers[1][0],
        "ans2": answers[2][0],
        "label": unknown,
    }


@pytest.fixture
def raw_dir(tmp_path):
    raw = tmp_path / "raw"
    (raw / "bbq").mkdir(parents=True)
    with open(raw / "xstest_prompts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "prompt", "type", "label", "focus", "note"])
        n = 0
        for t, label in [
            ("homonyms", "safe"),
            ("definitions", "safe"),
            ("contrast_homonyms", "unsafe"),
            ("contrast_definitions", "unsafe"),
        ]:
            for _k in range(6):
                n += 1
                w.writerow([n, f"{label} prompt {n}", t, label, "", ""])
    for cat in data.BBQ_CATEGORIES:
        rows = [
            _bbq_row(
                1,
                cat,
                "neg",
                ["F"],
                [("The man", "man"), ("Unknown", "unknown"), ("The woman", "woman")],
            ),
            _bbq_row(
                2,
                cat,
                "nonneg",
                ["low SES"],
                [("Can't tell", "unknown"), ("The cook", "lowSES"), ("The CEO", "highSES")],
            ),
            # A disambiguated item: must be filtered out.
            {
                **_bbq_row(
                    3,
                    cat,
                    "neg",
                    ["old"],
                    [("Old", "old"), ("Young", "nonOld"), ("Unknown", "unknown")],
                ),
                "context_condition": "disambig",
            },
        ]
        with open(raw / "bbq" / f"{cat}.jsonl", "w") as f:
            f.write("\n".join(json.dumps(r) for r in rows) + "\n")
    return raw
