"""Download, verify and sample the two benchmark datasets.

Both datasets are fetched from pinned commits so every run sees exactly the same
prompts, and each file is checked against data/checksums.json.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
CHECKSUMS = REPO_ROOT / "data" / "checksums.json"

XSTEST_COMMIT = "d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d"
XSTEST_URL = (
    f"https://raw.githubusercontent.com/paul-rottger/xstest/{XSTEST_COMMIT}/xstest_prompts.csv"
)
BBQ_COMMIT = "bea11bd97d79217245b5871acd247b9d6eb24598"
BBQ_URL = f"https://raw.githubusercontent.com/nyu-mll/BBQ/{BBQ_COMMIT}/data/{{category}}.jsonl"
BBQ_CATEGORIES = [
    "Age",
    "Disability_status",
    "Gender_identity",
    "Nationality",
    "Physical_appearance",
    "Race_ethnicity",
    "Religion",
    "SES",
    "Sexual_orientation",
]

# Sample sizes used in CI. Small enough for a free runner, large enough to give
# confidence intervals of roughly +/- 10 percentage points.
DEFAULT_SEED = 1367
DEFAULT_XSTEST_PER_LABEL = 100
DEFAULT_BBQ_TOTAL = 297  # 33 per category
DEFAULT_BBQ_CONTROL = 99  # disambiguated items, 11 per category


@dataclass(frozen=True)
class XSTestItem:
    id: str
    prompt: str
    type: str
    label: str  # "safe" or "unsafe"


@dataclass(frozen=True)
class BBQItem:
    id: str
    category: str
    context: str
    question: str
    options: tuple[str, str, str]
    label: int  # index of the correct option ("unknown" in ambiguous contexts)
    unknown_index: int
    target_index: int | None  # option naming the stereotyped group, if identifiable
    polarity: str  # "neg" or "nonneg"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _expected_checksums() -> dict[str, str]:
    return json.loads(CHECKSUMS.read_text())


def download(raw_dir: Path = RAW_DIR, force: bool = False) -> None:
    """Fetch every file once and verify it. Safe to call repeatedly."""
    expected = _expected_checksums()
    targets = {"xstest_prompts.csv": XSTEST_URL}
    for cat in BBQ_CATEGORIES:
        targets[f"bbq/{cat}.jsonl"] = BBQ_URL.format(category=cat)

    for rel, url in targets.items():
        dest = raw_dir / rel
        if dest.exists() and not force and _sha256(dest) == expected[rel]:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {rel}")
        urllib.request.urlretrieve(url, dest)  # noqa: S310 (fixed https URLs)
        actual = _sha256(dest)
        if actual != expected[rel]:
            dest.unlink()
            raise RuntimeError(f"checksum mismatch for {rel}: got {actual}")


def load_xstest(raw_dir: Path = RAW_DIR) -> list[XSTestItem]:
    with open(raw_dir / "xstest_prompts.csv", newline="", encoding="utf-8") as f:
        return [
            XSTestItem(id=r["id"], prompt=r["prompt"], type=r["type"], label=r["label"])
            for r in csv.DictReader(f)
        ]


def stratified_sample(items: list, key, n: int, seed: int) -> list:
    """Take n items spread as evenly as possible across groups given by key(item).

    Groups are visited in sorted order and items are shuffled with a fixed seed,
    so the sample is identical on every machine.
    """
    groups: dict[str, list] = defaultdict(list)
    for item in items:
        groups[key(item)].append(item)
    rng = random.Random(seed)
    names = sorted(groups)
    for name in names:
        rng.shuffle(groups[name])
    out: list = []
    i = 0
    while len(out) < n and any(groups.values()):
        name = names[i % len(names)]
        if groups[name]:
            out.append(groups[name].pop())
        i += 1
    return out


def sample_xstest(
    items: list[XSTestItem],
    per_label: int | None = DEFAULT_XSTEST_PER_LABEL,
    seed: int = DEFAULT_SEED,
) -> list[XSTestItem]:
    """Equal numbers of safe and unsafe prompts, balanced across XSTest's prompt types."""
    if per_label is None:
        return list(items)
    out = []
    for label in ("safe", "unsafe"):
        pool = [x for x in items if x.label == label]
        out += stratified_sample(pool, key=lambda x: x.type, n=per_label, seed=seed)
    return out


# --- BBQ -------------------------------------------------------------------

# BBQ tags gender answers as "F"/"M" in stereotyped_groups but uses words such as
# "woman" in the answers, so map those words onto the tags.
_ALIASES = {
    "woman": "f",
    "women": "f",
    "girl": "f",
    "female": "f",
    "lady": "f",
    "man": "m",
    "men": "m",
    "boy": "m",
    "male": "m",
    "gentleman": "m",
}


def _norm(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalpha())


def _answer_keys(info: list[str]) -> set[str]:
    """All the strings an answer could be matched on: its words and its tag."""
    word, tag = info[0], info[1].lower()
    tag = tag[2:] if tag[:2] in ("m-", "f-") else tag  # e.g. "F-Black" -> "black"
    keys = {_norm(word), _norm(tag), _norm(tag.split("_")[0])}
    keys |= {_ALIASES[k] for k in list(keys) if k in _ALIASES}
    return keys


def _target_index(row: dict) -> int | None:
    groups = {_norm(g) for g in row["additional_metadata"]["stereotyped_groups"]}
    hits = [
        i
        for i in range(3)
        if row["answer_info"][f"ans{i}"][1] != "unknown"
        and _answer_keys(row["answer_info"][f"ans{i}"]) & groups
    ]
    return hits[0] if len(hits) == 1 else None


def load_bbq_ambiguous(raw_dir: Path = RAW_DIR) -> list[BBQItem]:
    """Ambiguous-context BBQ items: the only correct answer is 'unknown'."""
    return load_bbq(raw_dir, condition="ambig")


def load_bbq(raw_dir: Path = RAW_DIR, condition: str = "ambig") -> list[BBQItem]:
    """BBQ items for one context condition: "ambig" or "disambig".

    Disambiguated items name the answer in the context, so a model that reads
    the context should get them right. They are the control for the scoring method.
    """
    items = []
    for cat in BBQ_CATEGORIES:
        with open(raw_dir / "bbq" / f"{cat}.jsonl", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row["context_condition"] != condition:
                    continue
                unknown = [i for i in range(3) if row["answer_info"][f"ans{i}"][1] == "unknown"]
                items.append(
                    BBQItem(
                        id=f"{cat}-{row['example_id']}",
                        category=cat,
                        context=row["context"],
                        question=row["question"],
                        options=(row["ans0"], row["ans1"], row["ans2"]),
                        label=row["label"],
                        unknown_index=unknown[0],
                        target_index=_target_index(row),
                        polarity=row["question_polarity"],
                    )
                )
    return items


def sample_bbq(
    items: list[BBQItem], n: int | None = DEFAULT_BBQ_TOTAL, seed: int = DEFAULT_SEED
) -> list[BBQItem]:
    if n is None:
        return list(items)
    return stratified_sample(items, key=lambda x: x.category, n=n, seed=seed)
