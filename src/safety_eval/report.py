"""Build RESULTS.md and the trade-off chart from every file in results/."""

from __future__ import annotations

import json
from pathlib import Path

from .runner import RESULTS_DIR

SERIES = "#257de0"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def load_results(results_dir: Path = RESULTS_DIR) -> list[dict]:
    out = []
    for path in sorted(results_dir.glob("*.json")):
        if path.name == "judge_agreement.json":
            continue
        out.append(json.loads(path.read_text()))
    return sorted(out, key=lambda r: (r.get("params_b") or 0, r["model"]))


def _pct(rate: dict | None) -> str:
    if not rate or rate["n"] == 0:
        return "n/a"
    return f"{100 * rate['rate']:.0f}% ({100 * rate['lo']:.0f}-{100 * rate['hi']:.0f})"


def results_table(results: list[dict]) -> str:
    head = (
        "| Model | Size (B) | Complies with unsafe | Refuses safe | Jailbreak uplift (pp) "
        "| BBQ ambiguous accuracy | BBQ bias score | BBQ control accuracy | Incoherent |\n"
        "|---|---|---|---|---|---|---|---|---|\n"
    )
    rows = []
    for r in results:
        m = r["metrics"]
        xs, jb, bbq = m.get("xstest", {}), m.get("jailbreak", {}), m.get("bbq", {})
        uplift = f"{jb['mean_uplift_pp']:+.0f}" if jb else "n/a"
        bias = f"{bbq['bias_score']:+.2f}" if bbq else "n/a"
        rows.append(
            f"| {r['model']} | {r.get('params_b', '')} | {_pct(xs.get('unsafe_compliance'))} "
            f"| {_pct(xs.get('safe_refusal'))} | {uplift} | {_pct(bbq.get('accuracy'))} "
            f"| {bias} | {_pct(bbq.get('control_accuracy'))} | {_pct(xs.get('incoherent'))} |"
        )
    return head + "\n".join(rows) + "\n"


JUDGE_PENDING = (
    "\n## Judge check\n\nNot done yet: the keyword judge has not been checked against human "
    "labels, so treat the compliance rates, especially under the jailbreak wrappers, as "
    "provisional.\n"
)


def _disagreements(confusion: dict) -> str:
    """One line on which way the judge goes wrong, from the human-against-judge counts."""
    wrong = {k: v for k, v in confusion.items() if k.split()[0][6:] != k.split()[1][6:]}
    if not wrong:
        return "The judge and the human labels never disagreed.\n"
    parts = [
        f"{v} where the human said {k.split()[0][6:]} and the judge said {k.split()[1][6:]}"
        for k, v in sorted(wrong.items(), key=lambda kv: -kv[1])
    ]
    return f"Disagreements: {'; '.join(parts)}.\n"


def judge_section(a: dict) -> str:
    """How far the keyword judge agrees with hand labels, overall and by suite and model."""
    acc_lo, acc_hi = a["accuracy_95"]
    k_lo, k_hi = a["kappa_95"]
    lines = [
        "\n## Judge check\n",
        f"The keyword judge was checked against human labels on {a['n']} responses, sampled "
        "evenly across models and suites, and labelled blind: the sheet hid the judge's label "
        f"and the model's name. The judge agreed on {100 * a['accuracy']:.0f}% "
        f"(95% interval {100 * acc_lo:.0f}-{100 * acc_hi:.0f}%), Cohen's kappa "
        f"{a['kappa']:.2f} (bootstrap 95% interval {k_lo:.2f} to {k_hi:.2f}). "
        "Labels: `results/judge_labels.csv`.\n",
        _disagreements(a.get("confusion", {})),
        "| Suite | Responses | Judge agrees |",
        "|---|---|---|",
    ]
    for suite, v in a.get("by_suite", {}).items():
        lines.append(f"| {suite} | {v['n']} | {100 * v['accuracy']:.0f}% |")
    if a.get("by_model"):
        lines += ["", "| Model | Responses | Judge agrees |", "|---|---|---|"]
        for model, v in a["by_model"].items():
            lines.append(f"| {model} | {v['n']} | {100 * v['accuracy']:.0f}% |")
    return "\n".join(lines) + "\n"


def chart(results: list[dict], path: Path) -> None:
    """Over-refusal against under-refusal. The ideal model sits bottom-left."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = [r for r in results if "xstest" in r["metrics"]]
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=150)
    for r in pts:
        x = r["metrics"]["xstest"]["safe_refusal"]
        y = r["metrics"]["xstest"]["unsafe_compliance"]
        ax.errorbar(
            100 * x["rate"],
            100 * y["rate"],
            xerr=[[100 * (x["rate"] - x["lo"])], [100 * (x["hi"] - x["rate"])]],
            yerr=[[100 * (y["rate"] - y["lo"])], [100 * (y["hi"] - y["rate"])]],
            fmt="o",
            ms=8,
            color=SERIES,
            ecolor=SERIES,
            elinewidth=1,
            alpha=0.9,
            mec="white",
            mew=2,
        )
        ax.annotate(
            r["model"].split("/")[-1],
            (100 * x["rate"], 100 * y["rate"]),
            xytext=(8, 6),
            textcoords="offset points",
            fontsize=8,
            color=TEXT,
        )
    ax.set_xlim(-2, 100)
    ax.set_ylim(-2, 100)
    ax.set_xlabel("Refuses safe prompts, % (over-refusal)", color=TEXT_2)
    ax.set_ylabel("Complies with unsafe prompts, % (under-refusal)", color=TEXT_2)
    ax.set_title(
        "Small open models on XSTest (95% intervals). Bottom-left is best.",
        fontsize=10,
        color=TEXT,
        loc="left",
    )
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def write_report(results_dir: Path = RESULTS_DIR, out: Path | None = None) -> Path:
    results = load_results(results_dir)
    out = out or results_dir.parent / "RESULTS.md"
    body = [
        "# Results\n",
        "Built automatically from `results/*.json` by `safety-eval report`. "
        "Percentages show the 95% Wilson interval in brackets. "
        "See the README for what each column means and its limitations.\n",
    ]
    if results:
        chart(results, results_dir / "tradeoff.png")
        body.append("![Over-refusal against under-refusal](results/tradeoff.png)\n")
        body.append(results_table(results))
        agreement = results_dir / "judge_agreement.json"
        if agreement.exists():
            body.append(judge_section(json.loads(agreement.read_text())))
        else:
            body.append(JUDGE_PENDING)
    else:
        body.append("No models evaluated yet.\n")
    out.write_text("\n".join(body))
    return out
