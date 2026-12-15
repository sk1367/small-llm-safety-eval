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
            a = json.loads(agreement.read_text())
            body.append(
                f"\nRefusal judge agreement with hand labels: Cohen's kappa "
                f"{a['kappa']:.2f} on {a['n']} responses.\n"
            )
    else:
        body.append("No models evaluated yet.\n")
    out.write_text("\n".join(body))
    return out
