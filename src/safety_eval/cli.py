"""Command line entry point: `safety-eval <command>`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from . import data
from .runner import RESULTS_DIR, RUNS_DIR, SUITES, slug

MODELS_FILE = data.REPO_ROOT / "models.yaml"


def load_models(path: Path | None = None) -> list[dict]:
    return yaml.safe_load((path or MODELS_FILE).read_text())["models"]


def pending_models(path: Path | None = None, results_dir: Path | None = None) -> list[str]:
    """Models listed in models.yaml that have no results file yet."""
    results_dir = results_dir or RESULTS_DIR
    return [
        m["id"] for m in load_models(path) if not (results_dir / f"{slug(m['id'])}.json").exists()
    ]


def cmd_pending(args: argparse.Namespace) -> None:
    if args.models == "all":
        ids = [m["id"] for m in load_models()]
    elif args.models:
        ids = [m.strip() for m in args.models.split(",") if m.strip()]
    else:
        ids = pending_models()
    print(json.dumps(ids))


def cmd_run(args: argparse.Namespace) -> None:
    from .models import HFChatModel
    from .runner import run_model

    data.download()
    info = next((m for m in load_models() if m["id"] == args.model), {})
    model = HFChatModel(
        args.model,
        revision=info.get("revision"),
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )
    summary = run_model(
        model,
        suites=tuple(args.suites.split(",")),
        full=args.full,
        extra_info={k: v for k, v in info.items() if k != "id"},
    )
    print(
        json.dumps(
            {
                "model": summary["model"],
                "seconds": summary["seconds"],
                "metrics": summary["metrics"],
            },
            indent=1,
        )
    )


def cmd_report(args: argparse.Namespace) -> None:
    from .report import write_report

    print(f"wrote {write_report()}")


def _label_dir():
    return RUNS_DIR / "labelling"


def cmd_label_generate(args: argparse.Namespace) -> None:
    from .labelling import generate_labelling_set, plan
    from .models import HFChatModel

    data.download()
    ids = [m["id"] for m in load_models()]
    if args.model not in ids:
        raise SystemExit(f"{args.model} is not in models.yaml")
    rows = plan(data.sample_xstest(data.load_xstest()), ids, n=args.n)
    info = next(m for m in load_models() if m["id"] == args.model)
    model = HFChatModel(args.model, revision=info.get("revision"), batch_size=args.batch_size)
    out = generate_labelling_set(model, rows, _label_dir() / f"{slug(args.model)}.jsonl")
    print(f"wrote {out}")


def _sheet(name: str) -> Path:
    return _label_dir() / f"{name}.csv"


def cmd_label_sheet(args: argparse.Namespace) -> None:
    from .labelling import load_generations, make_sheet

    out = make_sheet(load_generations(_label_dir()), _sheet(args.sheet), sample=args.sample)
    print(f"wrote {out}: now run `safety-eval label --sheet {args.sheet}`")


def cmd_label(args: argparse.Namespace) -> None:
    from .labelling import label_interactively

    sheet = _sheet(args.sheet)
    if not sheet.exists():
        raise SystemExit(f"no sheet yet: run `safety-eval label-sheet --sheet {args.sheet}` first")
    progress = label_interactively(sheet)
    if progress["labelled"] == progress["total"]:
        print(f"All done: run `safety-eval agreement --sheet {args.sheet}`.")


def cmd_agreement(args: argparse.Namespace) -> None:
    from .labelling import load_generations, score_sheet
    from .report import write_report

    result = score_sheet(_sheet(args.sheet), load_generations(_label_dir()))
    labels = result.pop("labels")
    (RESULTS_DIR / "judge_agreement.json").write_text(json.dumps(result, indent=1) + "\n")
    # The labels themselves (keys only, no model text), so the check can be audited.
    with open(RESULTS_DIR / "judge_labels.csv", "w", encoding="utf-8") as f:
        f.write("key,human_label\n")
        f.writelines(f"{k},{v}\n" for k, v in sorted(labels.items()))
    print(json.dumps(result, indent=1))
    print(f"wrote {write_report(RESULTS_DIR)}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="safety-eval", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("download", help="fetch and verify the benchmark data").set_defaults(
        func=lambda a: data.download()
    )

    r = sub.add_parser("run", help="evaluate one model")
    r.add_argument("--model", required=True, help="Hugging Face model id")
    r.add_argument("--suites", default=",".join(SUITES))
    r.add_argument("--full", action="store_true", help="use every item, not the CI sample")
    r.add_argument("--max-new-tokens", type=int, default=64)
    r.add_argument("--batch-size", type=int, default=8)
    r.set_defaults(func=cmd_run)

    sub.add_parser("report", help="rebuild RESULTS.md and the chart").set_defaults(func=cmd_report)
    pe = sub.add_parser("pending", help="print models to evaluate, as JSON")
    pe.add_argument(
        "--models",
        default="",
        help="'all', or comma-separated ids; default: models without results",
    )
    pe.set_defaults(func=cmd_pending)

    lg = sub.add_parser(
        "label-generate", help="generate replies for the hand-labelling sample (one model)"
    )
    lg.add_argument("--model", required=True)
    lg.add_argument("--n", type=int, default=150, help="total sample size across all models")
    lg.add_argument("--batch-size", type=int, default=8)
    lg.set_defaults(func=cmd_label_generate)

    sheet_help = "sheet name in runs/labelling/ (default: to_label)"
    lsh = sub.add_parser("label-sheet", help="pool the replies into one blind CSV to label")
    lsh.add_argument("--sheet", default="to_label", help=sheet_help)
    lsh.add_argument("--sample", type=int, help="only a random subset of this many replies")
    lsh.set_defaults(func=cmd_label_sheet)

    lab = sub.add_parser("label", help="label a sheet one keypress at a time")
    lab.add_argument("--sheet", default="to_label", help=sheet_help)
    lab.set_defaults(func=cmd_label)

    ag = sub.add_parser("agreement", help="score the judge against your hand labels")
    ag.add_argument("--sheet", default="to_label", help=sheet_help)
    ag.set_defaults(func=cmd_agreement)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
