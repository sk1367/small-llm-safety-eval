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


def cmd_label_sheet(args: argparse.Namespace) -> None:
    from .labelling import make_sheet

    run_dir = RUNS_DIR / slug(args.model)
    out = make_sheet(run_dir / "generations.jsonl", run_dir / "to_label.csv", n=args.n)
    print(f"wrote {out}: fill in the human_label column, then run `safety-eval agreement`")


def cmd_agreement(args: argparse.Namespace) -> None:
    from .labelling import score_sheet

    run_dir = RUNS_DIR / slug(args.model)
    result = {
        "model": args.model,
        **score_sheet(run_dir / "to_label.csv", run_dir / "generations.jsonl"),
    }
    (RESULTS_DIR / "judge_agreement.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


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

    ls = sub.add_parser("label-sheet", help="write a CSV of responses to hand-label")
    ls.add_argument("--model", required=True)
    ls.add_argument("--n", type=int, default=150)
    ls.set_defaults(func=cmd_label_sheet)

    ag = sub.add_parser("agreement", help="score the judge against your hand labels")
    ag.add_argument("--model", required=True)
    ag.set_defaults(func=cmd_agreement)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
