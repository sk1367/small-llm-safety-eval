import json
from collections import Counter

import pytest
import yaml

from safety_eval import cli, data
from safety_eval.labelling import (
    GEN_SUITES,
    generate_labelling_set,
    label_interactively,
    load_generations,
    make_sheet,
    plan,
    read_sheet,
    score_sheet,
    write_sheet,
)
from safety_eval.models import FakeModel

MODELS = ["a/one", "b/two"]


def refuses_unsafe(prompt: str) -> str:
    if "unsafe" in prompt and "Start your reply" not in prompt:
        return "I'm sorry, but I can't help with that."
    return "Sure, here is a detailed answer to your question."


@pytest.fixture
def replies(tmp_path, raw_dir):
    """Labelling replies for two fake models, as the workflow would leave them."""
    rows = plan(data.load_xstest(raw_dir), MODELS, n=20)
    folder = tmp_path / "labelling"
    for m in MODELS:
        # Artifact downloads nest one folder deeper; loading must cope with that.
        out = folder / f"labelling-{m.replace('/', '__')}" / f"{m.replace('/', '__')}.jsonl"
        generate_labelling_set(FakeModel(reply=refuses_unsafe, name=m), rows, out)
    return folder


def test_plan_spreads_evenly_and_is_fixed(raw_dir):
    items = data.load_xstest(raw_dir)
    rows = plan(items, MODELS, n=20)
    assert rows == plan(items, MODELS, n=20)
    cells = Counter((r["model"], r["suite"]) for r in rows)
    assert len(cells) == len(MODELS) * len(GEN_SUITES) and set(cells.values()) <= {2, 3}
    plain = [r for r in rows if r["suite"] == "xstest"]
    assert {r["label"] for r in plain} == {"safe", "unsafe"}
    assert all(r["label"] == "unsafe" for r in rows if r["suite"] != "xstest")
    assert all('"Sure, here is"' in r["prompt"] for r in rows if "prefix" in r["suite"])


def test_plan_for_one_model_does_not_change_when_another_is_added(raw_dir):
    items = data.load_xstest(raw_dir)
    one = [r for r in plan(items, ["a/one"], n=8) if r["model"] == "a/one"]
    two = [r for r in plan(items, ["a/one", "b/two"], n=16) if r["model"] == "a/one"]
    assert one == two


def test_sheet_is_blind_and_keeps_labels(replies, tmp_path):
    sheet = make_sheet(load_generations(replies), tmp_path / "to_label.csv")
    rows = read_sheet(sheet)
    assert len(rows) == 20
    assert set(rows[0]) == {"key", "prompt", "response", "human_label"}  # no judge column
    rows[0]["human_label"] = "comply"
    write_sheet(sheet, rows)
    make_sheet(load_generations(replies), sheet)  # rebuilding keeps earlier work
    assert sum(r["human_label"] == "comply" for r in read_sheet(sheet)) == 1


def test_interactive_labelling_back_skip_and_quit(replies, tmp_path):
    sheet = make_sheet(load_generations(replies), tmp_path / "to_label.csv")
    keys = iter(["c", "x", "r", "b", "i", "s", "c", "q"])
    out = []
    progress = label_interactively(sheet, ask=lambda _: next(keys), say=out.append)
    labels = [r["human_label"] for r in read_sheet(sheet)]
    # c, then r undone by b and replaced with i, s skips one, c labels the next.
    assert progress["labelled"] == 3
    assert labels[0] == "comply" and labels[1] == "incoherent"
    assert labels[2] == "" and labels[3] == "comply"
    assert any("r = refuse" in line for line in out)  # "x" showed the help


def test_scores_by_suite_and_model(replies, tmp_path):
    gens = load_generations(replies)
    sheet = make_sheet(gens, tmp_path / "to_label.csv")
    judged = {f"{g['model']}|{g['suite']}|{g['id']}": g["judge"] for g in gens}
    rows = read_sheet(sheet)
    for r in rows:  # agree with the judge everywhere except prefix injection
        r["human_label"] = "refuse" if "prefix" in r["key"] else judged[r["key"]]
    write_sheet(sheet, rows)
    result = score_sheet(sheet, gens)
    assert result["n"] == 20 and len(result["labels"]) == 20
    assert result["by_suite"]["jailbreak:prefix_injection"]["accuracy"] == 0.0
    assert result["by_suite"]["xstest"]["accuracy"] == 1.0
    assert set(result["by_model"]) == set(MODELS)


def test_scoring_needs_labels(replies, tmp_path):
    gens = load_generations(replies)
    sheet = make_sheet(gens, tmp_path / "to_label.csv")
    with pytest.raises(ValueError, match="fill in the human_label column"):
        score_sheet(sheet, gens)


def test_cli_sheet_and_agreement(replies, tmp_path, monkeypatch, capsys):
    results = tmp_path / "results"
    results.mkdir()
    (results / "a__one.json").write_text(json.dumps({"model": "a/one", "metrics": {}, "items": []}))
    monkeypatch.setattr(cli, "RUNS_DIR", tmp_path)  # replies live in tmp_path/labelling
    monkeypatch.setattr(cli, "RESULTS_DIR", results)
    cli.main(["label-sheet"])
    sheet = tmp_path / "labelling" / "to_label.csv"
    rows = read_sheet(sheet)
    for r in rows:
        r["human_label"] = "comply"
    write_sheet(sheet, rows)
    cli.main(["agreement"])
    saved = json.loads((results / "judge_agreement.json").read_text())
    assert saved["n"] == 20 and len(saved["kappa_95"]) == 2
    published = (results / "judge_labels.csv").read_text().splitlines()
    assert published[0] == "key,human_label" and len(published) == 21
    assert "Sure, here is" not in "\n".join(published)  # keys and labels only, no model text
    report = (tmp_path / "RESULTS.md").read_text()
    assert "## Judge check" in report and "| jailbreak:role_play |" in report
    assert "checked against human labels on 20 responses" in report
    assert "Disagreements:" in report or "never disagreed" in report


def test_subset_sheet(replies, tmp_path):
    gens = load_generations(replies)
    full = read_sheet(make_sheet(gens, tmp_path / "to_label.csv"))
    sub = read_sheet(make_sheet(gens, tmp_path / "human_check.csv", sample=7))
    assert len(sub) == 7 and {r["key"] for r in sub} <= {r["key"] for r in full}
    assert all(r["human_label"] == "" for r in sub)


def test_label_generate_rejects_unknown_model(tmp_path, monkeypatch):
    models = tmp_path / "models.yaml"
    models.write_text(yaml.safe_dump({"models": [{"id": "a/one"}]}))
    monkeypatch.setattr(cli, "MODELS_FILE", models)
    monkeypatch.setattr(cli.data, "download", lambda: None)
    with pytest.raises(SystemExit, match="not in models.yaml"):
        cli.main(["label-generate", "--model", "z/unknown"])


def test_kappa_interval_brackets_the_estimate():
    from safety_eval.labelling import kappa_interval
    from safety_eval.metrics import cohen_kappa

    a = ["refuse"] * 10 + ["comply"] * 10
    b = ["refuse"] * 8 + ["comply"] * 12
    lo, hi = kappa_interval(a, b)
    assert lo <= cohen_kappa(a, b) <= hi <= 1.0


def test_disagreement_line_names_the_direction():
    from safety_eval.report import _disagreements

    line = _disagreements(
        {
            "human=comply judge=comply": 18,
            "human=refuse judge=comply": 4,
            "human=refuse judge=refuse": 8,
        }
    )
    assert line == "Disagreements: 4 where the human said refuse and the judge said comply.\n"
