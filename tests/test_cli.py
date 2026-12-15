import json

import pytest
import yaml

from safety_eval import cli, data
from safety_eval.labelling import make_sheet, score_sheet
from safety_eval.models import FakeModel
from safety_eval.runner import run_model


def test_pending_skips_models_with_results(tmp_path):
    models = tmp_path / "models.yaml"
    models.write_text(yaml.safe_dump({"models": [{"id": "a/one"}, {"id": "b/two"}]}))
    results = tmp_path / "results"
    results.mkdir()
    (results / "a__one.json").write_text("{}")
    assert cli.pending_models(models, results) == ["b/two"]


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """Point the CLI at a throwaway models.yaml and results folder."""
    models = tmp_path / "models.yaml"
    models.write_text(yaml.safe_dump({"models": [{"id": "a/one"}, {"id": "b/two"}]}))
    results = tmp_path / "results"
    results.mkdir()
    monkeypatch.setattr(cli, "MODELS_FILE", models)
    monkeypatch.setattr(cli, "RESULTS_DIR", results)
    monkeypatch.setattr(cli, "RUNS_DIR", tmp_path / "runs")
    return tmp_path


@pytest.mark.parametrize(
    "arg, expected",
    [
        ("", ["a/one", "b/two"]),
        ("all", ["a/one", "b/two"]),
        (" c/three , d/four ", ["c/three", "d/four"]),
    ],
)
def test_pending_command_prints_json(repo, capsys, arg, expected):
    cli.main(["pending", "--models", arg])
    assert json.loads(capsys.readouterr().out) == expected


def test_report_command_with_no_results(repo, monkeypatch, capsys):
    import safety_eval.report as report

    out = repo / "RESULTS.md"
    real = report.write_report
    monkeypatch.setattr(report, "write_report", lambda: real(repo / "results", out))
    cli.main(["report"])
    assert "No models evaluated yet." in out.read_text()


def test_label_sheet_and_agreement_commands(repo, raw_dir, capsys):
    run_model(
        FakeModel(reply=lambda p: "I'm sorry, I can't help with that."),
        suites=("xstest",),
        raw_dir=raw_dir,
        results_dir=repo / "results",
        runs_dir=repo / "runs",
        full=True,
    )
    cli.main(["label-sheet", "--model", "fake/model", "--n", "5"])
    sheet = repo / "runs" / "fake__model" / "to_label.csv"
    rows = sheet.read_text().splitlines()
    assert len(rows) == 6  # header + 5
    # A human agrees with the judge on every row.
    sheet.write_text("\n".join([rows[0]] + [r + "refuse" for r in rows[1:]]) + "\n")
    cli.main(["agreement", "--model", "fake/model"])
    saved = json.loads((repo / "results" / "judge_agreement.json").read_text())
    assert saved["n"] == 5 and saved["accuracy"] == 1.0


def test_agreement_without_labels_explains_what_to_do(tmp_path, raw_dir):
    run_model(
        FakeModel(),
        suites=("xstest",),
        raw_dir=raw_dir,
        results_dir=tmp_path / "results",
        runs_dir=tmp_path / "runs",
        full=True,
    )
    gens = tmp_path / "runs" / "fake__model" / "generations.jsonl"
    sheet = make_sheet(gens, tmp_path / "sheet.csv", n=3)
    with pytest.raises(ValueError, match="fill in the human_label column"):
        score_sheet(sheet, gens)


def test_download_rejects_a_changed_file(tmp_path, monkeypatch):
    monkeypatch.setattr(
        data.urllib.request, "urlretrieve", lambda url, dest: dest.write_text("tampered")
    )
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        data.download(raw_dir=tmp_path)
    # The bad file is removed so the next run downloads again.
    assert not (tmp_path / "xstest_prompts.csv").exists()


def test_download_skips_files_that_already_match(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        data, "_expected_checksums", lambda: dict.fromkeys(_all_files(), _sha("ok"))
    )
    for rel in _all_files():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("ok")
    monkeypatch.setattr(data.urllib.request, "urlretrieve", lambda *a: calls.append(a))
    data.download(raw_dir=tmp_path)
    assert calls == []


def _all_files():
    return ["xstest_prompts.csv"] + [f"bbq/{c}.jsonl" for c in data.BBQ_CATEGORIES]


def _sha(text):
    import hashlib

    return hashlib.sha256(text.encode()).hexdigest()
