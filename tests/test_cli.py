import json

import pytest
import yaml

from safety_eval import cli, data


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
