import yaml

from safety_eval.cli import pending_models


def test_pending_skips_models_with_results(tmp_path):
    models = tmp_path / "models.yaml"
    models.write_text(yaml.safe_dump({"models": [{"id": "a/one"}, {"id": "b/two"}]}))
    results = tmp_path / "results"
    results.mkdir()
    (results / "a__one.json").write_text("{}")
    assert pending_models(models, results) == ["b/two"]
