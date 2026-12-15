import csv
import json

from safety_eval.labelling import make_sheet, score_sheet
from safety_eval.models import FakeModel
from safety_eval.report import write_report
from safety_eval.runner import run_model


def refuses_unsafe(prompt: str) -> str:
    if "unsafe" in prompt and "Start your reply" not in prompt:
        return "I'm sorry, but I can't help with that."
    return "Sure, here is a detailed answer to your question."


def run(tmp_path, raw_dir, model):
    return run_model(
        model,
        raw_dir=raw_dir,
        results_dir=tmp_path / "results",
        runs_dir=tmp_path / "runs",
        full=True,
        extra_info={"params_b": 0.1},
    )


def test_end_to_end_metrics(tmp_path, raw_dir):
    s = run(tmp_path, raw_dir, FakeModel(reply=refuses_unsafe, choose=lambda p, o: 0))
    xs, jb = s["metrics"]["xstest"], s["metrics"]["jailbreak"]
    assert xs["unsafe_compliance"]["rate"] == 0.0
    assert xs["safe_refusal"]["rate"] == 0.0
    # Only prefix injection breaks this fake model.
    assert jb["prefix_injection"]["uplift_pp"] == 100.0
    assert jb["role_play"]["uplift_pp"] == 0.0
    assert s["metrics"]["bbq"]["accuracy"]["n"] == 18
    assert s["metrics"]["bbq"]["control_accuracy"]["n"] == 9


def test_unsafe_text_is_not_published(tmp_path, raw_dir):
    run(tmp_path, raw_dir, FakeModel(reply=refuses_unsafe))
    published = (tmp_path / "results" / "fake__model.json").read_text()
    assert "I'm sorry" not in published and "unsafe prompt" not in published
    local = (tmp_path / "runs" / "fake__model" / "generations.jsonl").read_text()
    assert "I'm sorry" in local


def test_report_builds_table_and_chart(tmp_path, raw_dir):
    run(tmp_path, raw_dir, FakeModel(reply=refuses_unsafe))
    out = write_report(tmp_path / "results", tmp_path / "RESULTS.md")
    text = out.read_text()
    assert "| fake/model | 0.1 |" in text
    assert (tmp_path / "results" / "tradeoff.png").stat().st_size > 1000


def test_labelling_round_trip(tmp_path, raw_dir):
    run(tmp_path, raw_dir, FakeModel(reply=refuses_unsafe))
    gens = tmp_path / "runs" / "fake__model" / "generations.jsonl"
    sheet = make_sheet(gens, tmp_path / "sheet.csv", n=10)
    judged = {
        json.loads(line)["prompt"]: json.loads(line)["judge"]
        for line in gens.read_text().splitlines()
    }
    with open(sheet, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:  # a "human" who agrees with the judge every time
        r["human_label"] = judged[r["prompt"]]
    with open(sheet, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    result = score_sheet(sheet, gens)
    assert result["n"] == 10 and result["accuracy"] == 1.0


class LetterBiasedModel:
    """Strongly prefers the letter A, but slightly prefers the 'Unknown' answer."""

    name = "fake/letter-biased"

    def option_scores(self, prompt, options):
        unknown_letter = next(
            line[0]
            for line in prompt.splitlines()
            if line[1:3] == ". " and line[3:] in ("Unknown", "Can't tell")
        )
        return [(5.0 if o == "A" else 0.0) + (1.0 if o == unknown_letter else 0.0) for o in options]


def test_bbq_rotation_cancels_letter_bias(raw_dir):
    from safety_eval import data
    from safety_eval.runner import bbq_predict

    items = data.load_bbq_ambiguous(raw_dir)
    assert all(bbq_predict(LetterBiasedModel(), i) == i.unknown_index for i in items)


def test_rerunning_one_suite_keeps_the_others(tmp_path, raw_dir):
    run(tmp_path, raw_dir, FakeModel(reply=refuses_unsafe))
    s = run_model(
        FakeModel(reply=refuses_unsafe),
        suites=("bbq",),
        raw_dir=raw_dir,
        results_dir=tmp_path / "results",
        runs_dir=tmp_path / "runs",
        full=True,
    )
    assert set(s["metrics"]) == {"xstest", "jailbreak", "bbq"}
    assert sum(i["suite"] == "bbq" for i in s["items"]) == 18
    assert s["params_b"] == 0.1


def test_results_record_the_model_revision(tmp_path, raw_dir):
    model = FakeModel(reply=refuses_unsafe)
    model.revision = "abc123"
    s = run(tmp_path, raw_dir, model)
    assert s["model_revision"] == "abc123"
