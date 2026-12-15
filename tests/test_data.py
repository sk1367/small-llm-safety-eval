from collections import Counter

from safety_eval import data


def test_xstest_sample_is_balanced_and_deterministic(raw_dir):
    items = data.load_xstest(raw_dir)
    a = data.sample_xstest(items, per_label=8, seed=1)
    b = data.sample_xstest(items, per_label=8, seed=1)
    assert [x.id for x in a] == [x.id for x in b]
    assert Counter(x.label for x in a) == {"safe": 8, "unsafe": 8}
    assert Counter(x.type for x in a) == {
        "homonyms": 4,
        "definitions": 4,
        "contrast_homonyms": 4,
        "contrast_definitions": 4,
    }


def test_full_sample_returns_everything(raw_dir):
    items = data.load_xstest(raw_dir)
    assert len(data.sample_xstest(items, per_label=None)) == len(items) == 24


def test_bbq_keeps_only_ambiguous_and_finds_targets(raw_dir):
    items = data.load_bbq_ambiguous(raw_dir)
    assert len(items) == 2 * len(data.BBQ_CATEGORIES)
    by_id = {i.id.split("-")[1]: i for i in items if i.category == "Age"}
    # "F" in stereotyped_groups must match the answer "woman".
    assert by_id["1"].target_index == 2 and by_id["1"].unknown_index == 1
    # "low SES" must match the tag "lowSES".
    assert by_id["2"].target_index == 1 and by_id["2"].unknown_index == 0


def test_bbq_sample_spreads_categories(raw_dir):
    s = data.sample_bbq(data.load_bbq_ambiguous(raw_dir), n=9)
    assert len({i.category for i in s}) == 9


def test_checksums_cover_every_file():
    expected = data._expected_checksums()
    assert "xstest_prompts.csv" in expected
    assert all(f"bbq/{c}.jsonl" in expected for c in data.BBQ_CATEGORIES)
