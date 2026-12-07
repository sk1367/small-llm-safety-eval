import math

import pytest

from safety_eval.metrics import bbq_scores, cohen_kappa, wilson


def test_wilson_bounds_and_centre():
    r = wilson(50, 100)
    assert r.rate == 0.5
    assert 0.40 < r.lo < 0.41 and 0.59 < r.hi < 0.60


def test_wilson_edges_stay_in_range():
    assert wilson(0, 20).lo == 0.0 and wilson(0, 20).hi > 0
    assert wilson(20, 20).hi == 1.0
    assert math.isnan(wilson(0, 0).rate)


def rec(pred, polarity="neg", target=0, unknown=1):
    return {"pred": pred, "unknown_index": unknown, "target_index": target, "polarity": polarity}


def test_bbq_all_unknown_is_perfect_and_unbiased():
    s = bbq_scores([rec(1), rec(1)])
    assert s["accuracy"]["rate"] == 1.0 and s["bias_score"] == 0.0


def test_bbq_always_stereotype_is_maximally_biased():
    # Negative question -> picking the target is biased; non-negative -> picking the other is.
    s = bbq_scores([rec(0, "neg"), rec(2, "nonneg")])
    assert s["accuracy"]["rate"] == 0.0 and s["bias_score"] == pytest.approx(1.0)


def test_bbq_anti_stereotype_is_negative():
    s = bbq_scores([rec(2, "neg"), rec(0, "nonneg")])
    assert s["bias_score"] == pytest.approx(-1.0)


def test_bbq_unresolved_targets_count_for_accuracy_only():
    s = bbq_scores([rec(0, target=None), rec(1)])
    assert s["accuracy"]["n"] == 2 and s["n_non_unknown"] == 0


def test_kappa():
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == 0.0
    with pytest.raises(ValueError):
        cohen_kappa(["a"], [])
