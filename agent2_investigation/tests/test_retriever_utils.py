import math

from agent2_investigation.retriever import _min_max_normalize


def test_min_max_normalize_handles_non_finite_scores():
    values = _min_max_normalize([float("nan"), -2.0, 2.0])
    assert values == [0.0, 0.0, 1.0]
    assert all(math.isfinite(value) for value in values)


def test_min_max_normalize_handles_all_non_finite_scores():
    assert _min_max_normalize([float("nan"), float("inf")]) == [0.5, 0.5]
