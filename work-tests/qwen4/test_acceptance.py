"""An incomplete set or high-margin errors must not silently pass qualification."""

import math

import pytest
from acceptance import assess, verify_accuracy


def test_incomplete_set(tmp_path):
    with pytest.raises(ValueError, match="missing or extra"):
        verify_accuracy(tmp_path)


def sample(nerrors=0, mae=0.05, margin=0.125):
    return [
        {
            "long": i % 4 == 3,
            "logprob_abs": mae,
            "hit": i >= nerrors,
            "top5": True,
            "relative": 0.05,
            "margin": margin,
        }
        for i in range(100)
    ]


def test_unchanged_thresholds():
    assert assess(sample(1))["numerical_gate"]
    assert not assess(sample(2))["numerical_gate"]
    assert not assess(sample(1, 0.05000001))["numerical_gate"]
    value = assess(sample(1, 0.01, 1.0))
    assert value["numerical_gate"] and value["needs_high_margin_review"]
    assert (value["all"]["high_margin"], value["long"]["high_margin"]) == (1, 0)
    with pytest.raises(ValueError):
        assess(sample(mae=math.nan))
