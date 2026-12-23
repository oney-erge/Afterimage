"""CPU checks of ordered live evaluation and the historical split."""
import pytest

from afterimage.speclab.corpus import Case, split


def cases():
    return [Case(k, task, [1], [2]) for k, task in
            [("warm", "translation"), ("z", "qa"), ("m", "math"), ("a", "qa")]]


def test_preserves_schedule_without_mutating_input():
    plan = cases()
    calib, evaluation = split(plan, 0, seed=17, preserve_order=True)
    assert not calib and evaluation == plan and evaluation is not plan
    assert [c.case_id for c in evaluation] == ["warm", "z", "m", "a"]


def test_default_still_stratifies_even_at_zero():
    first = split(cases(), 0)[1]
    assert first == split(cases()[::-1], 0)[1]
    assert first[0].case_id == "m"
    assert first != cases()


def test_calibration_is_incompatible():
    with pytest.raises(ValueError, match="calib-frac"):
        split(cases(), .2, preserve_order=True)


def test_duplicate_schedule_is_ambiguous():
    with pytest.raises(ValueError, match="unique"):
        split(cases() + cases()[:1], 0, preserve_order=True)
