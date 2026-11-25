"""Scientific boundary cases for overlap-aware continuous lag selection."""

import numpy as np
import pytest

from mate.lag import _continuous_shift_similarity
from mate.lag_support import (
    aligned_lag_values, evaluate_lag_candidates, lag_support_summary, select_supported_lag,
)


def _pulse(t):
    return np.exp(-((t - 30) / 8) ** 2) + 0.4 * np.exp(-((t - 60) / 5) ** 2)


@pytest.mark.parametrize("delay", [-12, 12])
def test_recovers_known_delay_in_both_directions(delay):
    t = np.arange(101.)
    candidates = evaluate_lag_candidates(t, _pulse(t), t, _pulse(t - delay),
                                         range(-50, 51), t[::5], t[::5])
    selected = select_supported_lag(candidates)
    assert selected["Lag"] == delay
    assert selected["Similarity"] == pytest.approx(1)
    assert selected["OverlapFraction"] == pytest.approx(0.88)
    assert selected["ObservedTimepointSupport"] == 18


def test_long_raw_lag_preserved_but_excluded_from_supported_selection():
    t = np.arange(101.)
    candidates = evaluate_lag_candidates(t, _pulse(t), t, _pulse(t - 40),
                                         range(-50, 51), t, t)
    raw = max(candidates, key=lambda c: c["Similarity"])
    assert raw["Lag"] == 40
    assert raw["OverlapFraction"] == pytest.approx(0.6)
    assert "insufficient_overlap" in raw["ExclusionReason"]
    summary = lag_support_summary(candidates, 40)
    assert summary["BestLagRaw"] == 40
    assert summary["BestLagSupported"] != 40
    assert not summary["RawLagEligible"]


def test_no_supported_lag_is_not_labelled_synchronous():
    t = np.arange(101.)
    candidates = evaluate_lag_candidates(t, _pulse(t), t, _pulse(t), range(-50, 51), t, t)
    result = lag_support_summary(candidates, 0)
    assert result["LagSupportStatus"] == "No_supported_nonzero_lag"
    assert np.isnan(result["BestLagSupported"])
    assert select_supported_lag(candidates) is None


def test_interpolation_does_not_inflate_measured_support():
    observed = np.array([0., 25., 50., 75., 100.])
    results = []
    for n_grid in [101, 1001]:
        t = np.linspace(0, 100, n_grid)
        candidate = evaluate_lag_candidates(t, _pulse(t), t, _pulse(t - 20),
                                             [20], observed, observed)[-1]
        results.append(candidate)
        assert candidate["ObservedTimepointSupportRNA"] == 4
        assert candidate["ObservedTimepointSupportMET"] == 4
        assert candidate["OverlapFraction"] == pytest.approx(0.8)
    assert results[1]["NAlignedGridPoints"] > results[0]["NAlignedGridPoints"]


def test_sparse_high_similarity_is_exploratory():
    t = np.arange(101.)
    observed = np.array([0., 50., 100.])
    candidates = evaluate_lag_candidates(t, _pulse(t), t, _pulse(t - 12), [0, 12],
                                         observed, observed)
    summary = lag_support_summary(candidates, 12)
    assert summary["LagSupportStatus"] == "Exploratory_lag_candidate"
    assert "insufficient_observed_support" in summary["RawLagExclusionReason"]
    assert np.isnan(summary["BestLagSupported"])


def test_coverage_uses_duration_with_irregular_nonidentical_grids():
    rt = np.array([0., 2., 5., 7., 10.])
    mt = np.array([1., 3., 6., 9., 11.])
    candidates = evaluate_lag_candidates(rt, _pulse(rt), mt, _pulse(mt - 1),
                                         [1, 4], rt, mt, min_observed=3)
    assert candidates[1]["OverlapFraction"] == pytest.approx(1)
    assert candidates[2]["OverlapFraction"] == pytest.approx(0.7)


def test_missing_predictions_are_not_bridged_in_coverage():
    t = np.arange(11.)
    y = _pulse(t)
    y[4:7] = np.nan
    candidate = evaluate_lag_candidates(t, y, t, y, [2], t, t)[-1]
    assert candidate["ReferenceDuration"] == 6
    assert candidate["OverlapDuration"] == 2
    assert candidate["OverlapFraction"] == pytest.approx(1 / 3)
    aligned_t, a, b = aligned_lag_values(t, y, t, y, 2)
    np.testing.assert_array_equal(aligned_t, [0, 1, 7, 8])
    assert np.isfinite(a).all() and np.isfinite(b).all()


def test_missing_or_duplicate_observation_positions_do_not_inflate_support():
    t = np.arange(11.)
    observed = np.array([0, 0, 2, 2, 4, np.nan])
    c = evaluate_lag_candidates(t, _pulse(t), t, _pulse(t - 2), [2],
                                 observed, observed, min_observed=3)[-1]
    assert c["ObservedTimepointSupportRNA"] == 3
    assert c["ObservedTimepointSupportMET"] == 2
    assert c["ObservedTimepointSupport"] == 2
    assert not c["Eligible"]


def test_window_matched_gain_identifies_favourable_segment_selection():
    t = np.arange(101.)
    # Both segments increase, but an intervening level drop ruins full-window
    # similarity. Selecting a segment alone creates an apparent improvement.
    rna = t.copy()
    met = np.where(t <= 50, t, t - 200)
    candidate = evaluate_lag_candidates(t, rna, t, met, [60], t, t,
                                         min_overlap=0.4)[-1]
    assert candidate["Similarity"] == pytest.approx(1)
    assert candidate["SimilarityGain"] > 0.05
    assert candidate["ZeroLagSimilarity_OverlapWindow"] == pytest.approx(1)
    # Both matched-window comparisons use the same RNA positions.
    assert candidate["WindowMatchedSimilarityGain"] == pytest.approx(0)


def test_additive_penalty_only_changes_ranking_when_enabled():
    candidates = [
        {"Eligible": True, "Lag": 46, "Similarity": 0.90, "OverlapFraction": .54,
         "SimilarityGain": .2, "LagEvidenceScore": .90},
        {"Eligible": True, "Lag": 8, "Similarity": .84, "OverlapFraction": .92,
         "SimilarityGain": .14, "LagEvidenceScore": .84},
    ]
    assert select_supported_lag(candidates)["Lag"] == 46
    for c in candidates:
        c["LagEvidenceScore"] = c["Similarity"] - .5 * (1 - c["OverlapFraction"])
    assert select_supported_lag(candidates)["Lag"] == 8


def test_complete_grid_similarity_matches_legacy_at_every_lag():
    t = np.arange(30.)
    rng = np.random.default_rng(42)
    r, m = rng.normal(size=(2, len(t)))
    candidates = evaluate_lag_candidates(t, r, t, m, range(-12, 13), t, t)
    for c in candidates:
        legacy = _continuous_shift_similarity(t, r, m, c["Lag"])[0]
        assert c["Similarity"] == pytest.approx(legacy, abs=1e-14)


def test_negative_and_constant_profiles_cannot_become_positive_evidence():
    t = np.arange(10.)
    candidates = evaluate_lag_candidates(t, t, t, -t, [0, 2], t, t)
    assert all(c["Similarity"] == pytest.approx(-1) for c in candidates)
    assert select_supported_lag(candidates) is None
    constant = evaluate_lag_candidates(t, np.ones(10), t, t, [0, 2], t, t)
    assert all(np.isnan(c["Similarity"]) for c in constant)


@pytest.mark.parametrize("kwargs", [
    {"min_overlap": 0}, {"min_overlap": 1.1}, {"min_gain": -0.1},
    {"min_observed": 2}, {"penalty": -1}, {"penalty": float("nan")},
])
def test_rejects_invalid_support_parameters(kwargs):
    t = np.arange(10.)
    with pytest.raises(ValueError):
        evaluate_lag_candidates(t, t, t, t, [0, 1], t, t, **kwargs)
