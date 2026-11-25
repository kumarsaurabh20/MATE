"""Temporal coverage and measured-data support for continuous lag candidates.

These are eligibility rules, not hypothesis tests. Interpolation density never
increases the number of observed positions supporting an alignment.
"""

from typing import List, Optional

import numpy as np


def _series(times, values):
    t, y = np.asarray(times, float), np.asarray(values, float)
    if t.ndim != 1 or y.shape != t.shape or len(t) < 2:
        raise ValueError("Times and trajectory values must be matching 1D arrays with >= 2 positions.")
    if not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("Trajectory times must be finite and strictly increasing.")
    return t, y


def _intervals(t, y):
    """Finite runs with positive duration; never bridge a missing-value gap."""
    finite = np.isfinite(y)
    edges = np.diff(np.r_[False, finite, False].astype(int))
    return [(float(t[a]), float(t[b - 1]))
            for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
            if b - a >= 2]


def _intersection(left, right):
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        start = max(left[i][0], right[j][0])
        end = min(left[i][1], right[j][1])
        if end > start:
            result.append((start, end))
        if left[i][1] < right[j][1]:
            i += 1
        else:
            j += 1
    return result


def _inside(times, intervals):
    mask = np.zeros(len(times), dtype=bool)
    for start, end in intervals:
        mask |= (times >= start - 1e-10) & (times <= end + 1e-10)
    return mask


def _similarity(a, b):
    good = np.isfinite(a) & np.isfinite(b)
    a, b = np.asarray(a)[good], np.asarray(b)[good]
    if len(a) < 3:
        return np.nan
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    a, b = a - a.mean(), b - b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(np.dot(a, b) / denom, -1, 1)) if denom > 0 else np.nan


def aligned_lag_values(rna_times, rna_values, met_times, met_values, lag):
    """Return the finite shifted samples used for supported diagnostic plots."""
    rt, rv = _series(rna_times, rna_values)
    mt, mv = _series(met_times, met_values)
    domain = _intersection(_intervals(rt, rv),
                           [(a - lag, b - lag) for a, b in _intervals(mt, mv)])
    mask = _inside(rt, domain)
    return rt[mask], rv[mask], np.interp(rt[mask] + lag, mt, mv)


def validate_lag_support(min_overlap, min_gain, min_observed, penalty):
    if not np.isfinite(min_overlap) or not 0 < min_overlap <= 1:
        raise ValueError("continuous_min_overlap_fraction must be in (0, 1].")
    if not np.isfinite(min_gain) or min_gain < 0:
        raise ValueError("continuous_min_similarity_gain must be finite and >= 0.")
    if not isinstance(min_observed, (int, np.integer)) or min_observed < 3:
        raise ValueError("continuous_min_observed_support must be an integer >= 3.")
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError("continuous_overlap_penalty must be finite and >= 0.")


def evaluate_lag_candidates(
    rna_times, rna_values, met_times, met_values, lags,
    observed_rna_times, observed_met_times,
    min_overlap=0.70, min_gain=0.05, min_observed=4, penalty=0.0,
    min_similarity=0.0,
) -> List[dict]:
    """Evaluate one uniform shift per candidate on its valid temporal domain.

    Coverage uses overlapping duration divided by the shorter total valid
    trajectory duration. Equal complete domains give 1 - abs(lag) / duration.
    Distinct observed positions are counted within the retained domain in each
    layer's own coordinates. Missing predictions split the supported domain.
    For unequal grids, interpolate MET at RNA coordinates without extrapolation.
    Zero lag is always evaluated as a baseline and is never a delayed candidate.
    """
    validate_lag_support(min_overlap, min_gain, min_observed, penalty)
    rt, rv = _series(rna_times, rna_values)
    mt, mv = _series(met_times, met_values)
    ri, mi = _intervals(rt, rv), _intervals(mt, mv)
    duration = min(sum(b - a for a, b in ri), sum(b - a for a, b in mi))
    ro = np.unique(np.asarray(observed_rna_times, float))
    mo = np.unique(np.asarray(observed_met_times, float))
    ro, mo = ro[np.isfinite(ro)], mo[np.isfinite(mo)]
    zero_domain = _intersection(ri, mi)
    zero_mask = _inside(rt, zero_domain)
    zero_similarity = _similarity(rv[zero_mask], np.interp(rt[zero_mask], mt, mv))
    candidates = []
    for lag in sorted(set([0.0] + [float(lag) for lag in lags])):
        if not np.isfinite(lag):
            raise ValueError("Candidate lags must be finite.")
        domain = _intersection(ri, [(a - lag, b - lag) for a, b in mi])
        overlap_duration = sum(b - a for a, b in domain)
        coverage = min(1.0, overlap_duration / duration) if duration > 0 else 0.0
        mask = _inside(rt, domain)
        t, a = rt[mask], rv[mask]
        b = np.interp(t + lag, mt, mv)
        similarity = _similarity(a, b)
        # Same RNA coordinates and same samples for both matched-window scores.
        matched = _inside(t, zero_domain)
        window_zero = _similarity(a[matched], np.interp(t[matched], mt, mv))
        window_shifted = _similarity(a[matched], b[matched])
        n_rna = int(_inside(ro, domain).sum())
        n_met = int(_inside(mo, [(a + lag, b + lag) for a, b in domain]).sum())
        gain = similarity - zero_similarity
        failures = []
        if not np.isfinite(similarity):
            failures.append("undefined_similarity")
        elif similarity < min_similarity:
            failures.append("below_min_similarity")
        if coverage + 1e-12 < min_overlap:
            failures.append("insufficient_overlap")
        if min(n_rna, n_met) < min_observed:
            failures.append("insufficient_observed_support")
        if not np.isfinite(gain) or gain + 1e-12 < min_gain:
            failures.append("insufficient_gain")
        if abs(lag) < 1e-12:
            failures.append("zero_lag_baseline")
        candidates.append({
            "Lag": lag, "Similarity": similarity,
            "ZeroLagSimilarity_FullWindow": zero_similarity,
            "SimilarityGain": gain,
            "ZeroLagSimilarity_OverlapWindow": window_zero,
            "WindowMatchedLagSimilarity": window_shifted,
            "WindowMatchedSimilarityGain": window_shifted - window_zero,
            "OverlapDuration": overlap_duration, "ReferenceDuration": duration,
            "OverlapFraction": coverage,
            "ObservedTimepointSupportRNA": n_rna,
            "ObservedTimepointSupportMET": n_met,
            "ObservedTimepointSupport": min(n_rna, n_met),
            "NAlignedGridPoints": int(mask.sum()),
            "LagEvidenceScore": similarity - penalty * (1 - coverage),
            "Eligible": not failures, "ExclusionReason": ";".join(failures),
        })
    return candidates


def select_supported_lag(candidates: List[dict]) -> Optional[dict]:
    """Select eligible evidence score, then gain, then smallest absolute lag."""
    eligible = [c for c in candidates if c["Eligible"]]
    return max(eligible, key=lambda c: (
        c["LagEvidenceScore"], c["SimilarityGain"], -abs(c["Lag"]), -c["Lag"]
    )) if eligible else None


def lag_support_summary(candidates, raw_lag, min_similarity=0.0):
    raw = min(candidates, key=lambda c: abs(c["Lag"] - raw_lag))
    supported = select_supported_lag(candidates)
    if supported is not None:
        status = "Supported_lag_candidate"
    elif (abs(raw_lag) > 1e-12 and raw["Similarity"] >= min_similarity
          and ("insufficient_overlap" in raw["ExclusionReason"]
               or "insufficient_observed_support" in raw["ExclusionReason"])):
        status = "Exploratory_lag_candidate"
    else:
        status = "No_supported_nonzero_lag"
    result = {
        "BestLagRaw": raw_lag,
        "BestLagSupported": supported["Lag"] if supported else np.nan,
        "LagSupportStatus": status,
        "RawLagEligible": raw["Eligible"],
        "RawLagExclusionReason": raw["ExclusionReason"],
        "RawLagEvidenceScore": raw["LagEvidenceScore"],
        "SupportZeroLagSimilarity_FullWindow": raw["ZeroLagSimilarity_FullWindow"],
    }
    metrics = ["OverlapDuration", "ReferenceDuration", "OverlapFraction",
               "ObservedTimepointSupportRNA", "ObservedTimepointSupportMET",
               "ObservedTimepointSupport", "ZeroLagSimilarity_OverlapWindow",
               "WindowMatchedLagSimilarity", "WindowMatchedSimilarityGain"]
    for key in metrics:
        result[f"Raw{key}"] = raw[key]
        result[key] = supported[key] if supported else np.nan
    result.update({
        "SupportedContinuousSimilarity": supported["Similarity"] if supported else np.nan,
        "SupportedContinuousSimilarityGain": supported["SimilarityGain"] if supported else np.nan,
        "SupportedNAlignedGridPoints": supported["NAlignedGridPoints"] if supported else np.nan,
        "LagEvidenceScore": supported["LagEvidenceScore"] if supported else np.nan,
    })
    return result
