"""Discrete and continuous lag-aware cross-omics comparisons."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from .trajectories import _numeric_times, descriptor_profile_matrix
from .utils import natural_key
from .lag_support import evaluate_lag_candidates, lag_support_summary


def _normalize_profile_for_lag(x: np.ndarray) -> np.ndarray:
    """
    Center and L2-normalize a supplied profile without cross-omics correlation.

    Lag scorers supply the finite aligned overlap to this helper.

    Centering removes baseline offset; L2 scaling reduces dominance by
    absolute amplitude while preserving trajectory shape.
    """
    x = np.asarray(x, dtype=float)
    x = np.nan_to_num(x, nan=np.nanmean(x) if not np.all(np.isnan(x)) else 0.0)
    x = x - np.mean(x)
    norm = np.linalg.norm(x)
    if norm > 0:
        x = x / norm
    return x


def _aligned_indices(n: int, lag_steps: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Positive lag means transcript trajectory precedes metabolite trajectory.
    """
    if lag_steps > 0:
        r_idx = np.arange(0, n - lag_steps)
        m_idx = np.arange(lag_steps, n)
    elif lag_steps < 0:
        k = abs(lag_steps)
        r_idx = np.arange(k, n)
        m_idx = np.arange(0, n - k)
    else:
        r_idx = np.arange(n)
        m_idx = np.arange(n)
    return r_idx, m_idx


def _lag_similarity(
    rna_profile: np.ndarray,
    met_profile: np.ndarray,
    lag_steps: int,
) -> Tuple[float, float, int]:
    """
    Center and normalize the finite aligned overlap, then calculate cosine.

    This matches the existing continuous scorer's convention and equals Pearson
    on the aligned observations. Three measured positions are required. Centering
    complete profiles before cropping can spuriously match below-mean segments.
    """
    r = np.asarray(rna_profile, dtype=float)
    m = np.asarray(met_profile, dtype=float)
    n = min(len(r), len(m))
    r = r[:n]
    m = m[:n]

    ri, mi = _aligned_indices(n, lag_steps)
    a = r[ri]
    b = m[mi]
    good = np.isfinite(a) & np.isfinite(b)
    a, b = a[good], b[good]
    if len(a) < 3:
        return np.nan, np.nan, int(len(a))
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan, np.nan, int(len(a))
    a, b = _normalize_profile_for_lag(a), _normalize_profile_for_lag(b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    cosine = float(np.clip(np.dot(a, b) / denom, -1, 1)) if denom > 0 else np.nan
    rmse = float(np.sqrt(np.mean((a - b) ** 2))) if denom > 0 else np.nan
    return cosine, rmse, int(len(a))


def _validate_lag_search(search_mode, synchronous_threshold, lag_direction):
    if search_mode not in {"synchronous_first", "exhaustive"}:
        raise ValueError("lag_search must be synchronous_first or exhaustive.")
    if not np.isfinite(synchronous_threshold) or not 0 < synchronous_threshold <= 1:
        raise ValueError("synchronous_similarity_threshold must be in (0, 1].")
    if lag_direction not in {"transcript_leads", "both"}:
        raise ValueError("lag_direction must be transcript_leads or both.")


def _synchronous_passes(zero, search_mode, threshold):
    return search_mode == "synchronous_first" and np.isfinite(zero[1]) and zero[1] >= threshold


def _best_alignment(tested, zero):
    valid = [x for x in tested if np.isfinite(x[1])]
    return min(valid, key=lambda x: (-x[1], x[2] if np.isfinite(x[2]) else np.inf,
                                     abs(x[0]), -x[0])) if valid else zero


def _association_status(best, threshold):
    lag, similarity = best[:2]
    if not np.isfinite(similarity):
        return "Insufficient_information"
    if similarity <= 0:
        return "No_positive_association"
    if lag == 0:
        return "Synchronous_association" if similarity >= threshold else "Weak_zero_lag_association"
    return "Lag_candidate"


def _lag_time_value(
    time_labels: List[str],
    lag_steps: int,
) -> Tuple[float, str]:
    """
    Report the actual time differences represented by an index displacement.
    For irregular sampling, the median difference is reported and all matched
    differences are retained as text.
    """
    times = _numeric_times(time_labels)
    if times is None:
        return np.nan, ""

    ri, mi = _aligned_indices(len(times), lag_steps)
    if len(ri) == 0:
        return np.nan, ""

    diffs = times[mi] - times[ri]
    return float(np.median(diffs)), ";".join(f"{x:g}" for x in diffs)


def cross_omics_lag_analysis(
    transcript_desc: pd.DataFrame,
    metabolite_desc: pd.DataFrame,
    output_prefix: str,
    max_lag_steps: int = 2,
    lag_direction: str = "transcript_leads",
    top_n: int = 50,
    min_similarity: float = 0.0,
    save_top_pairs: bool = True,
    search_mode: str = "synchronous_first",
    synchronous_threshold: float = 0.80,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate transcript-module x metabolite-module pairs WITHIN each condition.

    Positive BestLagSteps = transcriptomics leads metabolomics.
    Negative BestLagSteps = metabolomics leads transcriptomics.
    """
    _validate_lag_search(search_mode, synchronous_threshold, lag_direction)
    r_profiles, time_labels = descriptor_profile_matrix(transcript_desc)
    m_profiles, time_labels_m = descriptor_profile_matrix(metabolite_desc)

    if time_labels != time_labels_m:
        raise ValueError(
            "Transcriptomics and metabolomics descriptors use different time grids."
        )

    n_time = len(time_labels)
    # Include configured early-to-late shifts in the audit. A one- or two-point
    # overlap is explicitly unscorable rather than silently becoming evidence.
    max_allowed = max(0, min(int(max_lag_steps), n_time - 1))

    if lag_direction == "transcript_leads":
        lags = list(range(0, max_allowed + 1))
    else:
        lags = list(range(-max_allowed, max_allowed + 1))

    r_ann = transcript_desc.set_index("StateID")
    m_ann = metabolite_desc.set_index("StateID")

    records = []

    conditions = sorted(
        set(transcript_desc["Condition"]).intersection(
            set(metabolite_desc["Condition"])
        ),
        key=natural_key,
    )

    for condition in conditions:
        r_states = transcript_desc.loc[
            transcript_desc["Condition"] == condition, "StateID"
        ].astype(str).tolist()
        m_states = metabolite_desc.loc[
            metabolite_desc["Condition"] == condition, "StateID"
        ].astype(str).tolist()

        print(
            f"Condition {condition}: evaluating "
            f"{len(r_states) * len(m_states)} RNA x MET pairs."
        )

        for r_state in tqdm(r_states, desc=f"Lag analysis {condition}"):
            r_profile = r_profiles[r_state]

            for m_state in m_states:
                m_profile = m_profiles[m_state]

                zero_score = _lag_similarity(r_profile, m_profile, 0)
                zero = (0, *zero_score)
                skip = _synchronous_passes(zero, search_mode, synchronous_threshold)
                lag_results = [zero]
                for lag in ([] if skip else [k for k in lags if k != 0]):
                    cos, rmse, n_aligned = _lag_similarity(
                        r_profile,
                        m_profile,
                        lag,
                    )
                    lag_results.append((lag, cos, rmse, n_aligned))

                best = _best_alignment(lag_results, zero)
                valid_nonzero = sum(x[0] != 0 and np.isfinite(x[1]) for x in lag_results)

                best_lag, best_cos, best_rmse, n_aligned = best
                median_lag_time, lag_time_values = _lag_time_value(
                    time_labels,
                    best_lag,
                )

                if best_lag > 0:
                    relationship = "Transcriptomics_leads"
                elif best_lag < 0:
                    relationship = "Metabolomics_leads"
                else:
                    relationship = "Synchronous"
                association = _association_status(best, synchronous_threshold)
                if association in {"Insufficient_information", "No_positive_association", "Weak_zero_lag_association"}:
                    relationship = association

                rr = r_ann.loc[r_state]
                mm = m_ann.loc[m_state]

                records.append({
                    "Condition": condition,
                    "TranscriptState": r_state,
                    "MetaboliteState": m_state,
                    "TranscriptModule": rr["ID"],
                    "MetaboliteModule": mm["ID"],
                    "TranscriptTrajectoryMetric": rr.get("TrajectoryMetric", ""),
                    "MetaboliteTrajectoryMetric": mm.get("TrajectoryMetric", ""),
                    "LagSearchMode": search_mode,
                    "LagDirection": lag_direction,
                    "SynchronousSimilarityThreshold": synchronous_threshold,
                    "AssociationStatus": association,
                    "LagAnalysisStatus": ("Skipped_synchronous" if skip else
                        "No_nonzero_lags_configured" if len(lags) == 1 else
                        "Insufficient_overlap_or_variation" if valid_nonzero == 0 else "Evaluated"),
                    "NTestedLags": len(lag_results),
                    "NValidNonzeroLags": valid_nonzero,
                    "MinAlignedTimepoints": 3,
                    "TranscriptPattern": rr.get("Pattern", ""),
                    "MetabolitePattern": mm.get("Pattern", ""),
                    "TranscriptOverallTrend": rr.get("OverallTrend", ""),
                    "MetaboliteOverallTrend": mm.get("OverallTrend", ""),
                    "TranscriptPeak": rr.get("Peak", ""),
                    "MetabolitePeak": mm.get("Peak", ""),
                    "TranscriptDynamicRange": rr.get("DynamicRange", np.nan),
                    "MetaboliteDynamicRange": mm.get("DynamicRange", np.nan),
                    "TranscriptMemberCoherence": rr.get(
                        "MemberConcordanceFraction", np.nan
                    ),
                    "MetaboliteMemberCoherence": mm.get(
                        "MemberConcordanceFraction", np.nan
                    ),
                    "Similarity_Lag0": zero[1],
                    "RMSE_Lag0": zero[2],
                    "BestLagSteps": int(best_lag) if np.isfinite(best_cos) else np.nan,
                    "BestLagTimeMedian": median_lag_time if np.isfinite(best_cos) else np.nan,
                    "LagTimeDifferences": lag_time_values if np.isfinite(best_cos) else "",
                    "BestLagSimilarity": best_cos,
                    "BestLagRMSE": best_rmse,
                    "SimilarityGain": (
                        float(best_cos - zero[1])
                        if np.isfinite(zero[1]) else np.nan
                    ),
                    "NAlignedTimepoints": int(n_aligned),
                    "RelationshipType": relationship,
                })

    all_pairs = pd.DataFrame(records)
    all_file = f"{output_prefix}_cross_omics_lag_all_pairs.csv"
    all_pairs.to_csv(all_file, index=False)
    print(f"Saved condition-aware lag results: {all_file}")

    if all_pairs.empty:
        return all_pairs, pd.DataFrame()

    shortlist = all_pairs[
        all_pairs["BestLagSimilarity"] >= float(min_similarity)
    ].copy()

    shortlist["_gain_sort"] = shortlist["SimilarityGain"].fillna(-np.inf)
    shortlist = shortlist.sort_values(
        ["BestLagSimilarity", "_gain_sort"],
        ascending=[False, False],
    ).drop(columns="_gain_sort").head(max(1, int(top_n)))

    if save_top_pairs:
        shortlist_file = f"{output_prefix}_cross_omics_lag_top_pairs.csv"
        shortlist.to_csv(shortlist_file, index=False)
        print(f"Saved top condition-aware lag pairs: {shortlist_file}")

    return all_pairs, shortlist


def _continuous_profiles(
    continuous_long: pd.DataFrame,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Return StateID -> regular-grid times and predicted values."""
    times = {}
    profiles = {}
    if continuous_long.empty:
        return times, profiles
    regular = continuous_long[continuous_long["RegularGridPoint"] == True].copy()  # noqa: E712
    for state, sub in regular.groupby("StateID", sort=False):
        sub = sub.sort_values("Time")
        times[str(state)] = sub["Time"].to_numpy(dtype=float)
        profiles[str(state)] = sub["PredictedResponse"].to_numpy(dtype=float)
    return times, profiles


def _continuous_shift_similarity(
    times: np.ndarray,
    rna: np.ndarray,
    met: np.ndarray,
    lag_time: float,
) -> Tuple[float, float, float, int]:
    """
    Compare RNA(t) with MET(t + lag_time).

    Positive lag_time means RNA precedes metabolomics.
    Returns cosine, RMSE, Pearson-style cross-correlation, n aligned grid points.
    """
    t = np.asarray(times, dtype=float)
    r = np.asarray(rna, dtype=float)
    m = np.asarray(met, dtype=float)
    mask = np.isfinite(t) & np.isfinite(r) & np.isfinite(m)
    t = t[mask]
    r = r[mask]
    m = m[mask]
    if len(t) < 3:
        return np.nan, np.nan, np.nan, 0

    shifted = t + float(lag_time)
    valid = (shifted >= t.min() - 1e-12) & (shifted <= t.max() + 1e-12)
    if valid.sum() < 3:
        return np.nan, np.nan, np.nan, int(valid.sum())

    a = r[valid]
    b = np.interp(shifted[valid], t, m)
    good = np.isfinite(a) & np.isfinite(b)
    a = a[good]
    b = b[good]
    if len(a) < 3:
        return np.nan, np.nan, np.nan, int(len(a))
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan, np.nan, np.nan, int(len(a))

    an = _normalize_profile_for_lag(a)
    bn = _normalize_profile_for_lag(b)
    denom = np.linalg.norm(an) * np.linalg.norm(bn)
    cosine = float(np.dot(an, bn) / denom) if denom > 0 else np.nan
    rmse = float(np.sqrt(np.mean((an - bn) ** 2)))
    if np.std(a) > 0 and np.std(b) > 0:
        corr = float(np.corrcoef(a, b)[0, 1])
    else:
        corr = np.nan
    return cosine, rmse, corr, int(len(a))


def continuous_cross_omics_lag_analysis(
    transcript_long: pd.DataFrame,
    metabolite_long: pd.DataFrame,
    transcript_desc: pd.DataFrame,
    metabolite_desc: pd.DataFrame,
    transcript_cont_desc: pd.DataFrame,
    metabolite_cont_desc: pd.DataFrame,
    output_prefix: str,
    lag_max: Optional[float],
    lag_step: Optional[float],
    default_grid_step: float,
    lag_direction: str,
    top_n: int,
    min_similarity: float,
    save_top_pairs: bool = True,
    min_overlap_fraction: float = 0.70,
    min_similarity_gain: float = 0.05,
    min_observed_support: int = 4,
    overlap_penalty: float = 0.0,
    save_candidates: bool = False,
    search_mode: str = "synchronous_first",
    synchronous_threshold: float = 0.80,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Report unpenalized lag metrics and a separate supported shortlist.

    The top-pairs CSV retains the unpenalized ranking under the chosen search
    policy. Full audit exports
    additionally include the supported ranking and every tested candidate lag.
    """
    _validate_lag_search(search_mode, synchronous_threshold, lag_direction)
    r_times, r_profiles = _continuous_profiles(transcript_long)
    m_times, m_profiles = _continuous_profiles(metabolite_long)
    if not r_profiles or not m_profiles:
        return pd.DataFrame(), pd.DataFrame()

    def observed_positions(frame):
        observed = frame.loc[
            frame["ObservedTimepoint"] & np.isfinite(frame["ObservedResponse"])
        ]
        return {str(state): group["Time"].unique()
                for state, group in observed.groupby("StateID", sort=False)}

    r_observed = observed_positions(transcript_long)
    m_observed = observed_positions(metabolite_long)
    candidates_file = f"{output_prefix}_continuous_lag_candidates.csv"
    candidates_written = False

    r_ann = transcript_desc.set_index("StateID")
    m_ann = metabolite_desc.set_index("StateID")
    r_cont = transcript_cont_desc.set_index("StateID")
    m_cont = metabolite_cont_desc.set_index("StateID")

    # Derive global grid limits from any state; all continuous trajectories use
    # the same selected time grid in one MATE run.
    example_state = next(iter(r_profiles))
    grid = r_times[example_state]
    if len(grid) < 3:
        return pd.DataFrame(), pd.DataFrame()

    span = float(grid[-1] - grid[0])
    max_lag = float(lag_max) if lag_max is not None else span / 2.0
    step = float(lag_step) if lag_step is not None else float(default_grid_step)
    if not np.isfinite(step) or not np.isfinite(max_lag) or step <= 0 or max_lag < 0:
        raise ValueError("Continuous lag step must be >0 and lag max must be >=0.")

    positive = np.arange(0.0, max_lag + step * 1e-9, step)
    if lag_direction == "transcript_leads":
        lags = positive
    else:
        negative = -positive[1:][::-1]
        lags = np.concatenate([negative, positive])

    records = []
    conditions = sorted(
        set(transcript_desc["Condition"]).intersection(set(metabolite_desc["Condition"])),
        key=natural_key,
    )

    for condition in conditions:
        r_states = transcript_desc.loc[
            transcript_desc["Condition"] == condition, "StateID"
        ].astype(str).tolist()
        m_states = metabolite_desc.loc[
            metabolite_desc["Condition"] == condition, "StateID"
        ].astype(str).tolist()

        for r_state in tqdm(r_states, desc=f"Continuous lag {condition}"):
            if r_state not in r_profiles or r_state not in r_times:
                continue
            rt = r_times[r_state]
            rv = r_profiles[r_state]

            for m_state in m_states:
                if m_state not in m_profiles or m_state not in m_times:
                    continue
                mt = m_times[m_state]
                mv = m_profiles[m_state]
                if len(rt) != len(mt) or not np.allclose(rt, mt):
                    start, end = max(rt[0], mt[0]), min(rt[-1], mt[-1])
                    common_t = np.union1d(rt, mt)
                    common_t = common_t[(common_t >= start) & (common_t <= end)]
                    if len(common_t) < 3:
                        continue
                    rv_use = np.interp(common_t, rt, rv)
                    mv_use = np.interp(common_t, mt, mv)
                    t_use = common_t
                else:
                    t_use, rv_use, mv_use = rt, rv, mv

                zero = (0.0, *_continuous_shift_similarity(t_use, rv_use, mv_use, 0.0))
                skip = _synchronous_passes(zero, search_mode, synchronous_threshold)
                tested = [zero]
                for lag in ([] if skip else [k for k in lags if k != 0]):
                    cos, rmse, corr, n_aligned = _continuous_shift_similarity(
                        t_use, rv_use, mv_use, float(lag)
                    )
                    tested.append((float(lag), cos, rmse, corr, n_aligned))

                best = _best_alignment(tested, zero)
                best_lag, best_cos, best_rmse, best_corr, n_align = best
                valid_nonzero = sum(x[0] != 0 and np.isfinite(x[1]) for x in tested)

                candidates = evaluate_lag_candidates(
                    rt, rv, mt, mv, [x[0] for x in tested],
                    r_observed.get(r_state, []), m_observed.get(m_state, []),
                    min_overlap=min_overlap_fraction, min_gain=min_similarity_gain,
                    min_observed=min_observed_support, penalty=overlap_penalty,
                    min_similarity=min_similarity,
                )
                support = lag_support_summary(candidates, best_lag, min_similarity)
                if not np.isfinite(best_cos):
                    support["BestLagRaw"] = np.nan
                support.update({
                    "MinOverlapFraction": min_overlap_fraction,
                    "MinSimilarityGain": min_similarity_gain,
                    "MinObservedSupport": min_observed_support,
                    "OverlapPenalty": overlap_penalty,
                })

                if best_lag > 1e-12:
                    relation = "Transcriptomics_leads"
                elif best_lag < -1e-12:
                    relation = "Metabolomics_leads"
                else:
                    relation = "Synchronous"
                association = _association_status(best, synchronous_threshold)
                if association in {"Insufficient_information", "No_positive_association", "Weak_zero_lag_association"}:
                    relation = association

                rr = r_ann.loc[r_state]
                mm = m_ann.loc[m_state]
                rc = r_cont.loc[r_state]
                mc = m_cont.loc[m_state]

                if save_candidates:
                    audit = pd.DataFrame(candidates)
                    audit.insert(0, "Condition", condition)
                    audit.insert(1, "TranscriptState", r_state)
                    audit.insert(2, "MetaboliteState", m_state)
                    audit.insert(3, "TranscriptModule", rr["ID"])
                    audit.insert(4, "MetaboliteModule", mm["ID"])
                    audit["IsRawBest"] = np.isfinite(best_cos) & np.isclose(audit["Lag"], best_lag)
                    audit["IsSupportedBest"] = np.isclose(audit["Lag"], support["BestLagSupported"])
                    audit.to_csv(candidates_file, index=False,
                                 mode="a" if candidates_written else "w",
                                 header=not candidates_written)
                    candidates_written = True

                records.append({
                    "Condition": condition,
                    "TranscriptState": r_state,
                    "MetaboliteState": m_state,
                    "TranscriptModule": rr["ID"],
                    "MetaboliteModule": mm["ID"],
                    "TranscriptTrajectoryMetric": rr.get("TrajectoryMetric", ""),
                    "MetaboliteTrajectoryMetric": mm.get("TrajectoryMetric", ""),
                    "LagSearchMode": search_mode,
                    "LagDirection": lag_direction,
                    "SynchronousSimilarityThreshold": synchronous_threshold,
                    "AssociationStatus": association,
                    "LagAnalysisStatus": ("Skipped_synchronous" if skip else
                        "No_nonzero_lags_configured" if len(lags) == 1 else
                        "Insufficient_overlap_or_variation" if valid_nonzero == 0 else "Evaluated"),
                    "NTestedLags": len(tested),
                    "NValidNonzeroLags": valid_nonzero,
                    "TranscriptPattern": rr.get("Pattern", ""),
                    "MetabolitePattern": mm.get("Pattern", ""),
                    "TranscriptResponseStatePattern": rr.get("ResponseStatePattern", ""),
                    "MetaboliteResponseStatePattern": mm.get("ResponseStatePattern", ""),
                    "TrajectoryModelRNA": rc.get("TrajectoryModelUsed", ""),
                    "TrajectoryModelMET": mc.get("TrajectoryModelUsed", ""),
                    "ContinuousSimilarity_Lag0": zero[1],
                    "ContinuousRMSE_Lag0": zero[2],
                    "ContinuousCCF_Lag0": zero[3],
                    "BestContinuousLagTime": best_lag if np.isfinite(best_cos) else np.nan,
                    "BestContinuousSimilarity": best_cos,
                    "BestContinuousRMSE": best_rmse,
                    "BestContinuousCrossCorrelation": best_corr,
                    "ContinuousSimilarityGain": (
                        float(best_cos - zero[1]) if np.isfinite(zero[1]) else np.nan
                    ),
                    "NAlignedGridPoints": int(n_align),
                    "ContinuousRelationshipType": relation,
                    "RNA_ContinuousPeakTime": rc.get("ContinuousPeakTime", np.nan),
                    "MET_ContinuousPeakTime": mc.get("ContinuousPeakTime", np.nan),
                    "ContinuousPeakLag": (
                        float(mc.get("ContinuousPeakTime") - rc.get("ContinuousPeakTime"))
                        if np.isfinite(rc.get("ContinuousPeakTime", np.nan))
                        and np.isfinite(mc.get("ContinuousPeakTime", np.nan))
                        else np.nan
                    ),
                    "RNA_ContinuousAbsPeakTime": rc.get("ContinuousAbsPeakTime", np.nan),
                    "MET_ContinuousAbsPeakTime": mc.get("ContinuousAbsPeakTime", np.nan),
                    "ContinuousAbsPeakLag": (
                        float(mc.get("ContinuousAbsPeakTime") - rc.get("ContinuousAbsPeakTime"))
                        if np.isfinite(rc.get("ContinuousAbsPeakTime", np.nan))
                        and np.isfinite(mc.get("ContinuousAbsPeakTime", np.nan))
                        else np.nan
                    ),
                    "RNA_ResponseOnsetTime": rc.get("ContinuousResponseOnsetTime", np.nan),
                    "MET_ResponseOnsetTime": mc.get("ContinuousResponseOnsetTime", np.nan),
                    "ContinuousOnsetLag": (
                        float(mc.get("ContinuousResponseOnsetTime") - rc.get("ContinuousResponseOnsetTime"))
                        if np.isfinite(rc.get("ContinuousResponseOnsetTime", np.nan))
                        and np.isfinite(mc.get("ContinuousResponseOnsetTime", np.nan))
                        else np.nan
                    ),
                    "RNA_OnsetLeftCensored": rc.get("OnsetLeftCensored", False),
                    "MET_OnsetLeftCensored": mc.get("OnsetLeftCensored", False),
                    "RNA_MeanCIWidth": rc.get("MeanCIWidth", np.nan),
                    "MET_MeanCIWidth": mc.get("MeanCIWidth", np.nan),
                    "ModelEstimatedLag": True,
                    **support,
                })

    all_pairs = pd.DataFrame(records)
    all_file = f"{output_prefix}_continuous_lag_all_pairs.csv"
    all_pairs.to_csv(all_file, index=False)
    print(f"Saved continuous-time lag results: {all_file}")

    if all_pairs.empty:
        return all_pairs, pd.DataFrame()

    print(f"Continuous lag support categories: {all_pairs['LagSupportStatus'].value_counts().to_dict()}")

    top = all_pairs[
        all_pairs["BestContinuousSimilarity"] >= float(min_similarity)
    ].copy()
    top["_gain_sort"] = top["ContinuousSimilarityGain"].fillna(-np.inf)
    top = top.sort_values(
        ["BestContinuousSimilarity", "_gain_sort"],
        ascending=[False, False],
    ).drop(columns="_gain_sort").head(max(1, int(top_n)))
    if save_top_pairs:
        top_file = f"{output_prefix}_continuous_lag_top_pairs.csv"
        top.to_csv(top_file, index=False)
        print(f"Saved top continuous-time lag pairs: {top_file}")
    supported_top = all_pairs[
        all_pairs["LagSupportStatus"] == "Supported_lag_candidate"
    ].sort_values(
        ["LagEvidenceScore", "SupportedContinuousSimilarityGain"], ascending=False
    ).head(max(1, int(top_n)))
    if save_top_pairs:
        supported_file = f"{output_prefix}_continuous_lag_supported_pairs.csv"
        supported_top.to_csv(supported_file, index=False)
        print(f"Saved supported continuous lag candidates: {supported_file}")
    return all_pairs, supported_top
