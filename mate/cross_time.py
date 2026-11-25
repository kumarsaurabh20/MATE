"""Complementary cross-time associations across a fixed matched-context panel.

Time coordinates select responses; contexts, never interpolated positions or
replicates, are the observations in covariance/Pearson. Existing trajectories
and SVD fingerprints are consumed unchanged.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .trajectories import (
    get_trajectory_time_columns,
    trajectory_time_labels,
)


RANK_COLUMNS = [
    "GlobalRank",
    "GlobalRankWorstTie",
    "METRankForRNA",
    "RNARankForMET",
    "MutualRank",
    "MutualRankGlobal",
]
PAIR_COLUMNS = [
    "TranscriptModule",
    "MetaboliteModule",
    "RNATime",
    "METTime",
    "TimeSeparation",
    "TemporalDirection",
    "CoordinateBasis",
    "RNAObservedCoordinate",
    "METObservedCoordinate",
    "NMatchedContexts",
    "MatchedContexts",
    "AssociationMethod",
    "Score",
    "AssociationSign",
    "Covariance",
    "Pearson",
    "PairStatus",
    "BestTimeTieCount",
] + RANK_COLUMNS
ALL_PAIR_COLUMNS = (
    PAIR_COLUMNS[:11]
    + [
        "Covariance",
        "Pearson",
        "PairStatus",
        "CovarianceSign",
        "PearsonSign",
    ]
    + [method + col for method in ["Covariance", "Pearson"] for col in RANK_COLUMNS]
)


@dataclass
class ContextPanel:
    rna_ids: list
    met_ids: list
    rna_times: np.ndarray
    met_times: np.ndarray
    contexts: list
    rna: np.ndarray  # context x module x time
    met: np.ndarray
    rna_observed: np.ndarray
    met_observed: np.ndarray
    basis: str
    excluded_contexts: dict


def validate_cross_time_options(options, continuous_enabled):
    enabled = getattr(options, "cross_time_covariance", False)
    dependent = (
        getattr(options, "cross_time_modeled", False)
        or getattr(options, "cross_time_feature_top_n", 0)
        or getattr(options, "cross_time_feature_pairs", "")
    )
    if dependent and not enabled:
        raise ValueError(
            "Cross-time modeling/refinement requires --cross_time_covariance."
        )
    if getattr(options, "cross_time_min_contexts", 3) < 2:
        raise ValueError("--cross_time_min_contexts must be at least 2.")
    if getattr(options, "cross_time_feature_top_n", 0) < 0:
        raise ValueError("--cross_time_feature_top_n must be nonnegative.")
    if getattr(options, "cross_time_modeled", False) and not continuous_enabled:
        raise ValueError(
            "--cross_time_modeled requires continuous trajectory modeling."
        )
    path = getattr(options, "cross_time_feature_pairs", "")
    if path:
        read_selected_pairs(path)


def read_selected_pairs(path):
    frame = pd.read_csv(Path(path).expanduser(), dtype=str)
    required = ["TranscriptModule", "MetaboliteModule"]
    if not set(required) <= set(frame.columns):
        raise ValueError(
            "Cross-time feature pairs CSV requires TranscriptModule and MetaboliteModule columns."
        )
    frame = frame[required].copy()
    if frame.isna().any().any():
        raise ValueError(
            "Cross-time feature pairs must contain two nonempty module IDs per row."
        )
    for col in required:
        frame[col] = frame[col].str.strip()
        if frame[col].eq("").any():
            raise ValueError("Cross-time feature pairs contain an empty module ID.")
    return frame.drop_duplicates()


def numeric_time_coordinates(labels):
    """Parse numeric coordinates, including scientific notation and unit suffixes.

    Do not extract embedded digits from arbitrary ordinal labels such as stage1.
    A common optional suffix (e.g. hpi) specifies input units, not a conversion.
    """
    pattern = r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([A-Za-z]*)\s*"
    matches = [re.fullmatch(pattern, str(label)) for label in labels]
    if any(match is None for match in matches):
        raise ValueError(
            "Cross-time covariance requires numeric time coordinates, optionally followed by a common unit suffix."
        )
    if len({match.group(2).lower() for match in matches}) > 1:
        raise ValueError(
            "Cross-time time labels must use one consistent unit suffix; convert mixed units to numeric coordinates first."
        )
    values = np.asarray([float(match.group(1)) for match in matches])
    if not np.isfinite(values).all():
        raise ValueError("Cross-time time coordinates must be finite.")
    return values


def _descriptor_cube(frame):
    required = {"ID", "Condition"}
    if not required <= set(frame.columns):
        raise ValueError(
            "Cross-time covariance requires module ID and matched Condition trajectories."
        )
    frame = frame.copy()
    if frame[["ID", "Condition"]].isna().any().any():
        raise ValueError("Cross-time module IDs and context labels cannot be missing.")
    frame["ID"] = frame.ID.astype(str)
    frame["Condition"] = frame.Condition.astype(str)
    if frame.duplicated(["ID", "Condition"]).any():
        raise ValueError(
            "Cross-time trajectories contain duplicate module/context rows."
        )
    cols = get_trajectory_time_columns(frame)
    times = numeric_time_coordinates(trajectory_time_labels(cols))
    if not len(times) or len(np.unique(times)) != len(times):
        raise ValueError(
            "Cross-time covariance requires distinct numeric time coordinates; no ordinal-time fallback is used."
        )
    order = np.argsort(times)
    cols = [cols[i] for i in order]
    times = times[order]
    ids = frame.ID.drop_duplicates().tolist()
    contexts = sorted(frame.Condition.unique().tolist())
    values = np.full((len(contexts), len(ids), len(times)), np.nan)
    for i, ctx in enumerate(contexts):
        sub = frame.loc[frame.Condition == ctx].set_index("ID").reindex(ids)
        values[i] = sub[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    return ids, times, contexts, values


def observed_context_panel(rna_desc, met_desc):
    rids, rt, rc, r = _descriptor_cube(rna_desc)
    mids, mt, mc, m = _descriptor_cube(met_desc)
    contexts, excluded = [], {}
    for ctx in sorted(set(rc) | set(mc)):
        if ctx not in rc or ctx not in mc:
            excluded[ctx] = "Context absent from one omics layer"
        elif not (
            np.isfinite(r[rc.index(ctx)]).all() and np.isfinite(m[mc.index(ctx)]).all()
        ):
            excluded[ctx] = (
                "Incomplete/nonfinite module response; excluded from the entire comparison universe"
            )
        else:
            contexts.append(ctx)
    return ContextPanel(
        rids,
        mids,
        rt,
        mt,
        contexts,
        r[[rc.index(c) for c in contexts]],
        m[[mc.index(c) for c in contexts]],
        np.ones(len(rt), bool),
        np.ones(len(mt), bool),
        "observed",
        excluded,
    )


def modeled_context_panel(rna_long, met_long, observed):
    """Use fitted values at the output grid union, keeping the observed panel fixed."""

    def cube(frame, ids, observed_times):
        if frame.duplicated(["ID", "Condition", "Time"]).any():
            raise ValueError("Duplicate modeled module/context/time rows.")
        times = np.sort(
            pd.to_numeric(frame.Time, errors="raise").unique().astype(float)
        )
        if not len(times) or not np.isfinite(times).all():
            raise ValueError(
                "Modeled cross-time coordinates must be finite numeric values."
            )
        if not all(
            np.any(np.isclose(t, times, rtol=0, atol=1e-9)) for t in observed_times
        ):
            raise ValueError(
                "Fitted time coordinates do not cover the actual observed numeric coordinates."
            )
        index = pd.MultiIndex.from_product(
            [observed.contexts, ids, times], names=["Condition", "ID", "Time"]
        )
        values = frame.set_index(["Condition", "ID", "Time"])[
            "PredictedResponse"
        ].reindex(index)
        values = (
            pd.to_numeric(values, errors="coerce")
            .to_numpy(float)
            .reshape(len(observed.contexts), len(ids), len(times))
        )
        if not np.isfinite(values).all():
            raise ValueError(
                "Modeled covariance cannot change the observed matched-context/module universe; missing fitted values."
            )
        measured = np.array(
            [np.any(np.isclose(t, observed_times, rtol=0, atol=1e-9)) for t in times]
        )
        return times, values, measured

    rt, r, ro = cube(rna_long, observed.rna_ids, observed.rna_times)
    mt, m, mo = cube(met_long, observed.met_ids, observed.met_times)
    return ContextPanel(
        observed.rna_ids,
        observed.met_ids,
        rt,
        mt,
        observed.contexts,
        r,
        m,
        ro,
        mo,
        "modeled",
        dict(observed.excluded_contexts),
    )


def context_associations(rna, met):
    """Sample covariance and signed Pearson for context x candidate matrices."""
    x, y = np.asarray(rna, float), np.asarray(met, float)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0] or x.shape[0] < 2:
        raise ValueError(
            "Covariance requires at least two matched contexts in both layers."
        )
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(
            "Use a complete fixed context panel; pairwise context deletion is not supported."
        )
    xc, yc = x - x.mean(axis=0), y - y.mean(axis=0)
    nx, ny = np.linalg.norm(xc, axis=0), np.linalg.norm(yc, axis=0)
    # Treat floating-point residue of constant vectors as constant.
    cx = nx <= 16 * np.finfo(float).eps * np.max(np.abs(x), axis=0)
    cy = ny <= 16 * np.finfo(float).eps * np.max(np.abs(y), axis=0)
    xc[:, cx], yc[:, cy] = 0, 0
    cov = xc.T @ yc / (len(x) - 1)
    denom = np.outer(nx, ny)
    valid = ~(cx[:, None] | cy[None, :]) & (denom > 0)
    pearson = np.full(cov.shape, np.nan)
    np.divide(cov * (len(x) - 1), denom, out=pearson, where=valid)
    pearson = np.clip(pearson, -1, 1)
    return cov, pearson


def reciprocal_ranks(scores):
    """Signed descending ranks. Round to 12 decimals for reproducible ties."""
    scores = np.asarray(scores, float)
    rounded = np.round(scores, 12)
    finite = np.isfinite(scores)
    result = {}
    for name, method in [("GlobalRank", "min"), ("GlobalRankWorstTie", "max")]:
        ranked = np.full(scores.shape, np.nan)
        ranked[finite] = rankdata(-rounded[finite], method=method)
        result[name] = ranked
    frame = pd.DataFrame(np.where(finite, rounded, np.nan))
    result["METRankForRNA"] = frame.rank(
        axis=1, ascending=False, method="average"
    ).to_numpy()
    result["RNARankForMET"] = frame.rank(
        axis=0, ascending=False, method="average"
    ).to_numpy()
    result["MutualRank"] = np.sqrt(result["METRankForRNA"] * result["RNARankForMET"])
    ranked = np.full(scores.shape, np.nan)
    ranked[finite] = rankdata(result["MutualRank"][finite], method="min")
    result["MutualRankGlobal"] = ranked
    return result


def _sign(values):
    return np.select(
        [~np.isfinite(values), values > 0, values < 0],
        ["undefined", "positive", "negative"],
        default="zero",
    )


def _pair_frame(panel, rtime, mtime, robs, mobs, cov, pearson):
    shape = cov.shape
    rt = np.broadcast_to(rtime, shape).ravel()
    mt = np.broadcast_to(mtime, shape).ravel()
    status = np.where(np.isfinite(pearson), "valid", "constant_context_response")
    return pd.DataFrame(
        {
            "TranscriptModule": np.repeat(panel.rna_ids, len(panel.met_ids)),
            "MetaboliteModule": np.tile(panel.met_ids, len(panel.rna_ids)),
            "RNATime": rt,
            "METTime": mt,
            "TimeSeparation": mt - rt,
            "TemporalDirection": np.select(
                [mt > rt, mt < rt],
                ["RNA_leading", "MET_leading"],
                default="synchronous",
            ),
            "CoordinateBasis": panel.basis,
            "RNAObservedCoordinate": np.broadcast_to(robs, shape).ravel(),
            "METObservedCoordinate": np.broadcast_to(mobs, shape).ravel(),
            "NMatchedContexts": len(panel.contexts),
            "MatchedContexts": json.dumps(panel.contexts),
            "Covariance": cov.ravel(),
            "Pearson": pearson.ravel(),
            "PairStatus": status.ravel(),
        }
    )


def _append_ranks(frame, scores, prefix=""):
    for col, values in reciprocal_ranks(scores).items():
        frame[prefix + col] = values.ravel()


def run_cross_time_associations(
    panel, output_prefix, *, direction="transcript_leads", min_contexts=3
):
    """Stream the complete time matrix and rank independently maximized methods.

    Memory is O(RNA x MET), independent of the number of time combinations.
    Best-coordinate ties use ascending RNA time then ascending MET time.
    """
    if direction not in {"transcript_leads", "both"} or min_contexts < 2:
        raise ValueError("Invalid cross-time direction or minimum context count.")
    prefix = f"{output_prefix}_cross_time_{panel.basis}"
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    cells = [
        (i, j)
        for i, rt in enumerate(panel.rna_times)
        for j, mt in enumerate(panel.met_times)
        if direction == "both" or mt >= rt
    ]
    status = {
        "Status": "complete",
        "CoordinateBasis": panel.basis,
        "Direction": direction,
        "NMatchedContexts": len(panel.contexts),
        "MatchedContexts": panel.contexts,
        "ExcludedContexts": panel.excluded_contexts,
        "MinimumContexts": min_contexts,
        "NRNAModules": len(panel.rna_ids),
        "NMETModules": len(panel.met_ids),
        "NTimeCombinations": len(cells),
        "CandidatePairsPerTime": len(panel.rna_ids) * len(panel.met_ids),
        "ContextPolicy": "One complete finite context panel across all modules and selected coordinates; no pairwise deletion",
        "CovarianceDefinition": "Sample covariance across contexts, ddof=1",
        "RankTies": "Scores rounded to 12 decimals; global min/worst; directional average; mutual sqrt(directional ranks); mutual-global min",
        "BestCoordinateTies": "Maximum signed score; first ascending RNA time then MET time; ties counted at 12 decimals",
        "Limitations": "Small context panels give unstable associations; contexts are not biological replicates. Scores/ranks are not probabilities. Time separation is not an identified biochemical delay.",
    }
    if (
        len(panel.contexts) < min_contexts
        or not cells
        or not panel.rna_ids
        or not panel.met_ids
    ):
        status["Status"] = "skipped"
        status["Reason"] = (
            "Insufficient complete matched contexts, module candidates, or admissible numeric time combinations"
        )
        pd.DataFrame(columns=ALL_PAIR_COLUMNS).to_csv(
            prefix + "_all_pairs.csv", index=False
        )
        best = {
            m: pd.DataFrame(columns=PAIR_COLUMNS) for m in ["covariance", "pearson"]
        }
    else:
        best_score = {
            k: np.full((len(panel.rna_ids), len(panel.met_ids)), -np.inf)
            for k in ["covariance", "pearson"]
        }
        best_cell = {k: np.full_like(v, -1, dtype=int) for k, v in best_score.items()}
        ties = {k: np.zeros_like(v, dtype=int) for k, v in best_score.items()}
        first = True
        for c, (i, j) in enumerate(cells):
            cov, pearson = context_associations(panel.rna[:, :, i], panel.met[:, :, j])
            frame = _pair_frame(
                panel,
                panel.rna_times[i],
                panel.met_times[j],
                panel.rna_observed[i],
                panel.met_observed[j],
                cov,
                pearson,
            )
            frame["CovarianceSign"], frame["PearsonSign"] = _sign(cov.ravel()), _sign(
                pearson.ravel()
            )
            for method, values in [("covariance", cov), ("pearson", pearson)]:
                _append_ranks(frame, values, method.capitalize())
                rounded, prev = np.round(values, 12), np.round(best_score[method], 12)
                improved = np.isfinite(values) & (rounded > prev)
                equal = np.isfinite(values) & (rounded == prev)
                best_score[method][improved] = values[improved]
                best_cell[method][improved] = c
                ties[method][improved] = 1
                ties[method][equal] += 1
            frame[ALL_PAIR_COLUMNS].to_csv(
                prefix + "_all_pairs.csv",
                mode="w" if first else "a",
                header=first,
                index=False,
            )
            first = False
        best = {}
        for method in best_score:
            choice = best_cell[method]
            rtime, mtime = np.full(choice.shape, np.nan), np.full(choice.shape, np.nan)
            robs, mobs = np.zeros(choice.shape, bool), np.zeros(choice.shape, bool)
            cov, pearson = np.full(choice.shape, np.nan), np.full(choice.shape, np.nan)
            # Re-evaluate only chosen cells; never keep the full time tensor in memory.
            for c in np.unique(choice[choice >= 0]):
                i, j = cells[c]
                mask = choice == c
                cc, pp = context_associations(panel.rna[:, :, i], panel.met[:, :, j])
                cov[mask], pearson[mask] = cc[mask], pp[mask]
                rtime[mask], mtime[mask] = panel.rna_times[i], panel.met_times[j]
                robs[mask], mobs[mask] = panel.rna_observed[i], panel.met_observed[j]
            frame = _pair_frame(panel, rtime, mtime, robs, mobs, cov, pearson)
            score = np.where(
                np.isfinite(best_score[method]), best_score[method], np.nan
            )
            frame["AssociationMethod"] = method
            frame["Score"] = score.ravel()
            frame["AssociationSign"] = _sign(score.ravel())
            frame["BestTimeTieCount"] = ties[method].ravel()
            frame.loc[choice.ravel() < 0, "PairStatus"] = (
                "undefined_all_time_combinations"
            )
            frame.loc[choice.ravel() < 0, "TemporalDirection"] = "undefined"
            _append_ranks(frame, score)
            best[method] = frame[PAIR_COLUMNS].sort_values(
                ["GlobalRank", "TranscriptModule", "MetaboliteModule"],
                kind="stable",
                na_position="last",
            )
    for method, frame in best.items():
        frame.to_csv(prefix + f"_{method}_pairs.csv", index=False)
    Path(prefix + "_status.json").write_text(json.dumps(status, indent=2) + "\n")
    print(
        f"Cross-time {panel.basis} associations: {status['Status']}; {len(panel.contexts)} matched contexts; {len(cells)} coordinate combinations."
    )
    return best, status
