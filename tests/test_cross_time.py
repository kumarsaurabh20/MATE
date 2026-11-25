"""Cross-time association algebra, matched panels, and frozen biological recovery."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mate.cross_time import (
    context_associations,
    modeled_context_panel,
    observed_context_panel,
    reciprocal_ranks,
    run_cross_time_associations,
    validate_cross_time_options,
)
from mate.cross_time_features import recover_existing_projection
from mate.fingerprints import calculate_sigma


DATA = Path(__file__).parent / "data"


def descriptors(values, ids=None, contexts=None, times=(12, 24, 48)):
    c, n, t = values.shape
    ids = ids or [f"module{i}" for i in range(n)]
    contexts = contexts or [f"context{i}" for i in range(c)]
    return pd.DataFrame(
        [
            dict(
                ID=module,
                Condition=ctx,
                **{f"T{k+1}_{time}": values[i, j, k] for k, time in enumerate(times)},
            )
            for i, ctx in enumerate(contexts)
            for j, module in enumerate(ids)
        ]
    )


def test_full_background_tomato_reference_recovery(tmp_path):
    # All 385 x 45 candidates, not a handpicked reference-only ranking universe.
    # The frozen means and 87 reference pairs came from the standalone analysis.
    with np.load(DATA / "cross_time_tomato.npz") as z:
        panel = observed_context_panel(
            descriptors(
                z["Observed_RNA"], z["RNA_IDs"].tolist(), z["Conditions"].tolist()
            ),
            descriptors(
                z["Observed_MET"], z["MET_IDs"].tolist(), z["Conditions"].tolist()
            ),
        )
    best, status = run_cross_time_associations(panel, tmp_path / "tomato")
    assert status["CandidatePairsPerTime"] == 17325
    assert status["NTimeCombinations"] == 6
    expected = pd.read_csv(DATA / "cross_time_tomato_references.csv")
    cols = [
        "Score",
        "GlobalRank",
        "GlobalRankWorstTie",
        "METRankForRNA",
        "RNARankForMET",
        "MutualRank",
        "MutualRankGlobal",
    ]
    for method, name in [
        ("covariance", "CrossTimeCovariance"),
        ("pearson", "CrossTimePearson"),
    ]:
        truth = expected.loc[expected.Method == name].set_index(
            ["TranscriptModule", "MetaboliteModule"]
        )
        actual = (
            best[method]
            .set_index(["TranscriptModule", "MetaboliteModule"])
            .reindex(truth.index)
        )
        np.testing.assert_allclose(actual[cols], truth[cols], atol=1e-11, rtol=1e-10)
    cov = best["covariance"].set_index(["TranscriptModule", "MetaboliteModule"])
    for r, m, score, rank, rt, mt in [
        (8, 24, 0.149505, 1, 12, 48),
        (16, 24, 0.137269, 8, 12, 48),
        (8, 11, 0.142389, 6, 12, 12),
    ]:
        row = cov.loc[
            (f"RNA::cluster{r:03}_DR_25_{r}", f"MET::cluster{m:03}_DR_25_{m}")
        ]
        assert row.Score == pytest.approx(score, abs=5e-7)
        assert (row.GlobalRank, row.RNATime, row.METTime) == (rank, rt, mt)
    complete = pd.read_csv(tmp_path / "tomato_cross_time_observed_all_pairs.csv")
    assert len(complete) == 6 * 385 * 45
    assert (complete.METTime >= complete.RNATime).all()
    assert ((complete.RNATime == 12) & (complete.METTime == 48)).sum() == 17325


@pytest.mark.parametrize(
    "met_amplitudes,expected_met_time", [([1, 0.2, 0.1], 12), ([0.1, 0.2, 1], 48)]
)
def test_synchronous_and_rna_leading_actual_hours(
    tmp_path, met_amplitudes, expected_met_time
):
    context = np.array([-1, 0, 1])[:, None, None]
    r = context * np.array([1, 0.2, 0.1])[None, None, :]
    m = context * np.array(met_amplitudes)[None, None, :]
    panel = observed_context_panel(descriptors(r), descriptors(m))
    best, _ = run_cross_time_associations(panel, tmp_path / "s")
    row = best["covariance"].iloc[0]
    assert (row.RNATime, row.METTime, row.TimeSeparation) == (
        12,
        expected_met_time,
        expected_met_time - 12,
    )
    assert row.Score == pytest.approx(1)


def test_signed_covariance_and_pearson_have_distinct_amplitude_behavior():
    x = np.array([[-2, 100], [0, 101], [2, 102]])
    y = np.array([[-3, 3], [0, 0], [3, -3]])
    cov, pearson = context_associations(x, y)
    np.testing.assert_allclose(cov, [[6, -6], [3, -3]])
    np.testing.assert_allclose(pearson, [[1, -1], [1, -1]])
    # Between-context offsets do not alter covariance.
    np.testing.assert_allclose(context_associations(x + 1000, y - 300)[0], cov)


def test_negative_association_is_not_temporal_direction(tmp_path):
    r = np.array([-1, 0, 1])[:, None, None] * np.array([1, 2, 3])[None, None, :]
    panel = observed_context_panel(descriptors(r), descriptors(-r))
    run_cross_time_associations(panel, tmp_path / "s", direction="both")
    cells = pd.read_csv(tmp_path / "s_cross_time_observed_all_pairs.csv")
    selected = cells.loc[(cells.RNATime == 12) & (cells.METTime == 48)].iloc[0]
    assert selected.Covariance < 0 and selected.Pearson == pytest.approx(-1)
    assert (
        selected.CovarianceSign == "negative"
        and selected.TemporalDirection == "RNA_leading"
    )
    assert len(cells) == 9


def test_constants_undefined_pearson_and_ties(tmp_path):
    r = np.ones((3, 2, 3))
    panel = observed_context_panel(descriptors(r), descriptors(r[:, :1]))
    best, _ = run_cross_time_associations(panel, tmp_path / "s")
    assert best["covariance"].Score.eq(0).all()
    assert best["covariance"].GlobalRank.eq(1).all()
    assert best["covariance"].GlobalRankWorstTie.eq(2).all()
    assert best["covariance"].RNARankForMET.eq(1.5).all()
    assert best["covariance"].BestTimeTieCount.eq(6).all()
    assert best["pearson"].Score.isna().all()
    assert best["pearson"].GlobalRank.isna().all()
    assert best["pearson"].TemporalDirection.eq("undefined").all()
    assert best["pearson"].RNATime.isna().all()


def test_missing_contexts_excluded_globally_and_insufficient_support(tmp_path):
    values = np.arange(27, dtype=float).reshape(3, 3, 3)
    r, m = descriptors(values), descriptors(values[:, :1])
    r.loc[0, "T1_12"] = np.nan
    panel = observed_context_panel(r, m)
    assert len(panel.contexts) == 2 and "context0" in panel.excluded_contexts
    best, status = run_cross_time_associations(panel, tmp_path / "s")
    assert status["Status"] == "skipped" and best["covariance"].empty
    assert pd.read_csv(tmp_path / "s_cross_time_observed_covariance_pairs.csv").empty
    _, status = run_cross_time_associations(panel, tmp_path / "two", min_contexts=2)
    assert status["Status"] == "complete"
    with pytest.raises(ValueError, match="two matched"):
        context_associations(np.ones((1, 2)), np.ones((1, 1)))


def test_mismatched_and_duplicate_contexts():
    values = np.arange(18, dtype=float).reshape(3, 2, 3)
    r, m = descriptors(values), descriptors(
        values, contexts=["context0", "context1", "extra"]
    )
    panel = observed_context_panel(r, m)
    assert panel.contexts == ["context0", "context1"]
    assert set(panel.excluded_contexts) == {"context2", "extra"}
    with pytest.raises(ValueError, match="duplicate"):
        observed_context_panel(pd.concat([r, r.iloc[:1]]), m)


def test_modeled_grid_preserves_context_count_and_measured_flags(tmp_path):
    r = np.arange(9, dtype=float).reshape(3, 1, 3)
    observed = observed_context_panel(descriptors(r), descriptors(r))
    rows = [
        {
            "ID": "module0",
            "Condition": f"context{i}",
            "Time": t,
            "PredictedResponse": np.interp(t, [12, 24, 48], r[i, 0]),
        }
        for i in range(3)
        for t in [12, 18, 24, 36, 48]
    ]
    long = pd.DataFrame(rows)
    panel = modeled_context_panel(long, long, observed)
    _, status = run_cross_time_associations(panel, tmp_path / "s")
    cells = pd.read_csv(tmp_path / "s_cross_time_modeled_all_pairs.csv")
    assert status["NMatchedContexts"] == 3
    assert status["NTimeCombinations"] == 15
    assert cells.CoordinateBasis.eq("modeled").all()
    assert cells.loc[cells.RNATime == 18, "RNAObservedCoordinate"].eq(False).all()
    assert cells.loc[cells.METTime == 48, "METObservedCoordinate"].all()
    with pytest.raises(ValueError, match="missing fitted"):
        modeled_context_panel(long.iloc[1:], long, observed)


def test_irregular_different_grids_and_no_ordinal_fallback(tmp_path):
    x = np.arange(9, dtype=float).reshape(3, 1, 3)
    panel = observed_context_panel(
        descriptors(x, times=[1, 5, 30]), descriptors(x, times=[2, 12, 48])
    )
    run_cross_time_associations(panel, tmp_path / "s")
    cells = pd.read_csv(tmp_path / "s_cross_time_observed_all_pairs.csv")
    assert len(cells) == 6
    assert (cells.TimeSeparation == cells.METTime - cells.RNATime).all()
    with pytest.raises(ValueError, match="numeric time"):
        observed_context_panel(
            descriptors(x, times=["early", "middle", "late"]), descriptors(x)
        )


def test_reciprocal_ties_and_complete_universe():
    result = reciprocal_ranks(np.array([[1, 1 + 1e-14, -1], [0.5, np.nan, -2]]))
    np.testing.assert_allclose(result["METRankForRNA"][0], [1.5, 1.5, 3])
    assert result["GlobalRank"][0, 1] == 1
    assert result["GlobalRankWorstTie"][0, 1] == 2
    assert np.isnan(result["MutualRank"][1, 1])
    assert result["RNARankForMET"][1, 0] == 2
    assert result["MutualRank"][0, 0] == pytest.approx(np.sqrt(1.5))


@pytest.mark.parametrize("singleton", [False, True])
def test_recover_actual_oriented_projection_without_refitting(singleton):
    x = np.array([[1, -2, 4, -1], [2, -1, 3, -2], [0, 0, 0, 0]], float)
    if singleton:
        x = x[[0, 2]]
    names = [f"f{i}" for i in range(len(x))]
    samples = ["a", "b", "c", "d"]
    df = pd.DataFrame(x, columns=samples)
    df.insert(0, "feature", names)
    v = calculate_sigma(df)
    fp = pd.Series({"ID": "r", "Members": " ".join(names), **dict(zip(samples, v))})
    _, actual, weights, residual = recover_existing_projection(df, fp, samples)
    np.testing.assert_allclose(weights @ actual, v, atol=1e-12)
    assert residual < 1e-12


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"cross_time_modeled": True}, "requires --cross_time_covariance"),
        ({"cross_time_min_contexts": 1}, "at least 2"),
        (
            {"cross_time_feature_top_n": -1, "cross_time_covariance": True},
            "nonnegative",
        ),
        (
            {"cross_time_modeled": True, "cross_time_covariance": True},
            "requires continuous",
        ),
    ],
)
def test_option_errors(kwargs, message):
    with pytest.raises(ValueError, match=message):
        validate_cross_time_options(SimpleNamespace(**kwargs), False)


def _expand_contexts(args):
    metadata_path = Path(args[args.index("--metadata") + 1])
    md = pd.read_csv(metadata_path)
    original = "Treatment" if "Treatment" in md.condition.tolist() else "Series"
    extra = []
    for condition in ["ContextB", "ContextC"]:
        new = md.loc[md.condition == original].copy()
        new["sample"] = (
            condition + "_" + new.time.astype(str) + "_" + new.replicate.astype(str)
        )
        new["condition"] = condition
        extra.append(new)
    for flag in ["--transcriptomics_table", "--metabolomics_table"]:
        path = Path(args[args.index(flag) + 1])
        frame = pd.read_csv(path)
        for k, new in enumerate(extra):
            for row in new.itertuples():
                source = f"{original}_{row.time}_{row.replicate}"
                frame[row.sample] = frame[source] + (
                    k + 1
                ) * 0.13 * row.time / 12 * np.arange(1, len(frame) + 1)
        frame.to_csv(path, index=False)
    pd.concat([md] + extra, ignore_index=True).to_csv(metadata_path, index=False)


@pytest.mark.parametrize(
    "scenario,metric",
    [
        ("reference", "delta"),
        ("continuous", "delta"),
        ("pseudotime", "delta"),
        ("reference", "effect_size"),
    ],
)
def test_pipeline_opt_in_preserves_existing_outputs_and_refines_features(
    scenario, metric, input_factory, tmp_path
):
    from mate.cli import get_args
    from mate.pipeline import main

    args = input_factory(scenario)
    args.remove("--granger")
    _expand_contexts(args)
    args += ["--trajectory_metric", metric]
    baseline = tmp_path / "baseline"
    enabled = tmp_path / "enabled"
    main(get_args(args + ["--output_dir", str(baseline)]))
    added = ["--cross_time_covariance", "--cross_time_feature_top_n", "2"]
    if scenario != "reference":
        added += ["--cross_time_modeled"]
    main(get_args(args + ["--output_dir", str(enabled)] + added))
    for original in baseline.iterdir():
        assert (
            original.read_bytes() == (enabled / original.name).read_bytes()
        ), original.name
    assert not list(baseline.glob("*cross_time*"))
    matrix = pd.read_csv(enabled / "result_cross_time_observed_all_pairs.csv")
    assert len(matrix) == 10 * 3 * 3  # four measured times -> ten RNA-leading cells
    assert matrix.NMatchedContexts.eq(3).all()
    summary = pd.read_csv(enabled / "result_cross_time_feature_summary.csv")
    assert len(summary) == 2
    linear = metric == "delta" or scenario == "pseudotime"
    assert summary.ReconstructionVerified.eq(linear).all()
    if linear:
        assert summary.CovarianceReconstructionResidual.abs().max() < 1e-10
    else:
        assert summary.SumSignedContributions.isna().all()
        assert summary.DecompositionStatus.eq("unavailable_nonlinear_effect_size").all()
    features = pd.read_csv(enabled / "result_cross_time_feature_pairs.csv")
    assert len(features) == 8
    assert features.CovarianceLocalMETRankForRNA.between(1, 2).all()
    if scenario != "reference":
        modeled = pd.read_csv(enabled / "result_cross_time_modeled_all_pairs.csv")
        assert modeled.NMatchedContexts.eq(3).all()
        assert (~modeled.RNAObservedCoordinate).any()
        # A linear interpolator reproduces observed means at measured coordinates.
        if scenario == "pseudotime":
            keys = ["TranscriptModule", "MetaboliteModule", "RNATime", "METTime"]
            paired = matrix.merge(modeled, on=keys, suffixes=("_observed", "_modeled"))
            np.testing.assert_allclose(
                paired.Covariance_observed, paired.Covariance_modeled, atol=1e-12
            )


@pytest.mark.parametrize("scenario", ["reference", "pseudotime"])
def test_pipeline_single_context_skips_complementary_method(
    scenario, input_factory, tmp_path
):
    import json
    from mate.cli import get_args
    from mate.pipeline import main

    args = input_factory(scenario)
    args.remove("--granger")
    if scenario == "pseudotime":
        args.append("--cross_time_modeled")
    main(
        get_args(
            args + ["--cross_time_covariance", "--output_dir", str(tmp_path / "out")]
        )
    )
    status = json.loads(
        (tmp_path / "out/result_cross_time_observed_status.json").read_text()
    )
    assert status["Status"] == "skipped" and status["NMatchedContexts"] == 1
    assert (tmp_path / "out/result_cross_omics_lag_all_pairs.csv").exists()
    if scenario == "pseudotime":
        modeled = json.loads(
            (tmp_path / "out/result_cross_time_modeled_status.json").read_text()
        )
        assert modeled["Status"] == "skipped"
        assert pd.read_csv(
            tmp_path / "out/result_cross_time_modeled_all_pairs.csv"
        ).empty


def test_manual_selected_pairs_validation(tmp_path):
    from mate.cross_time import read_selected_pairs

    path = tmp_path / "pairs.csv"
    pd.DataFrame(
        {"TranscriptModule": ["r", "r"], "MetaboliteModule": ["m", "m"]}
    ).to_csv(path, index=False)
    assert len(read_selected_pairs(path)) == 1
    path.write_text("TranscriptModule,MetaboliteModule\nr,\n")
    with pytest.raises(ValueError, match="nonempty"):
        read_selected_pairs(path)
    path.write_text("gene,metabolite\ng,m\n")
    with pytest.raises(ValueError, match="requires TranscriptModule"):
        read_selected_pairs(path)


@pytest.mark.parametrize(
    "labels,expected",
    [
        (["1e1", "2.4e1", "4.8e1"], [10, 24, 48]),
        (["12hpi", "24hpi", "48hpi"], [12, 24, 48]),
        (["-1.5", "0", "3.25"], [-1.5, 0, 3.25]),
    ],
)
def test_actual_numeric_coordinate_parser(labels, expected):
    from mate.cross_time import numeric_time_coordinates

    np.testing.assert_allclose(numeric_time_coordinates(labels), expected)


@pytest.mark.parametrize(
    "labels", [["stage1", "stage2"], ["12h", "48min"], ["inf", "2"]]
)
def test_time_parser_rejects_ordinal_or_inconsistent_coordinates(labels):
    from mate.cross_time import numeric_time_coordinates

    with pytest.raises(ValueError):
        numeric_time_coordinates(labels)
