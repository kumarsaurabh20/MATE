"""Mean trajectory timing must not be altered by replicate variance by default."""

import numpy as np
import pandas as pd
import pytest

from mate.cli import get_args
from mate.lag import cross_omics_lag_analysis
from mate.pipeline import main
from mate.trajectories import calculate_trajectory_descriptors


def reference_groups(means, standard_deviations):
    """Independent two-replicate groups with fixed means and controlled SD."""
    records, fingerprint = [], {"ID": "module"}
    for time, mean, sd in zip([12, 24, 48], means, standard_deviations):
        for condition, center in [("Mock", 0.), ("Treatment", mean)]:
            for replicate, sign in [(1, -1), (2, 1)]:
                sample = f"{condition}_{time}_{replicate}"
                records.append(dict(sample=sample, condition=condition, time=time))
                fingerprint[sample] = center + sign * sd / np.sqrt(2)
    return pd.DataFrame([fingerprint]), pd.DataFrame(records)


def test_default_reference_response_tracks_means_despite_changing_variance():
    # Falcarindiol-like contrasts: increasing mean abundance, but an initially
    # tiny SD makes the standardized effect much larger at the first time.
    expected = np.array([.215, .798, 3.256])
    values = []
    for sds in [[.04, .04, .04], [.02, .2, .75]]:
        fp, metadata = reference_groups(expected, sds)
        result = calculate_trajectory_descriptors(fp, metadata, reference_condition="Mock")
        assert result.loc[0, "TrajectoryMetric"] == "delta"
        assert result.loc[0, "Pattern"] == "UP-UP"
        np.testing.assert_allclose(result[["T1_12", "T2_24", "T3_48"]].values[0], expected)
        values.append(result)
    np.testing.assert_allclose(values[0][["T1_12", "T2_24", "T3_48"]],
                               values[1][["T1_12", "T2_24", "T3_48"]])
    standardized = calculate_trajectory_descriptors(
        fp, metadata, reference_condition="Mock", trajectory_metric="effect_size"
    )
    assert standardized.loc[0, "Pattern"] == "DOWN-FLAT"
    np.testing.assert_allclose(standardized[["T1_12", "T2_24", "T3_48"]].values[0], expected / [.02, .2, .75])


def test_replicate_variability_is_an_explicit_opt_in(input_factory):
    args = input_factory("reference")
    assert get_args(args).trajectory_metric == "delta"
    expected = vars(get_args(args + ["--trajectory_metric", "effect_size"]))
    for flag in ["--replicate_variability", "--replicate-variability"]:
        assert vars(get_args(args + [flag])) == expected
    with pytest.raises(SystemExit):
        get_args(args + ["--trajectory_metric", "delta", "--replicate_variability"])


def test_default_mean_metric_reaches_continuous_embedding_and_lags(input_factory, tmp_path, monkeypatch):
    args = input_factory("continuous")
    args.remove("--granger")
    monkeypatch.chdir(tmp_path)
    for folder, extra in [("default", []), ("explicit", ["--trajectory_metric", "delta"])]:
        main(get_args(args + extra + ["--output_dir", folder]))
        for mod in ["RNA", "MET"]:
            desc = pd.read_csv(tmp_path / folder / f"result_{mod}_trajectory_descriptors.csv")
            assert set(desc.TrajectoryMetric) == {"delta"}
            for time in ["T1_12", "T2_24", "T3_36", "T4_48"]:
                np.testing.assert_allclose(desc[time], desc[f"RawResponse_{time}"])
        for suffix in ["cross_omics_lag_all_pairs", "continuous_lag_all_pairs"]:
            lag = pd.read_csv(tmp_path / folder / f"result_{suffix}.csv")
            assert set(lag.TranscriptTrajectoryMetric) == {"delta"}
            assert set(lag.MetaboliteTrajectoryMetric) == {"delta"}
        embedding = pd.read_csv(tmp_path / folder / "result_continuous_joint_pca_embedding.csv")
        assert set(embedding.TrajectoryMetric) == {"delta"}
    for default in (tmp_path / "default").glob("*.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(default), pd.read_csv(tmp_path / "explicit" / default.name))


def test_lag_search_does_not_require_matching_transition_labels(tmp_path):
    def descriptor(identifier, values, pattern):
        return pd.DataFrame([dict(ID=identifier, StateID=identifier+"::Treatment",
            Condition="Treatment", TrajectoryMetric="delta", Pattern=pattern,
            **{f"T{i+1}_{i}": value for i, value in enumerate(values)})])
    rna = descriptor("RNA", [0., 1., 3., 1., 0., 0.], "UP-UP-DOWN-DOWN-FLAT")
    met = descriptor("MET", [0., 0., 1., 3., 1., 0.], "FLAT-UP-UP-DOWN-DOWN")
    all_pairs, _ = cross_omics_lag_analysis(
        rna, met, str(tmp_path / "lag"), max_lag_steps=1, save_top_pairs=False
    )
    assert len(all_pairs) == 1
    pair = all_pairs.iloc[0]
    assert pair.TranscriptPattern != pair.MetabolitePattern
    assert pair.BestLagSteps == 1
    assert pair.BestLagSimilarity == pytest.approx(1.)
    assert pair.BestLagSimilarity > pair.Similarity_Lag0
