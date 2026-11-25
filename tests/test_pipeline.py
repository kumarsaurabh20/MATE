"""Regression checks against results captured before the module refactor."""

import io
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from mate.cli import get_args
from mate.pipeline import main


@pytest.mark.parametrize("scenario, output_dir", [
    ("reference", None),
    ("continuous", None),
    ("pseudotime", None),
    ("continuous", "nested output/run"),
])
@pytest.mark.parametrize("full_output", [False, True])
def test_pipeline_matches_original(scenario, output_dir, full_output, input_factory, tmp_path, monkeypatch):
    # Captured historical outputs used variance standardization. Keep that
    # reproducibility check explicit while the CLI now defaults to means.
    args = input_factory(scenario) + ["--trajectory_metric", "effect_size",
        "--lag_search", "exhaustive", "--lag_direction", "both"]
    if full_output:
        args.append("--full_output")
    else:
        args.remove("--granger")
        args[args.index("--embedding_method") + 1] = "pca"
    if output_dir is not None:
        # Relative inputs must still resolve from the invocation directory.
        for flag in ["--transcriptomics_table", "--metabolomics_table",
                     "--transcriptomics_db", "--metabolomics_db", "--metadata"]:
            index = args.index(flag) + 1
            args[index] = str(Path(args[index]).relative_to(tmp_path))
        args.extend(["--output_dir", output_dir])
    destination = tmp_path / output_dir if output_dir is not None else tmp_path
    monkeypatch.chdir(tmp_path)
    main(get_args(args))
    assert Path.cwd() == tmp_path

    expected_path = Path(__file__).parent / "data" / f"{scenario}.json"
    expected = json.loads(expected_path.read_text())
    generated = [path for path in tmp_path.rglob("*")
                 if path.is_file() and tmp_path / "inputs" not in path.parents]
    assert all(destination in path.parents for path in generated)
    actual_files = sorted(path.name for path in generated if path.parent == destination)
    if full_output:
        extra_files = [] if scenario == "reference" else [
            "result_continuous_lag_candidates.csv",
            "result_continuous_lag_supported_pairs.csv",
        ]
        assert actual_files == sorted(expected["files"] + extra_files)
        assert list(destination.glob("result_lag_pair_plots/*.png"))
        if scenario != "reference":
            supported = pd.read_csv(destination / "result_continuous_lag_supported_pairs.csv")
            assert set(supported.LagSupportStatus) <= {"Supported_lag_candidate"}
            # Four-position fixtures cannot retain four observed positions per
            # layer at any nonzero shift. No supported diagnostic is fabricated.
            assert supported.empty
            assert not list(destination.glob("result_continuous_lag_pair_plots/*.png"))
            audit = pd.read_csv(destination / "result_continuous_lag_candidates.csv")
            assert not audit.empty
            assert not audit.Eligible.any()
    else:
        core_files = {
            "result_cross_omics_lag_all_pairs.csv",
            "result_RNA_trajectory_descriptors.csv",
            "result_MET_trajectory_descriptors.csv",
        }
        embedding_prefix = "result"
        if scenario == "reference":
            core_files.update({"result_joint_pca_embedding.csv", "result_joint_pca_embedding.png"})
        else:
            embedding_prefix = "result_continuous"
            core_files.add("result_continuous_lag_all_pairs.csv")
        core_files.update({f"{embedding_prefix}_joint_pca_embedding.csv", f"{embedding_prefix}_joint_pca_embedding.png"})
        assert actual_files == sorted(core_files)
        assert all(path.parent == destination for path in generated)
        assert not list(destination.glob("result*lag_pair_plots"))
    for filename, original_csv in expected["tables"].items():
        if filename not in actual_files:
            continue
        actual = pd.read_csv(destination / filename)
        original = pd.read_csv(io.StringIO(original_csv))
        if "cross_omics_lag_" in filename:
            # Historical nonzero discrete scores intentionally changed: aligned
            # overlaps are now centered and need three measured positions.
            # Baseline scores and every unaffected descriptor remain regression
            # checked; synthetic tests cover the corrected lag selection.
            if filename.endswith("all_pairs.csv"):
                paired=actual.merge(original,on=["TranscriptState","MetaboliteState"],suffixes=("_new","_old"))
                assert len(paired)==len(original)
                for col in ["Similarity_Lag0","RMSE_Lag0"]:
                    import numpy as np
                    np.testing.assert_allclose(paired[col+"_new"],paired[col+"_old"],rtol=1e-9,atol=1e-11)
                assert (actual.loc[actual.BestLagSimilarity.notna(),"NAlignedTimepoints"]>=3).all()
            continue
        # Historical raw results retain their meaning and numerical values.
        pd.testing.assert_frame_equal(actual[original.columns], original, rtol=1e-9, atol=1e-11)
    if full_output:
        status = (destination / "result_granger_status.txt").read_text()
        assert "only 4 REAL measured time points" in status
    for path in tmp_path.rglob("*.png"):
        assert path.stat().st_size > 1000


@pytest.mark.parametrize("command", [["-m", "mate"], ["MATE_v0_1.py"]])
def test_cli_help(command):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, *command, "--help"], cwd=root, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert "MATE v0.1:" in result.stdout
    assert "--trajectory_mode {reference,pseudotime}" in result.stdout
    assert "--continuous_trajectory" in result.stdout
    assert "--output_dir" in result.stdout
    assert "--full_output" in result.stdout
    assert "--lag_search" in result.stdout
    assert "--synchronous_similarity_threshold" in result.stdout


def test_invalid_search_threshold_stops_before_creating_outputs(input_factory, tmp_path):
    options = get_args(input_factory("reference") + ["--synchronous_similarity_threshold", "0"])
    options.output_dir = str(tmp_path / "not_created")
    with pytest.raises(ValueError, match="synchronous_similarity_threshold"):
        main(options)
    assert not Path(options.output_dir).exists()


def test_reference_mode_requires_reference(input_factory, tmp_path, monkeypatch):
    options = get_args(input_factory("reference"))
    options.reference_condition = ""
    options.granger = False
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="reference_condition is required"):
        main(options)


@pytest.mark.parametrize("method", ["pca", "tsne", "umap", "none"])
@pytest.mark.parametrize("scenario", ["reference", "continuous", "pseudotime"])
def test_minimal_saves_only_selected_embedding(method, scenario, input_factory, tmp_path, monkeypatch):
    args = input_factory(scenario)
    args.remove("--granger")
    if "--continuous_embedding" in args:
        args.remove("--continuous_embedding")
    args[args.index("--embedding_method") + 1] = method
    if method == "umap":
        # Exercise the UMAP export path without requiring the optional library.
        from types import SimpleNamespace

        class SmallUMAP:
            def __init__(self, **kwargs):
                pass

            def fit_transform(self, values):
                return values[:, :2]

        monkeypatch.setattr("mate.embeddings.umap", SimpleNamespace(UMAP=SmallUMAP))
    monkeypatch.chdir(tmp_path)
    main(get_args(args))
    selected = "pca" if method == "none" else method
    expected_files = [
        "result_cross_omics_lag_all_pairs.csv",
        "result_RNA_trajectory_descriptors.csv",
        "result_MET_trajectory_descriptors.csv",
        f"result_joint_{selected}_embedding.csv",
        f"result_joint_{selected}_embedding.png",
    ]
    if scenario != "reference":
        expected_files.append("result_continuous_lag_all_pairs.csv")
    assert sorted(path.name for path in tmp_path.glob("result*.*")) == sorted(expected_files)
    embedding = pd.read_csv(tmp_path / f"result_joint_{selected}_embedding.csv")
    assert set(embedding.EmbeddingMethod) == {selected}
    assert len(embedding) == 6


@pytest.mark.parametrize("extra, message", [
    (["--embedding_method", "both"], "requires one --embedding_method"),
    (["--granger"], "--granger requires --full_output"),
    (["--continuous_embedding"], "--continuous_embedding requires"),
])
def test_minimal_rejects_incompatible_options(extra, message, input_factory, tmp_path, monkeypatch):
    args = input_factory("reference")
    args.remove("--granger")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match=message):
        main(get_args(args + extra))


def test_supported_ranking_audit_and_plots_agree(input_factory, tmp_path, monkeypatch):
    args = input_factory("continuous") + [
        "--full_output", "--continuous_min_observed_support", "3",
        "--continuous_min_similarity_gain", "0.001",
    ]
    monkeypatch.chdir(tmp_path)
    main(get_args(args))
    all_pairs = pd.read_csv(tmp_path / "result_continuous_lag_all_pairs.csv")
    supported = pd.read_csv(tmp_path / "result_continuous_lag_supported_pairs.csv")
    audit = pd.read_csv(tmp_path / "result_continuous_lag_candidates.csv")
    assert not supported.empty
    assert (supported.OverlapFraction >= .7).all()
    assert (supported.ObservedTimepointSupport >= 3).all()
    assert (supported.SupportedContinuousSimilarityGain >= .001).all()
    assert (supported.BestLagSupported != 0).all()
    assert len(list(tmp_path.glob("result_continuous_lag_pair_plots/*.png"))) == 1
    selected = audit[audit.IsSupportedBest]
    assert selected.Eligible.all()
    primary = all_pairs[all_pairs.BestLagSupported.notna()]
    assert len(selected) == len(primary)
    merged = primary.merge(selected, on=["TranscriptState", "MetaboliteState"])
    assert (merged.BestLagSupported == merged.Lag).all()
    assert (merged.SupportedContinuousSimilarity - merged.Similarity).abs().max() < 1e-12
    assert set(audit[audit.Lag == 0].ExclusionReason.str.contains("zero_lag_baseline")) == {True}
