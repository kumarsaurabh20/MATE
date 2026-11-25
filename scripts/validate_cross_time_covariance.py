"""Validate a fresh MATE run against the unchanged matched-Mk1 standalone audit.

Run after MATE with --cross_time_covariance and the matched-Mk1 inputs.
Checks both complete 385 x 45 best-score/rank matrices, all six observed
coordinate matrices, all annotated pathway memberships, projection diagnostics,
and historical input checksums. No modules or old results are written.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def validate(results_prefix, standalone_dir, output_dir):
    prefix = str(results_prefix)
    standalone_dir, output_dir = Path(standalone_dir), Path(output_dir)
    repo = Path(__file__).resolve().parents[1]
    with np.load(standalone_dir / "rank_matrices.npz") as z:
        ids = pd.MultiIndex.from_product(
            [z["RNA_IDs"], z["MET_IDs"]], names=["TranscriptModule", "MetaboliteModule"]
        )
        methods = {}
        max_error = {}
        for method, name in [
            ("covariance", "CrossTimeCovariance"),
            ("pearson", "CrossTimePearson"),
        ]:
            f = pd.read_csv(
                prefix + f"_cross_time_observed_{method}_pairs.csv"
            ).set_index(ids.names)
            assert f.index.is_unique and len(f) == len(ids)
            f = f.reindex(ids)
            cols = [
                "Score",
                "GlobalRank",
                "GlobalRankWorstTie",
                "METRankForRNA",
                "RNARankForMET",
                "MutualRank",
                "MutualRankGlobal",
            ]
            for col in cols:
                expected = z[name + ("_score" if col == "Score" else "_" + col)].ravel()
                np.testing.assert_allclose(f[col], expected, atol=1e-11, rtol=1e-10)
            assert f.NMatchedContexts.eq(3).all()
            methods[method] = f
            max_error[method] = float(
                np.max(np.abs(f.Score.to_numpy() - z[name + "_score"].ravel()))
            )
        cells = pd.read_csv(prefix + "_cross_time_observed_all_pairs.csv")
        assert len(cells) == 6 * len(ids)
        for n, (rt, mt) in enumerate(z["ObservedTimeCellsHours"]):
            f = (
                cells.loc[(cells.RNATime == rt) & (cells.METTime == mt)]
                .set_index(ids.names)
                .reindex(ids)
            )
            for column, key in [
                ("Covariance", "ObservedCovariance"),
                ("Pearson", "ObservedPearson"),
            ]:
                np.testing.assert_allclose(
                    f[column], z[key][n].ravel(), atol=1e-11, rtol=1e-10
                )
    annotations = pd.read_csv(standalone_dir / "reference_membership_annotations.csv")
    refs = []
    for method, frame in methods.items():
        refs.append(
            annotations.merge(
                frame.reset_index(), on=list(ids.names), validate="many_to_one"
            ).assign(Method=method)
        )
    refs = pd.concat(refs, ignore_index=True)
    assert len(refs) == 2 * len(annotations)
    feature_summary_path = Path(prefix + "_cross_time_feature_summary.csv")
    if feature_summary_path.exists():
        feature_summary = pd.read_csv(feature_summary_path)
        assert feature_summary.ReconstructionVerified.all()
        feature_error = float(
            feature_summary.CovarianceReconstructionResidual.abs().max()
        )
    else:
        feature_error = None
    # Compare mean-response descriptors to the historical run numerically.
    for layer in ["RNA", "MET"]:
        actual = pd.read_csv(prefix + f"_{layer}_trajectory_descriptors.csv")
        original = pd.read_csv(
            repo
            / f"data_tomato/lag_audit_2026-11-25/revised_Mk1_run/Mk1_mean_linear_{layer}_trajectory_descriptors.csv"
        )
        actual = actual.set_index(["ID", "Condition"]).reindex(
            pd.MultiIndex.from_frame(original[["ID", "Condition"]])
        )
        cols = [c for c in original if c.startswith(("T1_", "T2_", "T3_"))]
        np.testing.assert_allclose(actual[cols], original[cols], atol=1e-11, rtol=1e-10)
    manifest = json.loads((standalone_dir / "extension_manifest.json").read_text())
    protected = {}
    for section in ["CoreAndOriginalInputHashes", "AdditionalInputHashes"]:
        for name, expected in manifest[section].items():
            if not name.startswith("data_tomato/"):
                continue
            path = repo / name
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            assert digest.hexdigest() == expected, f"Historical input changed: {name}"
            protected[name] = expected
    report = {
        "Status": "passed",
        "RNAModules": 385,
        "METModules": 45,
        "MatchedContexts": 3,
        "ObservedTimeCombinations": 6,
        "CompleteMatrixRows": len(cells),
        "MethodsCompared": ["covariance", "pearson"],
        "ScoreAndSixRankColumnsMatchForAllPairs": True,
        "MaximumScoreDifferenceFromStandalone": max_error,
        "ReferenceMembershipRowsPerMethod": len(annotations),
        "UniqueReferenceModulePairs": len(
            annotations[list(ids.names)].drop_duplicates()
        ),
        "FeatureContributionMaxReconstructionError": feature_error,
        "MeanTrajectoryParity": True,
        "ProtectedHistoricalInputs": protected,
        "Interpretation": "Observed coordinate selection across three elicitors; not an identified biochemical delay or a probability.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    refs.to_csv(output_dir / "reference_recovery.csv", index=False)
    (output_dir / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "ProtectedHistoricalInputs"},
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results_prefix", required=True)
    parser.add_argument(
        "--standalone_dir",
        default="data_tomato/temporal_method_comparison_2026-11-25/reciprocal_validation",
    )
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    validate(args.results_prefix, args.standalone_dir, args.output_dir)
