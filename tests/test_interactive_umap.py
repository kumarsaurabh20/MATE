"""Unit tests for dual synchronous and lag-aware interactive UMAP HTML generation."""

import os
import pandas as pd
import pytest

pytest.importorskip("plotly")

from mate.interactive_umap import build_interactive_umap_views


def test_build_interactive_umap_views_creates_both_htmls(tmp_path):
    prefix = str(tmp_path / "MATE")

    umap_df = pd.DataFrame(
        {
            "ID": ["RNA_1", "MET_1"],
            "UMAP1": [0.1, 0.4],
            "UMAP2": [-0.2, 0.5],
            "condition": ["Cf", "Cf"],
            "modality": ["Transcriptomics", "Metabolomics"],
            "Pattern": ["UP_UP", "FLAT_UP"],
        }
    )
    umap_df.to_csv(f"{prefix}_joint_umap_coordinates.csv", index=False)

    rna_desc = pd.DataFrame(
        {
            "ID": ["RNA_1"],
            "condition": ["Cf"],
            "T1_12": [0.5],
            "T2_24": [1.2],
            "T3_48": [1.8],
            "Pattern": ["UP_UP"],
            "Peak": [1.8],
            "AUC": [3.5],
            "DynamicRange": [1.3],
            "ResponseTiming": ["Early"],
        }
    )
    met_desc = pd.DataFrame(
        {
            "ID": ["MET_1"],
            "condition": ["Cf"],
            "T1_12": [0.1],
            "T2_24": [0.6],
            "T3_48": [1.5],
            "Pattern": ["FLAT_UP"],
            "Peak": [1.5],
            "AUC": [2.2],
            "DynamicRange": [1.4],
            "ResponseTiming": ["Late"],
        }
    )
    rna_clusters = pd.DataFrame({"ID": ["RNA_1"], "Members": ["Solyc12g100270.1,Solyc12g100260.1"]})
    met_clusters = pd.DataFrame({"ID": ["MET_1"], "Members": ["M284T1010,M300T887"]})
    pairs = pd.DataFrame(
        {
            "Condition": ["Cf"],
            "TranscriptModule": ["RNA_1"],
            "MetaboliteModule": ["MET_1"],
            "Lag0Similarity": [0.62],
            "BestLagSteps": [1],
            "BestLagTimeMedian": [12.0],
            "BestLagSimilarity": [0.94],
            "BestLagRMSE": [0.12],
            "SimilarityGain": [0.32],
            "RelationshipType": ["Transcriptomics_leads"],
        }
    )

    outputs = build_interactive_umap_views(
        output_prefix=prefix,
        all_pairs=pairs,
        transcript_desc=rna_desc,
        metabolite_desc=met_desc,
        transcript_clusters=rna_clusters,
        metabolite_clusters=met_clusters,
        sync_threshold=0.5,
        lag_threshold=0.6,
    )

    assert os.path.isfile(outputs["synchronous"])
    assert os.path.isfile(outputs["lag_aware"])

    sync_html = open(outputs["synchronous"], encoding="utf-8").read()
    lag_html = open(outputs["lag_aware"], encoding="utf-8").read()

    assert "Solyc12g100270.1" in sync_html
    assert '"mode": "synchronous"' in sync_html
    assert '"mode": "lag_aware"' in lag_html
    assert "0.94" in lag_html