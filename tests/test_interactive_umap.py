import json
import re

import numpy as np
import pandas as pd
import pytest

from mate.interactive_umap import build_payload, partners_from_lag_pairs, render_html, write_interactive_umap


def _tables(tmp_path, prefix="T"):
    rng = np.random.default_rng(0)
    rna = [f"RNA::M{i}::treated" for i in range(4)]
    met = [f"MET::C{i}::treated" for i in range(4)]
    desc = lambda ids: pd.DataFrame({
        "StateID": ids, "Condition": "treated", "Pattern": "UP-DOWN", "OverallTrend": "UP",
        "T1_12": rng.normal(size=4), "T2_24": rng.normal(size=4), "T3_48": rng.normal(size=4),
        "Delta_T1_to_T2": rng.normal(size=4), "TreatmentMean_T1_12": rng.normal(size=4)})
    desc(rna).to_csv(tmp_path / f"{prefix}_RNA_trajectory_descriptors.csv", index=False)
    desc(met).to_csv(tmp_path / f"{prefix}_MET_trajectory_descriptors.csv", index=False)
    pd.DataFrame({
        "StateID": rna + met, "Modality": ["Transcriptomics"] * 4 + ["Metabolomics"] * 4,
        "UMAP1": rng.normal(size=8), "UMAP2": rng.normal(size=8)}
    ).to_csv(tmp_path / f"{prefix}_joint_umap_embedding.csv", index=False)
    pd.DataFrame({
        "TranscriptState": [rna[0], rna[0], rna[1]], "MetaboliteState": [met[0], met[1], met[1]],
        "BestLagSteps": [1, -1, 0], "BestLagSimilarity": [0.95, 0.80, 0.90],
        "SimilarityGain": [0.2, 0.1, 0.0],
        "RelationshipType": ["Transcriptomics_leads", "Metabolomics_leads", "Synchronous"]}
    ).to_csv(tmp_path / f"{prefix}_cross_omics_lag_all_pairs.csv", index=False)
    return rna, met


def test_partners_follow_mate_sign_convention_and_are_ranked(tmp_path):
    rna, met = _tables(tmp_path)
    partners, unit = partners_from_lag_pairs(pd.read_csv(tmp_path / "T_cross_omics_lag_all_pairs.csv"))
    assert unit == "steps"
    assert [p["id"] for p in partners[rna[0]]] == [met[0], met[1]]  # best similarity first
    assert partners[rna[0]][0]["lag"] == 1 and partners[met[0]][0]["id"] == rna[0]


def test_payload_only_uses_observed_time_columns(tmp_path):
    rna, met = _tables(tmp_path)
    embedding = pd.read_csv(tmp_path / "T_joint_umap_embedding.csv")
    descriptors = [pd.read_csv(tmp_path / f"T_{t}_trajectory_descriptors.csv") for t in ("RNA", "MET")]
    payload = build_payload(embedding, descriptors, None)
    assert payload["traj"][rna[0]]["labels"] == ["12", "24", "48"]
    assert len(payload["points"]) == 8


def test_write_html_is_self_contained_and_valid(tmp_path):
    rna, _ = _tables(tmp_path)
    out = write_interactive_umap("T", directory=str(tmp_path), include_plotlyjs="cdn")
    html = out.read_text()
    assert out.name == "T_interactive_umap.html" and rna[0] in html
    data = re.search(r"const D = (.*?);\nconst MODCOL", html, re.S).group(1)
    assert len(json.loads(data)["points"]) == 8


def test_missing_embedding_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        write_interactive_umap("nothing", directory=str(tmp_path))
