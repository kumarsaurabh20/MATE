
"""Tests for the dual synchronous / lag-aware interactive UMAP HTML viewers."""

import json
import math
import os
import re
import sys

import pandas as pd
import pytest

pytest.importorskip("plotly")

from mate import interactive_umap as iu
from mate.cli import get_args
from mate.interactive_umap import build_interactive_umap_views


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def make_inputs(n_rna=1, n_met=1, members=None):
    """Synthetic MATE tables; n_rna=n_met=3 gives the 6-module example."""
    rna_ids = [f"RNA_{i + 1}" for i in range(n_rna)]
    met_ids = [f"MET_{i + 1}" for i in range(n_met)]
    ids = rna_ids + met_ids

    umap_df = pd.DataFrame(
        {
            "ID": ids,
            "UMAP1": [0.1 * i for i in range(len(ids))],
            "UMAP2": [-0.2 + 0.1 * i for i in range(len(ids))],
            "condition": ["Cf"] * len(ids),
            "modality": ["Transcriptomics"] * n_rna + ["Metabolomics"] * n_met,
            "Pattern": ["UP_UP"] * len(ids),
        }
    )

    def desc(prefix_ids):
        return pd.DataFrame(
            {
                "ID": prefix_ids,
                "condition": ["Cf"] * len(prefix_ids),
                "T1_12": [0.5] * len(prefix_ids),
                "T2_24": [1.2] * len(prefix_ids),
                "T3_48": [1.8] * len(prefix_ids),
                "Pattern": ["UP_UP"] * len(prefix_ids),
                "Peak": [1.8] * len(prefix_ids),
                "AUC": [3.5] * len(prefix_ids),
                "DynamicRange": [1.3] * len(prefix_ids),
                "ResponseTiming": ["Early"] * len(prefix_ids),
            }
        )

    members = members or {}

    rna_clusters = pd.DataFrame(
        {
            "ID": rna_ids,
            "Members": [
                members.get(i, f"Solyc{n:02d}g000010.1")
                for n, i in enumerate(rna_ids)
            ],
        }
    )

    met_clusters = pd.DataFrame(
        {
            "ID": met_ids,
            "Members": [
                members.get(i, f"M{n}T100")
                for n, i in enumerate(met_ids)
            ],
        }
    )

    rows = []
    for r in rna_ids:
        for m in met_ids:
            rows.append(
                {
                    "Condition": "Cf",
                    "TranscriptModule": r,
                    "MetaboliteModule": m,
                    "Similarity_Lag0": 0.62,
                    "BestLagSteps": 1,
                    "BestLagTimeMedian": 12.0,
                    "BestLagSimilarity": 0.94,
                    "BestLagRMSE": 0.12,
                    "SimilarityGain": 0.32,
                    "RelationshipType": "Transcriptomics_leads",
                }
            )

    return dict(
        umap_df=umap_df,
        all_pairs=pd.DataFrame(rows),
        transcript_desc=desc(rna_ids),
        metabolite_desc=desc(met_ids),
        transcript_clusters=rna_clusters,
        metabolite_clusters=met_clusters,
    )


def write_umap(prefix, inputs, name="_joint_umap_coordinates.csv"):
    inputs["umap_df"].to_csv(f"{prefix}{name}", index=False)


def build(prefix, inputs, **kwargs):
    kw = {k: v for k, v in inputs.items() if k != "umap_df"}
    kw.update(kwargs)
    return build_interactive_umap_views(output_prefix=prefix, **kw)


def read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def data_of(html):
    """Extract the embedded DATA payload from a generated viewer."""
    match = re.search(r"const DATA = (.*?);\nconst NODES", html, re.S)
    assert match, "DATA payload not found"
    return json.loads(match.group(1).replace("<\\/", "</"))


# --------------------------------------------------------------------------
# generation
# --------------------------------------------------------------------------
def test_build_interactive_umap_views_creates_both_htmls(tmp_path):
    prefix = str(tmp_path / "MATE")
    inputs = make_inputs(
        members={"RNA_1": "Solyc12g100270.1,Solyc12g100260.1"}
    )
    write_umap(prefix, inputs)

    outputs = build(prefix, inputs, sync_threshold=0.5, lag_threshold=0.6)

    assert outputs["synchronous"] == (
        f"{prefix}_interactive_umap_synchronous.html"
    )
    assert outputs["lag_aware"] == (
        f"{prefix}_interactive_umap_lag_aware.html"
    )

    sync_html = read(outputs["synchronous"])
    lag_html = read(outputs["lag_aware"])

    assert "Solyc12g100270.1" in sync_html
    assert '"mode": "synchronous"' in sync_html
    assert '"mode": "lag_aware"' in lag_html
    assert "0.94" in lag_html


def test_each_view_uses_its_own_metric_and_threshold(tmp_path):
    prefix = str(tmp_path / "MATE")
    inputs = make_inputs()
    write_umap(prefix, inputs)

    outputs = build(
        prefix, inputs, sync_threshold=0.5, lag_threshold=0.6
    )

    sync_html = read(outputs["synchronous"])
    lag_html = read(outputs["lag_aware"])

    assert data_of(sync_html)["default_threshold"] == 0.5
    assert data_of(lag_html)["default_threshold"] == 0.6
    assert "|Lag0Similarity|" in sync_html
    assert "|BestLagSimilarity|" not in sync_html
    assert "|BestLagSimilarity|" in lag_html


@pytest.mark.parametrize(
    "column_name", ["Similarity_Lag0", "Lag0Similarity"]
)
def test_lag0_similarity_column_aliases_are_parsed(
    tmp_path, column_name
):
    prefix = str(tmp_path / "MATE")
    inputs = make_inputs()

    inputs["all_pairs"] = inputs["all_pairs"].rename(
        columns={"Similarity_Lag0": column_name}
    )

    write_umap(prefix, inputs)
    outputs = build(prefix, inputs)
    payload = data_of(read(outputs["synchronous"]))

    assert payload["edges"][0]["lag0"] == pytest.approx(0.62)


def test_sign_convention_is_stated_in_both_views(tmp_path):
    prefix = str(tmp_path / "MATE")
    inputs = make_inputs()
    write_umap(prefix, inputs)

    outputs = build(prefix, inputs)

    for path in outputs.values():
        assert (
            "positive lag = transcriptomics leads metabolomics"
            in read(path)
        )


def test_outputs_are_deterministic(tmp_path):
    prefix = str(tmp_path / "MATE")
    inputs = make_inputs()
    write_umap(prefix, inputs)

    first = {k: read(v) for k, v in build(prefix, inputs).items()}
    second = {k: read(v) for k, v in build(prefix, inputs).items()}

    assert first == second


def test_six_module_example_has_all_nodes_and_edges(tmp_path):
    prefix = str(tmp_path / "falcarindiol")
    inputs = make_inputs(n_rna=3, n_met=3)
    write_umap(prefix, inputs)

    outputs = build(prefix, inputs)

    for path in outputs.values():
        payload = data_of(read(path))
        assert len(payload["nodes"]) == 6
        assert len(payload["edges"]) == 9
        assert payload["time_labels"] == ["12", "24", "48"]
        assert all(
            len(node["trajectory"]) == 3
            for node in payload["nodes"]
        )


def test_condition_suffixed_umap_ids_match_base_edge_ids_and_members(
    tmp_path,
):
    prefix = str(tmp_path / "MATE")
    inputs = make_inputs()

    # Reproduce the actual data format:
    # UMAP IDs contain the condition suffix; edge IDs do not.
    inputs["umap_df"]["ID"] = (
        inputs["umap_df"]["ID"] + "::Cf"
    )

    # The UMAP table itself contains the member lists.
    inputs["umap_df"]["Members"] = [
        "gene_a gene_b",
        "metabolite_a metabolite_b",
    ]

    write_umap(prefix, inputs)
    outputs = build(prefix, inputs)

    sync_html = read(outputs["synchronous"])
    payload = data_of(sync_html)

    rna_node = payload["nodes"][0]
    met_node = payload["nodes"][1]

    assert rna_node["id"] == "RNA_1::Cf"
    assert rna_node["module_id"] == "RNA_1"
    assert rna_node["members"] == ["gene_a", "gene_b"]

    assert met_node["id"] == "MET_1::Cf"
    assert met_node["module_id"] == "MET_1"
    assert met_node["members"] == ["metabolite_a", "metabolite_b"]

    assert payload["edges"][0]["rna"] == "RNA_1"
    assert payload["edges"][0]["met"] == "MET_1"

    # Verify that the generated JavaScript matches edges using base IDs
    # and resolves the partner within the same condition.
    assert (
        "e.rna === node.module_id || e.met === node.module_id"
        in sync_html
    )
    assert (
        "n.module_id === partnerId && n.condition === node.condition"
        in sync_html
    )


@pytest.mark.parametrize("threshold", [0.0, 1.0])
def test_boundary_thresholds_are_accepted(tmp_path, threshold):
    prefix = str(tmp_path / "MATE")
    inputs = make_inputs()
    write_umap(prefix, inputs)

    outputs = build(
        prefix,
        inputs,
        sync_threshold=threshold,
        lag_threshold=threshold,
    )

    assert (
        data_of(read(outputs["synchronous"]))["default_threshold"]
        == threshold
    )


def test_empty_pairs_still_writes_viewers(tmp_path):
    prefix = str(tmp_path / "MATE")
    inputs = make_inputs()
    write_umap(prefix, inputs)

    outputs = build(prefix, inputs, all_pairs=pd.DataFrame())

    assert data_of(read(outputs["lag_aware"]))["edges"] == []


def test_module_without_descriptor_has_empty_trajectory(tmp_path):
    prefix = str(tmp_path / "MATE")
    inputs = make_inputs(n_rna=2, n_met=1)
    write_umap(prefix, inputs)

    inputs["transcript_desc"] = inputs["transcript_desc"].iloc[:1]

    outputs = build(prefix, inputs)
    nodes = {
        n["id"]: n
        for n in data_of(read(outputs["synchronous"]))["nodes"]
    }

    assert nodes["RNA_2"]["trajectory"] == []
    assert nodes["RNA_2"]["pattern"] == "UP_UP"


def test_member_ids_cannot_break_out_of_the_script_tag(tmp_path):
    prefix = str(tmp_path / "MATE")
    inputs = make_inputs(
        members={"RNA_1": "evil</script><b>x"}
    )
    write_umap(prefix, inputs)

    html = read(build(prefix, inputs)["synchronous"])

    assert "evil</script>" not in html

    members = [
        member
        for node in data_of(html)["nodes"]
        for member in node["members"]
    ]

    assert "evil</script><b>x" in members


def test_reads_everything_from_disk_when_only_prefix_is_given(tmp_path):
    prefix = str(tmp_path / "MATE")
    inputs = make_inputs()
    write_umap(prefix, inputs)

    inputs["transcript_desc"].to_csv(
        f"{prefix}_RNA_trajectory_descriptors.csv", index=False
    )
    inputs["metabolite_desc"].to_csv(
        f"{prefix}_MET_trajectory_descriptors.csv", index=False
    )
    inputs["transcript_clusters"].to_csv(
        f"{prefix}_RNA_modules.csv", index=False
    )
    inputs["metabolite_clusters"].to_csv(
        f"{prefix}_MET_modules.csv", index=False
    )
    inputs["all_pairs"].to_csv(
        f"{prefix}_cross_omics_lag_all_pairs.csv", index=False
    )

    outputs = build_interactive_umap_views(output_prefix=prefix)
    payload = data_of(read(outputs["lag_aware"]))

    assert len(payload["edges"]) == 1
    assert payload["nodes"][0]["members"]


# --------------------------------------------------------------------------
# errors and edge cases
# --------------------------------------------------------------------------
def test_missing_umap_file_gives_clear_error(tmp_path):
    with pytest.raises(
        FileNotFoundError, match="UMAP coordinates"
    ):
        build_interactive_umap_views(
            output_prefix=str(tmp_path / "nothing")
        )


def test_explicit_umap_csv_that_does_not_exist(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        build_interactive_umap_views(
            output_prefix=str(tmp_path / "MATE"),
            umap_csv=str(tmp_path / "missing.csv"),
        )


def test_umap_table_without_coordinate_columns(tmp_path):
    prefix = str(tmp_path / "MATE")

    pd.DataFrame(
        {"ID": ["RNA_1"], "foo": [1]}
    ).to_csv(
        f"{prefix}_joint_umap_coordinates.csv", index=False
    )

    with pytest.raises(ValueError, match="missing required"):
        build_interactive_umap_views(output_prefix=prefix)


def test_continuous_grid_embedding_is_never_picked(tmp_path):
    prefix = str(tmp_path / "MATE")
    inputs = make_inputs()

    inputs["umap_df"].to_csv(
        f"{prefix}_continuous_joint_umap_embedding.csv",
        index=False,
    )

    with pytest.raises(FileNotFoundError):
        iu._locate_umap_table(prefix)

    inputs["umap_df"].to_csv(
        f"{prefix}_joint_umap_embedding.csv", index=False
    )

    assert iu._locate_umap_table(prefix).endswith(
        "MATE_joint_umap_embedding.csv"
    )


@pytest.mark.parametrize(
    "bad", [-0.1, 1.5, float("nan"), "abc", None]
)
@pytest.mark.parametrize(
    "which", ["sync_threshold", "lag_threshold"]
)
def test_invalid_thresholds_are_rejected(tmp_path, which, bad):
    prefix = str(tmp_path / "MATE")
    inputs = make_inputs()
    write_umap(prefix, inputs)

    with pytest.raises(ValueError, match=which):
        build(prefix, inputs, **{which: bad})

    assert not os.path.exists(
        f"{prefix}_interactive_umap_synchronous.html"
    )


def test_missing_plotly_raises_clear_import_error(
    tmp_path, monkeypatch
):
    prefix = str(tmp_path / "MATE")
    inputs = make_inputs()
    write_umap(prefix, inputs)

    monkeypatch.setitem(sys.modules, "plotly", None)
    monkeypatch.delitem(
        sys.modules, "plotly.offline", raising=False
    )

    with pytest.raises(
        ImportError,
        match=re.escape('pip install -e ".[interactive]"'),
    ):
        build(prefix, inputs)

    assert not os.path.exists(
        f"{prefix}_interactive_umap_synchronous.html"
    )


def test_nan_member_cell_is_tolerated(tmp_path):
    prefix = str(tmp_path / "MATE")
    inputs = make_inputs()

    inputs["transcript_clusters"].loc[0, "Members"] = math.nan
    write_umap(prefix, inputs)

    nodes = data_of(
        read(build(prefix, inputs)["synchronous"])
    )["nodes"]

    assert nodes[0]["members"] == []


# --------------------------------------------------------------------------
# command-line interfaces
# --------------------------------------------------------------------------
REQUIRED_ARGS = [
    "--transcriptomics_table", "r.csv",
    "--metabolomics_table", "m.csv",
    "--transcriptomics_db", "r.sqlite",
    "--metabolomics_db", "m.sqlite",
    "-m", "meta.csv",
]


def test_main_cli_defaults_and_flags():
    args = get_args(REQUIRED_ARGS)

    assert args.interactive_umap is False
    assert args.umap_sync_threshold == 0.5
    assert args.umap_lag_threshold == 0.5

    args = get_args(
        REQUIRED_ARGS
        + [
            "--interactive_umap",
            "--umap_sync_threshold", "0.7",
            "--umap_lag_threshold", "0.3",
        ]
    )

    assert args.interactive_umap
    assert args.umap_sync_threshold == 0.7
    assert args.umap_lag_threshold == 0.3


@pytest.mark.parametrize(
    "flag", ["--umap_sync_threshold", "--umap_lag_threshold"]
)
@pytest.mark.parametrize(
    "bad", ["7", "-1", "nan", "abc"]
)
def test_main_cli_rejects_bad_thresholds(flag, bad):
    with pytest.raises(SystemExit):
        get_args(REQUIRED_ARGS + [flag, bad])


@pytest.mark.parametrize(
    "sync_flag,lag_flag",
    [
        ("--umap_sync_threshold", "--umap_lag_threshold"),
        ("--sync_threshold", "--lag_threshold"),
    ],
)
def test_standalone_cli_accepts_both_flag_spellings(
    tmp_path, monkeypatch, capsys, sync_flag, lag_flag
):
    prefix = str(tmp_path / "MATE")
    inputs = make_inputs()
    write_umap(prefix, inputs)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "interactive_umap",
            "--prefix", prefix,
            sync_flag, "0.4",
            lag_flag, "0.8",
        ],
    )

    iu._cli()
    out = capsys.readouterr().out

    assert f"{prefix}_interactive_umap_synchronous.html" in out
    assert f"{prefix}_interactive_umap_lag_aware.html" in out

    assert (
        data_of(read(f"{prefix}_interactive_umap_lag_aware.html"))[
            "default_threshold"
        ]
        == 0.8
    )


def test_standalone_cli_reports_errors_without_traceback(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        sys,
        "argv",
        ["interactive_umap", "--prefix", str(tmp_path / "none")],
    )

    with pytest.raises(SystemExit) as exc:
        iu._cli()

    assert "UMAP coordinates" in str(exc.value)
