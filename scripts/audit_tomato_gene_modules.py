#!/usr/bin/env python3
"""Read-only audit of why the falcarindiol genes occupy different RNA modules.

Compare the stored PCC/MR/weight values with current expression correlations and
with two explicit ranking conventions. The replay follows the public upstream
endpoint-concatenation algorithm; it does not establish the version used to build
the historical SQLite database. Alternative weights are diagnostics, not new
clusters, and no input/database/MATE result is modified.

Upstream source:
https://github.com/IntegrativeBioinformaticsLab/meantools/blob/main/mutual_ranks.py
"""

import argparse
from itertools import combinations
from pathlib import Path
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TARGETS = [f"Solyc12g100{x}.1" for x in [240, 250, 260, 270]]


def endpoint_rows(correlations, target):
    left = correlations[correlations.metabolite == target][["gene", "correlation"]]
    right = correlations[correlations.gene == target][["metabolite", "correlation"]]
    left = left.rename(columns={"gene": "Other"})
    right = right.rename(columns={"metabolite": "Other"})
    return pd.concat([left, right]).sort_values("correlation", ascending=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=Path("data_tomato"))
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()
    data, out = args.data_dir, args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    expression = pd.read_csv(data / "fungal_TR_expression_zscaled.csv").set_index("gene")
    metadata = pd.read_csv(data / "new_fungal_pheno.txt")
    samples = metadata["sample"].tolist()
    pcc = expression.loc[TARGETS, samples].T.corr()
    spearman = expression.loc[TARGETS, samples].T.corr(method="spearman")
    placeholders = ",".join("?" for _ in TARGETS)
    query = f"WHERE metabolite IN ({placeholders}) OR gene IN ({placeholders})"
    database = data / "tomato_fungal_coexp.sqlite"
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        correlations = pd.read_sql_query("SELECT * FROM fungal_TR " + query,
                                          connection, params=TARGETS + TARGETS)
        weights = pd.read_sql_query("SELECT * FROM fungal_TR_MR_weights_DR_25 " + query,
                                     connection, params=TARGETS + TARGETS)
        memberships = []
        for dr in [5, 10, 25]:
            modules = pd.read_sql_query(f"SELECT * FROM fungal_TR_clone_DR_{dr}", connection)
            for _, row in modules.iterrows():
                present = [g for g in TARGETS if g in row.Members.split()]
                if present:
                    memberships.append(dict(DecayRate=dr, Cluster=row.Cluster,
                                            Size=row.Size, Targets=";".join(present), Members=row.Members))
    pd.DataFrame(memberships).to_csv(out / "gene_memberships_across_decay_rates.csv", index=False)

    replay_ranks, unique_with_self, unique_without_self = {}, {}, {}
    neighborhood_rows = []
    for target in TARGETS:
        endpoints = endpoint_rows(correlations, target)
        # The public routine assigns sequential positions then overwrites the
        # dictionary entry when an already-seen partner is encountered again.
        replay_ranks[target] = {other: i for i, other in enumerate(endpoints.Other, 1)}
        unique = endpoints.drop_duplicates("Other").copy()
        unique_with_self[target] = dict(zip(unique.Other, range(1, len(unique) + 1)))
        unique = unique[unique.Other != target].copy()
        unique["RankExcludingSelf"] = range(1, len(unique) + 1)
        unique_without_self[target] = unique.set_index("Other").RankExcludingSelf.to_dict()
        incident = weights[(weights.metabolite == target) | (weights.gene == target)].copy()
        incident["Other"] = np.where(incident.metabolite == target, incident.gene, incident.metabolite)
        incident = incident.drop_duplicates("Other")
        for _, row in incident.sort_values("weight", ascending=False).head(15).iterrows():
            neighborhood_rows.append(dict(Target=target, Neighbor=row.Other,
                                           StoredMR=row.MR, DR25Weight=row.weight,
                                           UniquePartnerRank=unique_without_self[target].get(row.Other)))
    pd.DataFrame(neighborhood_rows).to_csv(out / "target_gene_top_neighbors.csv", index=False)

    rows = []
    weight_matrix = pd.DataFrame(0., index=TARGETS, columns=TARGETS)
    for a, b in combinations(TARGETS, 2):
        stored = weights[((weights.metabolite == a) & (weights.gene == b))
                         | ((weights.metabolite == b) & (weights.gene == a))].iloc[0]
        corr = correlations[(correlations.metabolite == a) & (correlations.gene == b)].iloc[0]
        replay = np.sqrt(replay_ranks[a][b] * replay_ranks[b][a])
        deduplicated = np.sqrt(unique_with_self[a][b] * unique_with_self[b][a])
        no_self = np.sqrt(unique_without_self[a][b] * unique_without_self[b][a])
        assert np.isclose(corr.correlation, pcc.loc[a, b], atol=1e-12, rtol=0)
        assert np.isclose(stored.MR, replay, atol=1e-10, rtol=0)
        assert np.isclose(stored.MR, 2 * deduplicated, atol=1e-10, rtol=0)
        assert np.isclose(stored.weight, np.exp(-(stored.MR - 1) / 25), atol=1e-12, rtol=0)
        rows.append(dict(GeneA=a, GeneB=b, Pearson=pcc.loc[a, b], Spearman=spearman.loc[a, b],
                         StoredMR=stored.MR, ReplayedEndpointMR=replay, StoredDR25Weight=stored.weight,
                         UniquePartnerRank_A_to_B=unique_without_self[a][b],
                         UniquePartnerRank_B_to_A=unique_without_self[b][a],
                         UniquePartnerMR_IncludingSelf=deduplicated,
                         StoredToUniqueMRRatio=stored.MR / deduplicated,
                         UniquePartnerMR_ExcludingSelf=no_self,
                         DiagnosticDR25Weight_ExcludingSelf=np.exp(-(no_self - 1) / 25)))
        weight_matrix.loc[a, b] = weight_matrix.loc[b, a] = stored.weight
    audit = pd.DataFrame(rows)
    audit.to_csv(out / "gene_pair_network_audit.csv", index=False)
    condition_rows = []
    for condition in metadata.condition.unique():
        subset = metadata.loc[metadata.condition == condition, "sample"]
        corr = expression.loc[TARGETS, subset].T.corr()
        for a, b in combinations(TARGETS, 2):
            condition_rows.append(dict(Condition=condition, N=len(subset), GeneA=a, GeneB=b,
                                       Pearson=corr.loc[a, b]))
    pd.DataFrame(condition_rows).to_csv(out / "gene_pair_correlations_by_condition.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    labels = ["240", "250", "260", "270"]
    for ax, values, title in zip(axes, [pcc, weight_matrix],
                                  ["Pearson correlation: same 30 samples", "Stored graph weights: DR25"]):
        image = ax.imshow(values.to_numpy(), vmin=0, vmax=1, cmap="Blues")
        ax.set(xticks=range(4), yticks=range(4), xticklabels=labels, yticklabels=labels, title=title)
        for i in range(4):
            for j in range(4):
                value = values.iloc[i, j]
                label = "—" if ax is axes[1] and i == j else f"{value:.3f}"
                ax.text(j, i, label, ha="center", va="center", color="white" if value > .6 else "black")
    fig.suptitle("Coexpression persists; mutual-rank weighting weakens the links to 270")
    fig.subplots_adjust(top=.82, bottom=.12, left=.07, right=.86, wspace=.35)
    color_axis = fig.add_axes([.90, .20, .015, .58])
    fig.colorbar(image, cax=color_axis)
    fig.savefig(out / "gene_correlations_vs_graph_weights.png", dpi=180)
    plt.close(fig)
    print(audit[["GeneA", "GeneB", "Pearson", "StoredMR", "StoredDR25Weight", "StoredToUniqueMRRatio"]].to_string(index=False))
    print(f"Verified all six stored PCCs, MRs, and DR25 weights; wrote audit to {out}.")


if __name__ == "__main__":
    main()
