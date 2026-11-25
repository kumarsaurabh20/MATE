#!/usr/bin/env python3
"""Inspect pathway features and existing tomato MATE results without rerunning MATE.

The author table is the public metabolite_induction_analysis_with_rtmed_mzmed.csv
from https://github.com/sattely-lab/falcarindiol_pathway_metabolomics .
Feature identity is transferred only for exact feature IDs. Integer m/z labels
alone do not identify compounds. The original inputs/results are never changed.
"""

import argparse
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


GENES = [f"Solyc12g100{x}" for x in [240, 250, 260, 270]]
IONS = [
    ("Falcarindiol", "[M+Na]+", 283.1659, 33.879),
    ("Falcarindiol", "[M-H2O+H]+", 243.1738, 33.879),
    ("Falcarindiol", "[M-2H2O+H]+", 225.1635, 33.879),
    ("Crepenynic acid", "[M+H]+", 279.2309, 38.8),
    ("Crepenynic acid", "[M-H2O+H]+", 261.2205, 38.8),
    ("Octadecene-diynoic acid", "[M+H]+", 275.2005, 37.5),
    ("Octadecene-diynoic acid", "[M+Na]+", 297.1825, 37.5),
    ("Octadecadiene-diynoic acid", "[M+H]+", 273.1861, 36.9),
]
TIMES = [12, 24, 48]
TIME_COLS = [f"T{i+1}_{t}" for i, t in enumerate(TIMES)]
FEATURE = "M225T2033"  # Explicitly annotated as falcarindiol in the authors' notebook.
AUTHOR_URL = "https://github.com/sattely-lab/falcarindiol_pathway_metabolomics"


def members(value):
    return re.findall(r"[^\s,;\[\]{}'\"]+", str(value))


def author_column(sample):
    prefix, hour, replicate = sample.split("_")
    time = {"12h": "12hpi", "24h": "1dpi", "48h": "2dpi"}[hour]
    condition = {"Cf": "Cf", "Ct": "Chitin", "Mz": "Mz"}.get(prefix)
    return f"{time}_{condition}_{replicate}" if condition else None


def shape(values):
    values = np.asarray(values, float)
    sd = values.std()
    return (values - values.mean()) / sd if sd > 0 else values * 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=Path("data_tomato"))
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--author_table", type=Path, required=True)
    args = parser.parse_args()
    data, out = args.data_dir, args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(data / "new_fungal_pheno.txt")
    rna = pd.read_csv(data / "results/MATE_RNA_trajectory_descriptors.csv")
    met = pd.read_csv(data / "results/MATE_MET_trajectory_descriptors.csv")
    genes = pd.read_csv(data / "fungal_TR_expression_zscaled.csv").set_index("gene")
    metabolites = pd.read_csv(data / "fungal_MS_abundance_zscaled.csv").set_index("metabolite")
    author = pd.read_csv(args.author_table, index_col=0)
    assert author.index.is_unique and metabolites.index.is_unique
    selected = rna[rna.Members.apply(lambda s: any(
        g in {re.sub(r"\.\d+$", "", m) for m in members(s)} for g in GENES
    ))].copy()
    selected["TargetGenes"] = selected.Members.apply(lambda s: ";".join(
        g for g in GENES if g in {re.sub(r"\.\d+$", "", m) for m in members(s)}
    ))
    selected.to_csv(out / "gene_module_membership.csv", index=False)
    met_unique = met.drop_duplicates("ID")
    module_map = {}
    for _, row in met_unique.iterrows():
        for feature in members(row.Members):
            module_map.setdefault(feature, []).append(row.ID)

    features = pd.DataFrame({"Feature": metabolites.index})
    parsed = features.Feature.str.extract(r"^M([\d.]+)[TR]([\d.]+)(?:_.*)?$")
    assert parsed.notna().all().all(), "Unrecognized feature IDs; review RT units before analysis."
    features["NominalMz"] = parsed[0].astype(float)
    features["EncodedRTSeconds"] = parsed[1].astype(float)
    features["RTMinutesFromID"] = features.EncodedRTSeconds / 60
    features["AuthorExactMz"] = features.Feature.map(author.mzmed)
    features["AuthorRTMinutes"] = features.Feature.map(author.rtmed) / 60
    features["MetaboliteModules"] = features.Feature.apply(lambda f: ";".join(module_map.get(f, [])))
    features["AuthorNotebookFalcarindiolAnnotation"] = features.Feature.eq(FEATURE)
    region = features[features.RTMinutesFromID.between(32, 35)].copy()
    region.to_csv(out / "features_RT32_to_35min.csv", index=False)

    searches = []
    for compound, ion, mass, rt in IONS:
        candidates = features[(features.NominalMz - mass).abs() <= .5]
        base = dict(Compound=compound, Ion=ion, TargetMz=mass,
                    TargetRTMinutes=rt, RTWindowMinutes=1.0, NominalMzWindow=0.5)
        if candidates.empty:
            searches.append({**base, "Feature": "", "Assessment": "No nominal-mass feature in input"})
        for _, row in candidates.iterrows():
            observed_rt = row.AuthorRTMinutes if pd.notna(row.AuthorRTMinutes) else row.RTMinutesFromID
            rt_match = abs(observed_rt - rt) <= 1
            ppm = ((row.AuthorExactMz - mass) / mass * 1e6
                   if pd.notna(row.AuthorExactMz) else np.nan)
            if not rt_match:
                assessment = "RT mismatch; do not assign this compound"
            elif pd.notna(ppm) and abs(ppm) > 10:
                assessment = "Exact mass mismatch (>10 ppm); do not assign this compound"
            elif row.AuthorNotebookFalcarindiolAnnotation:
                assessment = "Author-annotated falcarindiol feature; matching mass and RT"
            else:
                assessment = "Nominal-mass/RT candidate only; identity unconfirmed"
            searches.append({**base, **row.to_dict(), "RTDifferenceMinutes": observed_rt - rt,
                             "MassErrorPPM": ppm, "Assessment": assessment})
    pd.DataFrame(searches).to_csv(out / "ion_feature_screen.csv", index=False)

    candidate_modules = module_map[FEATURE]
    lag = pd.read_csv(data / "results/MATE_cross_omics_lag_all_pairs.csv")
    continuous = pd.read_csv(data / "results/MATE_continuous_lag_all_pairs.csv")
    pair_keys = ["Condition", "TranscriptModule", "MetaboliteModule"]
    pairs = lag[lag.TranscriptModule.isin(selected.ID)
                & lag.MetaboliteModule.isin(candidate_modules)].copy()
    continuous_columns = pair_keys + [
        "ContinuousSimilarity_Lag0", "BestLagRaw", "BestContinuousSimilarity",
        "ContinuousSimilarityGain", "RawOverlapFraction", "RawObservedTimepointSupport",
        "BestLagSupported", "LagSupportStatus", "RawLagExclusionReason",
    ]
    pairs = pairs.merge(continuous[continuous_columns], on=pair_keys, validate="one_to_one")
    pairs["TargetFeature"] = FEATURE
    pairs["TargetGenes"] = pairs.TranscriptModule.map(selected.drop_duplicates("ID").set_index("ID").TargetGenes)
    pairs["LagInterpretation"] = "Exploratory: only 3 observed times; index shift +1 pairs 12->24 and 24->48"
    pairs.sort_values(pair_keys).to_csv(out / "target_module_lag_results.csv", index=False)
    assert len(pairs) == selected.ID.nunique() * len(candidate_modules) * (metadata.condition.nunique() - 1)
    assert pairs.BestLagSupported.isna().all()

    common = metabolites.index.intersection(author.index)
    audit = []
    for modality, matrix in [("RNA", genes), ("MET", metabolites)]:
        for sample in matrix.columns:
            values = matrix[sample].to_numpy(float)
            record = dict(Modality=modality, Sample=sample, Features=len(values),
                          ColumnMean=values.mean(), ColumnSampleSD=values.std(ddof=1))
            source_col = author_column(sample)
            if modality == "MET" and source_col in author.columns:
                x = author.loc[common, source_col].to_numpy(float)
                y = matrix.loc[common, sample].to_numpy(float)
                slope, intercept = np.polyfit(x, y, 1)
                record.update(SharedAuthorFeatures=len(common),
                              CorrelationWithAuthorRaw=np.corrcoef(x, y)[0, 1],
                              CorrelationWithAuthorLog=np.corrcoef(np.log1p(x), y)[0, 1],
                              RawAffineSlope=slope, RawAffineIntercept=intercept,
                              MaxAffineResidual=np.max(abs(y - (slope * x + intercept))))
            audit.append(record)
    pd.DataFrame(audit).to_csv(out / "input_scaling_audit.csv", index=False)

    conditions = [c for c in ["Cf", "Ct", "Mz"] if c in metadata.condition.unique()]
    fig, axes = plt.subplots(2, len(conditions), figsize=(15, 8), squeeze=False)
    labels = ["270-containing modules", "240/250/260-containing modules"]
    colors = ["#2364aa", "#7851a9", "#d55e00", "#009e73"]
    for j, condition in enumerate(conditions):
        for i, group in enumerate([["cluster031_", "cluster093_"], ["cluster203_", "cluster469_"]]):
            ax = axes[i, j]
            rows = selected[(selected.Condition == condition) & selected.ID.apply(lambda s: any(g in s for g in group))]
            rows = list(rows.iterrows()) + list(met[(met.Condition == condition) & met.ID.isin(candidate_modules)].iterrows())
            for color, (_, row) in zip(colors, rows):
                module = re.search(r"cluster(\d+)", row.ID).group(1).lstrip("0")
                ax.plot(TIMES, shape(row[TIME_COLS].to_numpy(float)), marker="o",
                        label=f'{row.ID.split("::")[0]} {module}', color=color)
            ax.set(title=f"{condition} vs pooled MK | {labels[i]}", xticks=TIMES,
                   xlabel="Time after treatment (h)", ylabel="Shape-normalized MATE effect size")
            ax.axhline(0, color="gray", linewidth=.5)
            ax.legend(fontsize=8, ncol=2)
    fig.suptitle("Existing MATE module trajectories containing pathway genes and M225T2033\n"
                 "Three measured times; lines connect observations. No statistically established delay.")
    fig.tight_layout()
    fig.savefig(out / "current_module_profiles.png", dpi=180)
    plt.close(fig)

    profiles = []
    fig, axes = plt.subplots(2, len(conditions), figsize=(14, 7), squeeze=False)
    for j, condition in enumerate(conditions):
        local_means, author_means, local_sd, author_sd = [], [], [], []
        for time in TIMES:
            samples = metadata.loc[(metadata.condition == condition) & (metadata.time == time), "sample"]
            current = metabolites.loc[FEATURE, samples].to_numpy(float)
            original = author.loc[FEATURE, [author_column(s) for s in samples]].to_numpy(float)
            local_means.append(current.mean()); author_means.append(original.mean())
            local_sd.append(current.std(ddof=1)); author_sd.append(original.std(ddof=1))
            profiles.append(dict(Condition=condition, Time=time, N=len(current),
                                 CurrentMean=current.mean(), CurrentSD=current.std(ddof=1),
                                 AuthorRawMean=original.mean(), AuthorRawSD=original.std(ddof=1)))
        for i, mean, sd, label in [(0, author_means, author_sd, "Author raw LC-MS intensity"),
                                   (1, local_means, local_sd, "Current sample-standardized value")]:
            ax = axes[i, j]
            ax.errorbar(TIMES, mean, yerr=sd, marker="o", capsize=4, color=colors[j])
            ax.set(title=condition, xlabel="Time after treatment (h)", ylabel=label, xticks=TIMES)
    fig.suptitle("M225T2033: source intensity versus the current input scale\n"
                 "Same two replicates per time; error bars are SD. Compare shapes, not axis magnitudes.")
    fig.tight_layout()
    fig.savefig(out / "feature_scaling_comparison.png", dpi=180)
    plt.close(fig)
    pd.DataFrame(profiles).to_csv(out / "candidate_feature_profiles.csv", index=False)
    print(f"Wrote targeted analysis to {out}")
    print(f"RNA modules: {selected.ID.nunique()}; candidate MET modules: {len(candidate_modules)}; pairs: {len(pairs)}")
    print(f"Feature {FEATURE}: author m/z={author.loc[FEATURE, 'mzmed']:.6f}, "
          f"RT={author.loc[FEATURE, 'rtmed']/60:.6f} min; source: {AUTHOR_URL}")


if __name__ == "__main__":
    main()
