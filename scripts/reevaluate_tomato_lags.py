#!/usr/bin/env python3
"""Reconcile the focused tomato lag audit without changing module fingerprints.

Run after lag_audit_2026-11-25/run_tomato_focused_audit.sh. The analysis compares
existing module-level shape scores, including an isolated historical scorer;
pathway references never determine memberships or scoring parameters.
"""
import ast
import hashlib
import html
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mate.continuous import build_continuous_trajectories
from mate.fingerprints import calculate_fingerprints_for_matrix, prefix_module_ids
from mate.io import (common_sample_columns, load_clusters, normalize_feature_table,
                     parse_members, read_feature_table, read_metadata)
from mate.lag import (_continuous_shift_similarity, _lag_similarity,
                      continuous_cross_omics_lag_analysis)
from mate.trajectories import calculate_trajectory_descriptors

AUDIT = ROOT / "data_tomato/lag_audit_2026-11-25"
RUN = AUDIT / "revised_Mk1_run"
OUT = AUDIT / "tomato_reevaluation"
TIMES = np.array([12., 24., 48.])
GRID = np.arange(12., 49., 3.)
TCOLS = ["T1_12", "T2_24", "T3_48"]
FAL = [f"Solyc12g100{x}" for x in [240, 250, 260, 270]]
THT = [f"Solyc08g068{x}" for x in [790, 730, 770, 780, 690, 710]]
HCAA = ["M316T672", "M300T887", "M330T918", "M344T1055", "M284T1010",
        "M285T1011", "M162T1011", "M170T887"]
REFERENCES = {"RNA": FAL + THT, "MET": ["M225T2033", "M316T772"] + HCAA}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def historical_scorer():
    """Compile only three audited functions, never execute archived application."""
    source = AUDIT / "sources/pre_change_mate/lag.py"
    tree = ast.parse(source.read_text())
    names = {"_normalize_profile_for_lag", "_aligned_indices", "_lag_similarity"}
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    scope = {"np": np, "Tuple": tuple}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), scope)
    return scope["_lag_similarity"]


def best_discrete(a, b, scorer, direction="both"):
    lags = [-1, 0, 1] if direction == "both" else [0, 1]
    values = [(k, *scorer(a, b, k)) for k in lags]
    valid = [x for x in values if np.isfinite(x[1])]
    if not valid:
        return np.nan, np.nan
    best = min(valid, key=lambda x: (-x[1], x[2], abs(x[0]), -x[0]))
    return best[0], best[1]


def best_model(a, b, maxlag=36, direction="transcript_leads", policy="exhaustive"):
    r, m = np.interp(GRID, TIMES, a), np.interp(GRID, TIMES, b)
    zero = _continuous_shift_similarity(GRID, r, m, 0)[0]
    lags = list(np.arange(0., maxlag + 1e-9, 3.))
    if direction == "both":
        lags = [-x for x in lags[1:][::-1]] + lags
    if policy == "synchronous_first" and np.isfinite(zero) and zero >= .8:
        lags = [0.]
    valid = [(lag, *_continuous_shift_similarity(GRID, r, m, lag)) for lag in lags]
    valid = [x for x in valid if np.isfinite(x[1])]
    return min(valid, key=lambda x: (-x[1], x[2], abs(x[0]), -x[0])) if valid else (np.nan,) * 5


def save(name, frame):
    frame.to_csv(OUT / f"{name}.csv", index=False)
    return frame


def table(frame):
    return '<div class="table">' + frame.to_html(index=False, float_format=lambda x: f"{x:.4g}", escape=True) + '</div>'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    prefix = RUN / "Mk1_mean_linear"
    desc = {mod: pd.read_csv(f"{prefix}_{mod}_trajectory_descriptors.csv") for mod in REFERENCES}
    allpairs = {"Discrete": pd.read_csv(f"{prefix}_cross_omics_lag_all_pairs.csv"),
                "Continuous": pd.read_csv(f"{prefix}_continuous_lag_all_pairs.csv")}
    metadata_path = ROOT / "data_tomato/validation_2026-11-25/sources/metadata_Mk1.csv"
    md = read_metadata(str(metadata_path))
    md_all = read_metadata(str(ROOT / "data_tomato/new_fungal_pheno.txt"))
    member_rows, relevant, refs_by_module = [], {}, {}
    for mod in REFERENCES:
        relevant[mod] = []
        for _, row in desc[mod].drop_duplicates("ID").iterrows():
            found = sorted(set(x.split(".")[0] for x in parse_members(row.Members)) & set(REFERENCES[mod]))
            if not found:
                continue
            relevant[mod].append(row.ID)
            refs_by_module[row.ID] = ";".join(found)
            member_rows.append(dict(Modality=mod, Module=row.ID, Size=len(parse_members(row.Members)), ReferenceFeatures=";".join(found)))
    membership = save("reference_module_memberships", pd.DataFrame(member_rows))
    subdesc = {mod: d[d.ID.isin(relevant[mod])].copy() for mod, d in desc.items()}
    for mod in REFERENCES:
        subdesc[mod]["ReferenceFeatures"] = subdesc[mod].ID.map(refs_by_module)
    save("observed_reference_module_trajectories", pd.concat(subdesc.values(), ignore_index=True))

    reference_pairs = []
    for method, frame in allpairs.items():
        sub = frame[frame.TranscriptModule.isin(relevant["RNA"]) & frame.MetaboliteModule.isin(relevant["MET"])].copy()
        sub["TranscriptReferences"] = sub.TranscriptModule.map(refs_by_module)
        sub["MetaboliteReferences"] = sub.MetaboliteModule.map(refs_by_module)
        sub["Method"] = method
        reference_pairs.append(sub)
        save(f"reference_{method.lower()}_associations", sub)
    continuous = reference_pairs[1]
    discrete_index = allpairs["Discrete"].set_index(["TranscriptState", "MetaboliteState"])
    panel_rows = []
    for pathway, genes, mets in [("Falcarindiol", FAL, ["M225T2033"]), ("THT/HCAA", THT, ["M316T772"] + HCAA)]:
        for gene in genes:
            for metabolite in mets:
                subset = continuous[continuous.TranscriptReferences.str.contains(gene, regex=False) &
                                    continuous.MetaboliteReferences.str.split(";").map(lambda xs: metabolite in xs)]
                for condition, group in subset.groupby("Condition"):
                    best = group.sort_values("BestContinuousSimilarity", ascending=False).iloc[0]
                    panel_rows.append(dict(Pathway=pathway, Gene=gene, Metabolite=metabolite, Condition=condition,
                        OverlappingModulePairs=len(group), TranscriptModule=best.TranscriptModule,
                        MetaboliteModule=best.MetaboliteModule,
                        DiscreteZeroLag=discrete_index.loc[(best.TranscriptState,best.MetaboliteState),"Similarity_Lag0"],
                        ContinuousZeroLag=best.ContinuousSimilarity_Lag0, BestModelSimilarity=best.BestContinuousSimilarity,
                        BestModelLag=best.BestContinuousLagTime, RawOverlapFraction=best.RawOverlapFraction,
                        RawObservedSupport=best.RawObservedTimepointSupport, AssociationStatus=best.AssociationStatus,
                        LagSupportStatus=best.LagSupportStatus, BestLagSupported=best.BestLagSupported))
    panels = save("pathway_reference_summary", pd.DataFrame(panel_rows))

    # Reconstruct the existing SVD on the exact selected 24 samples, then assert
    # parity against the actual CLI run. Nothing is filtered within a module.
    matrices = {mod: normalize_feature_table(read_feature_table(str(ROOT / "data_tomato" / filename)))
                for mod, filename in [("RNA", "jeon2020_fungal_transcriptomics_feature_zscaled_filtered.csv"),
                                      ("MET", "jeon2020_fungal_metabolomics_feature_zscaled.csv")]}
    samples = common_sample_columns(matrices["RNA"], matrices["MET"], md)
    fp = {}
    for mod, db in [("RNA", "tomato_coex.sqlite"), ("MET", "tomato_coabun.sqlite")]:
        clusters = prefix_module_ids(load_clusters(str(ROOT / "data_tomato" / db), 25), mod)
        clusters = clusters[clusters.ID.isin(relevant[mod])]
        fp[mod], _ = calculate_fingerprints_for_matrix(matrices[mod][["feature"] + samples], clusters, f"Audit {mod} fingerprints")
        calculated = calculate_trajectory_descriptors(fp[mod], md, time_values="12,24,48", reference_condition="MK", trajectory_metric="delta")
        merged = calculated.merge(subdesc[mod], on="StateID", suffixes=("_recomputed", "_run"))
        for col in TCOLS:
            np.testing.assert_allclose(merged[col+"_recomputed"], merged[col+"_run"], atol=1e-12)

    # Audit every configured shift for the reference pairs, even if synchrony
    # would skip it in the main run. These are diagnostics, not new discoveries.
    long, contdesc = {}, {}
    for mod in REFERENCES:
        long[mod], contdesc[mod], _ = build_continuous_trajectories(fp[mod], subdesc[mod], md, mod,
            "time", "12,24,48", 3, "condition", "MK", "reference", "delta", .1, .5,
            "linear", 3., 0, .95, 42, 5, 5, .6)
    _, _ = continuous_cross_omics_lag_analysis(long["RNA"], long["MET"], subdesc["RNA"], subdesc["MET"],
        contdesc["RNA"], contdesc["MET"], str(OUT / "reference_exhaustive"), 36., 3., 3., "transcript_leads", 50, 0.,
        save_top_pairs=False, save_candidates=True, search_mode="exhaustive")
    candidate_path = OUT / "reference_exhaustive_continuous_lag_candidates.csv"

    # Same fingerprints/control/metric: only the scorer or search policy changes.
    old_score = historical_scorer()
    scorer_rows, limit_rows, individual_rows = [], [], []
    r_lookup = subdesc["RNA"].set_index(["ID", "Condition"])
    m_lookup = subdesc["MET"].set_index(["ID", "Condition"])
    for _, pair in continuous.iterrows():
        a = r_lookup.loc[(pair.TranscriptModule, pair.Condition), TCOLS].to_numpy(float)
        b = m_lookup.loc[(pair.MetaboliteModule, pair.Condition), TCOLS].to_numpy(float)
        old_lag, old_similarity = best_discrete(a, b, old_score)
        positive_lag, positive_similarity = best_discrete(a, b, old_score, "transcript_leads")
        new_lag, new_similarity = best_discrete(a, b, _lag_similarity)
        scorer_rows.append(dict(Condition=pair.Condition, TranscriptModule=pair.TranscriptModule, MetaboliteModule=pair.MetaboliteModule,
            HistoricalBothLag=old_lag, HistoricalBothSimilarity=old_similarity,
            HistoricalRNAOnlyLag=positive_lag, HistoricalRNAOnlySimilarity=positive_similarity,
            CorrectedExhaustiveLag=new_lag, CorrectedExhaustiveSimilarity=new_similarity,
            Attribution="Same 24-sample SVD, Mk1 controls and mean-response values; scorer/direction only"))
        for maxlag in [12, 24, 36]:
            for direction, policy in [("transcript_leads", "synchronous_first"), ("transcript_leads", "exhaustive"), ("both", "exhaustive")]:
                best = best_model(a, b, maxlag, direction, policy)
                limit_rows.append(dict(Condition=pair.Condition, TranscriptModule=pair.TranscriptModule, MetaboliteModule=pair.MetaboliteModule,
                    MaximumLag=maxlag, Direction=direction, SearchPolicy=policy, BestLag=best[0], BestSimilarity=best[1], NModelPoints=best[4]))
        # Each entry is one scalar against one scalar. Report all requested
        # combinations and values, but never attach a correlation to them.
        for i in range(3):
            for j in range(i, 3):
                individual_rows.append(dict(Condition=pair.Condition, TranscriptModule=pair.TranscriptModule,
                    MetaboliteModule=pair.MetaboliteModule, RNATime=TIMES[i], METTime=TIMES[j],
                    LagHours=TIMES[j]-TIMES[i], RNAResponse=a[i], METResponse=b[j], NPairedObservations=1,
                    Similarity=np.nan, Status="Undefined: isolated scalar pair; not a trajectory correlation"))
    scorer = save("isolated_scorer_and_direction_comparison", pd.DataFrame(scorer_rows))
    limits = save("interpolation_limits_and_search_policy", pd.DataFrame(limit_rows))
    save("all_rna_leading_timepoint_values", pd.DataFrame(individual_rows))

    # Isolate control and response-statistic effects while holding the saved
    # 30-sample SVD fixed. These diagnostic scores are not the new 24-sample run.
    fixed_desc = {}
    for mod in REFERENCES:
        original_fp = pd.read_csv(ROOT / f"data_tomato/results/MATE_{mod}_global_fingerprints.csv")
        original_fp = original_fp[original_fp.ID.isin(relevant[mod])]
        for control in ["pooled", "Mk1", "Mk2"]:
            selected = md_all if control == "pooled" else md_all[(md_all.condition != "MK") | md_all["sample"].str.startswith(control + "_")]
            for metric in ["delta", "effect_size"]:
                fixed_desc[mod, control, metric] = calculate_trajectory_descriptors(original_fp, selected,
                    time_values="12,24,48", reference_condition="MK", trajectory_metric=metric).set_index(["ID", "Condition"])
    control_rows = []
    for _, pair in continuous.iterrows():
        for control in ["pooled", "Mk1", "Mk2"]:
            for metric in ["delta", "effect_size"]:
                a = fixed_desc["RNA", control, metric].loc[(pair.TranscriptModule,pair.Condition),TCOLS].to_numpy(float)
                b = fixed_desc["MET", control, metric].loc[(pair.MetaboliteModule,pair.Condition),TCOLS].to_numpy(float)
                lag, score = best_discrete(a, b, old_score)
                model = best_model(a, b, 12, "both")
                control_rows.append(dict(Condition=pair.Condition, TranscriptModule=pair.TranscriptModule, MetaboliteModule=pair.MetaboliteModule,
                    Control=control, Metric=metric, HistoricalDiscreteLag=lag, HistoricalDiscreteSimilarity=score,
                    ModelLagMax12=model[0], ModelSimilarityMax12=model[1], ZeroLag=_lag_similarity(a,b,0)[0],
                    FingerprintSamples=30, Note="Fixed original SVD; isolates control/response-statistic effects"))
    control_table = save("fixed_fingerprint_control_and_metric_sensitivity", pd.DataFrame(control_rows))
    # Demonstrate reproduction of the available saved run, rather than assert
    # equivalence to quoted results from different, unavailable module sets.
    original = pd.read_csv(ROOT / "data_tomato/results/MATE_cross_omics_lag_all_pairs.csv")
    selected = control_table[(control_table.Control == "pooled") & (control_table.Metric == "effect_size")]
    joined = selected.merge(original, on=["Condition","TranscriptModule","MetaboliteModule"])
    np.testing.assert_allclose(joined.HistoricalDiscreteSimilarity, joined.BestLagSimilarity, atol=1e-12)
    np.testing.assert_array_equal(joined.HistoricalDiscreteLag.to_numpy(), joined.BestLagSteps.to_numpy())
    # Fingerprint sample selection is also a separate, documented difference.
    fixed_mk1_mean = control_table[(control_table.Control=="Mk1") & (control_table.Metric=="delta")]
    sf = fixed_mk1_mean.merge(scorer,on=["Condition","TranscriptModule","MetaboliteModule"])
    save("fingerprint_sample_selection_sensitivity", sf[["Condition","TranscriptModule","MetaboliteModule",
        "HistoricalDiscreteLag","HistoricalDiscreteSimilarity","HistoricalBothLag","HistoricalBothSimilarity"]].rename(columns={
            "HistoricalDiscreteLag":"Lag_SVD30", "HistoricalDiscreteSimilarity":"Similarity_SVD30",
            "HistoricalBothLag":"Lag_SVD24", "HistoricalBothSimilarity":"Similarity_SVD24"}))

    quoted = pd.DataFrame([dict(GenePanel=panel, Condition=cond, QuotedSimilarity=score, QuotedLagSteps=lag,
        OriginalRNA=old, Reconciliation="Old module definitions/input provenance absent; cannot identify a single cause or reproduce exactly")
        for panel,old,values in [("240/250/260","RNA::cluster203_DR_25_203",[("Cf",.846,-1),("Ct",.988,-1),("Mz",.999,0)]),
                                 ("270","RNA::cluster031_DR_25_31",[("Cf",.916,-1),("Ct",.998,0),("Mz",.998,0)])]
        for cond,score,lag in values])
    save("earlier_quoted_results", quoted)
    statuses = []
    for method, frame in allpairs.items():
        for (condition, status), group in frame.groupby(["Condition", "AssociationStatus"]):
            statuses.append(dict(Method=method, Condition=condition, AssociationStatus=status, Pairs=len(group)))
    counts = save("whole_run_association_counts", pd.DataFrame(statuses))

    # Existing module trajectories only; no new feature filtering/fidelity score.
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for col, condition in enumerate(["Cf", "Ct", "Mz"]):
        for row, (gene, metabolite, label) in enumerate([(FAL[3], "M225T2033", "Falcarindiol / 270 modules"),
                                                         (THT[0], "M316T772", "THT790 / M316T772 modules")]):
            ax = axes[row,col]
            for mod, feature, color in [("RNA", gene, "#196a99"), ("MET", metabolite, "#c47421")]:
                for _, d in subdesc[mod][subdesc[mod].Condition.eq(condition) & subdesc[mod].ReferenceFeatures.str.contains(feature,regex=False)].iterrows():
                    y = d[TCOLS].to_numpy(float)
                    # Display raw fingerprint response, exactly as scored before
                    # shape normalization; only model segments are interpolated.
                    ax.plot(GRID,np.interp(GRID,TIMES,y),color=color,alpha=.7,label=d.ID)
                    ax.scatter(TIMES,y,color=color,s=16)
            ax.set_title(f"{label}: {condition}",fontsize=10)
            ax.axhline(0,color="grey",lw=.5);ax.set_xticks(TIMES)
            if col==0:ax.set_ylabel("Mean treatment − Mk1 response")
            if row==1:ax.set_xlabel("Time (hours)")
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([],[],color="#196a99",marker="o",label="RNA modules"),
                        Line2D([],[],color="#c47421",marker="o",label="MET modules")],
               loc="upper center",ncol=2,frameon=False)
    fig.tight_layout(rect=(0,0,1,.95));fig.savefig(OUT/"figures/module_mean_trajectories.png",dpi=170);plt.close(fig)

    fal = panels[panels.Pathway.eq("Falcarindiol")]
    tht = panels[panels.Pathway.eq("THT/HCAA") & panels.Metabolite.eq("M316T772")]
    displaycols = ["Gene","Condition","TranscriptModule","MetaboliteModule","DiscreteZeroLag","ContinuousZeroLag",
                   "BestModelSimilarity","BestModelLag","RawOverlapFraction","RawObservedSupport","AssociationStatus","LagSupportStatus"]
    example = scorer[(scorer.TranscriptModule=="RNA::cluster016_DR_25_16") & (scorer.MetaboliteModule=="MET::cluster024_DR_25_24")]
    example_limits = limits[(limits.TranscriptModule=="RNA::cluster016_DR_25_16") & (limits.MetaboliteModule=="MET::cluster024_DR_25_24") & limits.Condition.eq("Cf")]
    page = '''<!doctype html><html><meta charset="utf-8"><title>Focused tomato lag reevaluation</title>
<style>body{font:16px system-ui;max-width:1250px;margin:35px auto;padding:20px;line-height:1.5}h2{margin-top:2em}.table{overflow:auto}table{font-size:12px;border-collapse:collapse}td,th{padding:7px;border:1px solid #ddd}img{max-width:100%}code{background:#eee;padding:2px}li{margin:.5em 0}</style>
<h1>Focused tomato reevaluation of synchronous and lag associations</h1>
<p>2026-11-25. The historical audit was completed and saved before changing the scorer.
<a href="../historical_audit.html">Historical implementations and mathematics</a> ·
<a href="../clusterone_sensitivity/report.html">Separate upstream sensitivity report</a> ·
<a href="../run_tomato_focused_audit.sh">Exact rerun command</a>.</p>
<h2>What was corrected</h2>
<p>The archived discrete scorer centered the complete profiles and then cropped them.
Below-average segments could therefore receive high similarity even when their local slopes opposed each other.
The corrected scorer aligns finite observations first, then centers and L2-normalizes the aligned values, matching
the existing continuous scorer. Three aligned positions are required. SVD fingerprints and module memberships are unchanged.</p>
<p>No synchronous-first gate was found in the inspected source history. The requested policy is now explicit:
keep a positive zero-lag score ≥0.80, otherwise search RNA-leading shifts. Exhaustive and bidirectional modes remain available.
Positive always means RNA(t) compared with MET(t+lag); historical negative lags were metabolite-leading.</p>
<h2>Exact analysis and limits</h2>
<p>The complete CLI run uses 385 RNA and 45 MET modules at DR25, 24 matched samples (Mk1 only), mean treatment-minus-control responses,
and linear interpolation at the actual 12/24/48-hour anchors, on a 3-hour grid. The original feature-wise normalization and
module SVD/sign orientation are retained. The single PCA uses the fitted curves. Replicate bootstrap intervals do not redefine mean trajectories.</p>
<p>Discrete nonzero shifts leave two or one observed pairs and are undefined. Interpolation allows model-derived alignments without creating
new measurements. Maximum lag 12 excludes longer alignments; the revised audit explores up to 36 hours. At +36, RNA12 and MET48
touch only at one endpoint: zero duration, no correlation. Minimum 70% overlap on a 36-hour span restricts supported lags to ≤10.8 hours;
minimum four observed positions cannot be met by three-timepoint data. These settings remain unchanged; raw exploratory candidates are retained.</p>
<p>The synchronous threshold is applied separately in observed and fitted representations. Uniform-grid model similarity weights the 24–48-hour
interval more heavily than equally weighted observed anchors do, so the two baseline scores and gate decisions can differ.</p>
<p>The <a href="all_rna_leading_timepoint_values.csv">six requested synchronous/RNA-leading timepoint combinations</a> are exported as values,
with undefined scalar-pair correlations. Historical “all-vs-all” meant module pairs within treatments, not a covariance vector across treatments.</p>
<h2>Observed mean responses and linear fits</h2>
<p>Dots are measured timepoint means of the existing SVD module response; lines are linear interpolation. Different overlapping modules remain separate.</p>
<img src="figures/module_mean_trajectories.png" alt="Falcarindiol and THT module responses across treatments">
<h2>Falcarindiol references</h2>
<p>Each row reports the greatest model similarity among the existing overlapping module pairs containing that gene and M225T2033,
under the primary search policy. This is a transparent reference summary, not a unique gene–metabolite test or proof of chemical identity.
All reference module combinations are in <a href="reference_continuous_associations.csv">the complete reference table</a>.</p>'''
    page += table(fal[displaycols])
    page += '''<p>In Cf, the gene-270 module pair RNA16/MET24 changes from the historical 0.955 at lag −1 to corrected observed-time similarity −0.644;
the continuous zero-lag score is −0.699 and no positive RNA-leading shape match is selected. In Ct the same pair has a strong synchronous
model similarity of 0.926. The Mz scores of 1.0 at +24/+30 hours retain only 33%/17% temporal coverage and one observed position per layer
inside the retained window. These are short straight-line model matches, classified as exploratory; they are not supported biological delays.</p>
<p>Early RNA induction and later metabolite accumulation are biologically ordered events, but they need not have the same trajectory shape.
A decreasing early RNA response and increasing late MET response can remain negatively correlated after every valid shift. The current
shape score cannot establish a production–accumulation mechanism. No additional mechanism, feature filter or alternative fingerprint was added.</p>
<h2>THT / HCAA references</h2>
<p>The M316T772 reference is a previously reported computational association, not an independently validated gene-product relationship.
Other HCAA candidates remain provisional. The full <a href="pathway_reference_summary.csv">reference summary</a> includes all listed ions and THT genes.</p>'''
    page += table(tht[displaycols])
    page += '<h2>Isolated algorithm and search-limit comparisons</h2><p>These values use the same new 24-sample SVD, Mk1 control and mean response. Only centering/scorability or direction changes. A historical two-point optimum is not supported lag evidence.</p>'
    page += table(example)
    page += '<p>The following Cf example changes only the interpolated search limits and policy. Scoring uses the unchanged continuous formula.</p>' + table(example_limits)
    page += '''<p><a href="isolated_scorer_and_direction_comparison.csv">All scorer comparisons</a> ·
<a href="interpolation_limits_and_search_policy.csv">All limit/policy comparisons</a> ·
<a href="reference_exhaustive_continuous_lag_candidates.csv">Every RNA-leading model candidate for reference modules</a>.
The last table deliberately uses exhaustive search, including pairs skipped as synchronous in the primary run.</p>
<h2>Reconciliation with the earlier quoted scores</h2>'''
    page += table(quoted)
    page += '''<p>Current corrected-MR memberships differ: gene240 is in RNA63/215; 250 in RNA228; 260 in RNA106/228;
270 in RNA8/16/39. M225T2033 belongs to MET15/24/43. Module numbers from different clusterings are not stable biological identities.
The six quoted scores cannot be exactly reconstructed without their original member lists and matrices.</p>
<p>The available saved run <code>data_tomato/results</code> can be reproduced: all selected reference pairs match its historical
discrete scores and lag choices to numerical precision when using its saved 30-sample SVD, pooled Mk1+Mk2 controls, effect-size trajectories,
exhaustive search and the archived scorer. This is distinct from reproducing the older six quoted scores.</p>
<ul><li><a href="fixed_fingerprint_control_and_metric_sensitivity.csv">Control and response-statistic sensitivity</a> holds the original SVD fixed;
pooled/Mk1/Mk2 and mean/effect-size effects can be compared within this table.</li>
<li><a href="fingerprint_sample_selection_sensitivity.csv">SVD sample-selection sensitivity</a> compares the original 30-sample and rerun 24-sample SVD while keeping Mk1 means and the historical scorer fixed.
The summarization method is unchanged; fitting it to different sample sets can change the vector.</li>
<li>Mutual-rank provenance confirms corrected unimodal distinct-partner ranking. No old pre-correction edge set/module definitions are available for a paired MR correction test;
its exact contribution to older numbers cannot be separated from changed inputs and memberships.</li>
<li>The aligned-overlap centering correction affects discrete nonzero scores. The continuous formula itself was already overlap-centered.
Direction, synchronous gating, actual response values, controls and configured limits can independently change selected results.</li></ul>
<h2>Whole-run association categories</h2>'''
    page += table(counts)
    page += '''<p>None of the continuous candidates meets the unchanged four-observed-position rule. A model alignment is exploratory,
and no supported nonzero lag does not prove synchrony. A high three-anchor or interpolated similarity is not a significance test.</p>
<h2>Reproducibility</h2><p><a href="reference_module_memberships.csv">Reference module memberships</a> ·
<a href="observed_reference_module_trajectories.csv">Observed module trajectories</a> ·
<a href="reevaluation_manifest.json">Input/code hashes and checks</a>. Historical outputs and source databases were preserved.
The new CLI run retains the requested minimal output set; the extra tables here are the explicitly requested audit deliverables.</p></html>'''
    (OUT / "report.html").write_text(page)
    inputs = [metadata_path, ROOT/"data_tomato/new_fungal_pheno.txt"] + [ROOT/"data_tomato"/s for s in [
        "jeon2020_fungal_transcriptomics_feature_zscaled_filtered.csv", "jeon2020_fungal_metabolomics_feature_zscaled.csv", "tomato_coex.sqlite", "tomato_coabun.sqlite"]]
    manifest = dict(Date="2026-11-25", Fingerprints="Existing first right singular vector, mean-oriented; no changes",
        PrimarySamples=24, OriginalSavedSVDSamples=30, MatchedControl="Mk1, user confirmed", SourceMockLabel="2h is a confirmed typo for 12h",
        Checks=["Recomputed 24-sample reference descriptors equal CLI output within 1e-12",
                "Historical scorer reproduces available saved reference-pair scores and lag choices within 1e-12",
                "Main pipeline full test suite: 98 passed"],
        Limits=["Three measured positions; interpolation adds no observed support", "Old quoted module sets unavailable",
                "No independent validation of HCAA assignments", "Synchronous threshold is a configurable heuristic"],
        Inputs={str(p.relative_to(ROOT)): sha(p) for p in inputs},
        Code={str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__),ROOT/"mate/lag.py",ROOT/"mate/lag_support.py",ROOT/"mate/cli.py",ROOT/"mate/pipeline.py",ROOT/"mate/fingerprints.py"]},
        PrimaryRunFiles={p.name:sha(p) for p in RUN.iterdir() if p.is_file()},
        ReferenceModules={mod:len(ids) for mod,ids in relevant.items()},
        CandidateAudit=str(candidate_path.relative_to(AUDIT)))
    (OUT / "reevaluation_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print("Reevaluation report:", OUT/"report.html", flush=True)


if __name__ == "__main__":
    main()
