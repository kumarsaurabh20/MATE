# MATE v0.1 output columns

This guide describes the current `mate/` implementation. Filenames below use
`<prefix>` for `--outfile` (default `MATE`); `RNA` denotes transcriptomics and
`MET` denotes metabolomics. Outputs are written to `--output_dir`, which defaults
to the current working directory.
The prefix is sanitized as a filename, so it is not an output-directory option.

Columns depend on trajectory mode, metric, and enabled analysis options. Blank
numeric cells indicate missing or undefined values; strings such as `NA` denote
an undefined classification. An empty candidate set can produce an empty CSV,
and optional outputs are only created when that analysis runs.

## Output modes

The same output policy applies to every supported experimental design, including
matched reference/control comparisons and ordered-time/pseudotime trajectories.
Output selection is independent of condition grouping and trajectory metric.

The default minimal mode saves only the discrete all-pairs lag CSV, the
continuous all-pairs lag CSV when fitted, the RNA/MET trajectory descriptor
CSVs, and one selected embedding CSV/figure.
This is five files without continuous fitting and six with continuous fitting.
Pseudotime enables continuous fitting automatically; reference designs use
`--continuous_trajectory` to enable it. Add `--full_output` (or `--full-output`)
to retain all other result, intermediate, and diagnostic exports.

| Output | Minimal (default) | Full |
| --- | --- | --- |
| Discrete all-pairs lag table | Yes | Yes |
| Continuous all-pairs lag table | When fitted | When fitted |
| Embedding coordinate CSV and figure | One selected method | PCA plus requested method(s) |
| Continuous embedding coordinate CSV and figure | Replaces observed embedding when requested | Additional embedding when requested |
| RNA/MET observed trajectory descriptors, including members/coherence | Yes | Yes |
| RNA/MET trajectory profile figures | No | Yes |
| Ranked discrete/continuous lag tables | No | Yes |
| Supported continuous ranking and all candidate-lag support diagnostics | No | When fitted |
| Compact continuous descriptors | No | When fitted |
| Missing-feature reports | No | When needed |
| Granger results and status | Requires full output | When requested |
| Separate module definitions and sample-level global fingerprints | No | Yes |
| Pattern-count CSVs/figures and shared/same-pattern tables | No | Yes |
| Joint input tables and long fitted-curve tables | No | Yes |
| Individual discrete/continuous lag-pair diagnostic plots | No | Yes |

`--embedding_method` selects `pca`, `umap` (default), or `tsne`. The legacy
`none` value selects PCA; `both` requires full output. Minimal mode does not
silently add a PCA fallback if the selected method fails. Fitted-curve embedding
requires continuous fitting or pseudotime mode.

The retained numerical lag results are the same in both modes. Full
mode respects existing analysis and plot-count options; it does not enable
otherwise disabled analyses. Switching to minimal mode does not delete older
exports. Choose a fresh output directory to obtain only the minimal file set.

## 1. Module definitions and fingerprints

Files: `<prefix>_RNA_modules.csv`, `<prefix>_MET_modules.csv`, and
`<prefix>_{RNA|MET}_global_fingerprints.csv`.

| Column | Meaning |
| --- | --- |
| `ID` | Module identifier prefixed with `RNA::` or `MET::`. |
| `OriginalID` | Identifier before the modality prefix; present in the module tables. |
| `Members` | Feature identifiers from the module database. |
| `n_features_found` | Number of module members found in the feature table. |
| `n_features_missing` | Number of members absent from that table. |
| Sample-name columns | SVD-derived module fingerprint values for individual samples. |

The module fingerprint is oriented toward its mean feature profile. A single
usable feature retains its own sample profile. Missing members are listed in
`<prefix>_{RNA|MET}_missing_features.csv` (`ID`, `missing_feature`), when present.

## 2. Observed trajectory descriptors

Files: `<prefix>_{RNA|MET}_trajectory_descriptors.csv`.
Each row describes one module in one treatment/stratum.

### Identifiers and design

| Column | Meaning |
| --- | --- |
| `ID`, `Members` | Module identifier and member list. |
| `StateID` | Module identifier plus condition, joined with `::`; use this to join condition-specific results. |
| `Condition` | Treatment/stratum being analyzed; `ALL` for pooled trajectories. |
| `ReferenceCondition` | Matched reference label in reference mode; empty in pseudotime mode. |
| `TrajectoryMode` | `reference` or `pseudotime`. |
| `TrajectoryMetric` | `delta` (default mean responses) or explicitly selected `effect_size` (`--replicate_variability`). |
| `NTimepoints` | Number of selected measured time points. |
| `NTransitions` | Number of adjacent transitions: `NTimepoints - 1`. |

### Time-point and transition columns

`T1_12` means the first selected time point, labeled `12`; the same naming rule
applies to `T2_24`, `T3_48`, and other designs.

| Column pattern | Meaning |
| --- | --- |
| `T<i>_<time>` | Reference mode: treatment-minus-reference mean difference (`delta`) or standardized mean difference (`effect_size`). Pseudotime: mean sample fingerprint at that ordered time. |
| `TreatmentMean_T<i>_<time>`, `ReferenceMean_T<i>_<time>` | Mean sample fingerprints in the two groups; reference mode only. |
| `RawResponse_T<i>_<time>` | Unstandardized difference between treatment and reference fingerprint means. |
| `TreatmentVsReferenceEffectSize_T<i>_<time>` | Standardized response when using reference mode with `effect_size`. |
| `NrepTreatment_T<i>`, `NrepReference_T<i>` | Counts of finite fingerprint values used in the respective groups. |
| `ResponseState_T<i>_<time>` | `UP`, `DOWN`, or `FLAT` relative to the reference at that time. |
| `ObservedMean_T<i>_<time>`, `Nrep_T<i>` | Pseudotime mean fingerprint and count of finite replicate values. |
| `Delta_T<i>_to_T<j>` | Difference between adjacent trajectory values. |
| `TransitionStat_T<i>_to_T<j>` | Statistic used to classify that transition. In reference mode this is the change in response; in pseudotime effect-size mode it is the standardized difference between adjacent replicate groups. |
| `EffectSizeChange_T<i>_to_T<j>` | Change between reference-response effect sizes. |
| `EffectSize_T<i>_to_T<j>` | Adjacent-group effect size in pseudotime mode. |

Standardized mean differences fall back to raw mean differences when replicate
variance is zero or insufficient. Classification uses `--effect_size_threshold`
or `--trajectory_flat_threshold` as appropriate.

Reference-mode `delta` responses average replicates and subtract the matched
reference mean. The variability opt-in divides those differences by pooled
replicate SD and changes the trajectories supplied to embeddings and lag
analysis. It can produce a different peak or transition pattern from the mean
response. Pseudotime trajectories always retain observed timepoint means; its
effect-size option changes adjacent transition statistics only. The flat
threshold controls classification, not numerical lag scoring. Patterns are
annotations and are never an eligibility filter for the all-pairs lag search.

Before this default change, omitted `--trajectory_metric` selected `effect_size`.
Use that explicit value to reproduce historical results; saved files retain
their original numerical meaning.

### Summary and coherence columns

| Column | Meaning |
| --- | --- |
| `Pattern` | Adjacent transition labels joined by `-`, such as `UP-DOWN`. |
| `ResponseStatePattern` | Reference-relative labels at every measured time; `NA` in pseudotime mode. |
| `Peak`, `PeakIndex` | Time label and 1-based position of the largest signed trajectory value. |
| `AbsPeak`, `AbsPeakIndex` | Time label and 1-based position of the largest absolute trajectory value. |
| `ResponseTiming` | Reference mode: timing of the absolute peak. Pseudotime: alias of `TrajectoryTiming`, which uses the signed peak. Labels include `EARLY`, `MID`, `LATE`, and interior `T<i>` positions. |
| `DominantResponse` | Reference-relative classification at the absolute peak; `NA` in pseudotime mode. |
| `Delta_first_last` | Last trajectory value minus first. |
| `OverallTransitionStat`, `OverallTrend` | First-to-last classification statistic and label, using the selected mode/metric. |
| `Max`, `Min`, `DynamicRange` | Maximum, minimum, and their difference. |
| `MaxAbsDelta` | Largest absolute difference between adjacent trajectory values. |
| `Variance` | Population variance of the time-point trajectory values. |
| `AUC` | Trapezoidal area using **unit spacing between selected time points**, not elapsed time. |
| `NMembersEvaluated` | Number of members with a valid cosine comparison to the module trajectory. |
| `MemberMeanCosine`, `MemberMedianCosine` | Mean/median member-to-module trajectory cosine similarity. |
| `MemberConcordanceFraction` | Fraction of evaluated members at or above `--module_coherence_threshold`. |

`Pattern` describes changes between times; `ResponseStatePattern` describes
response relative to a reference at each time. Read them together in reference
mode. Values summarize module fingerprints, not raw expression fold changes.

`<prefix>_{RNA|MET}_trajectory_pattern_counts.csv` contains `Pattern` and
`ModuleCount`, pooled across the descriptor rows for that modality.

## 3. Shared patterns and embeddings

`<prefix>_shared_trajectory_patterns.csv` reports, for each `Condition`/`Pattern`,
`TranscriptModules`, `MetaboliteModules`, `SharedPattern` (both counts positive),
and `PotentialCrossOmicsPairs` (the product of the counts).
`<prefix>_same_pattern_module_pairs.csv` lists the matching module and state pairs.

`<prefix>_joint_module_fingerprints.csv` combines the observed descriptor tables
and adds `Modality`. Despite its historical filename, the current dual-omics
workflow embeds the observed `T<i>_<time>` trajectory columns when available.
Other descriptors serve as annotations.

| Embedding output columns | Meaning |
| --- | --- |
| `StateID`, `ID` | Condition-specific state key; embedding output `ID` is set to `StateID`. |
| `Modality` | `Transcriptomics` or `Metabolomics`. |
| `PC1`, `PC2` | Joint PCA coordinates. |
| `tSNE1`, `tSNE2` | Joint t-SNE coordinates when requested. |
| `UMAP1`, `UMAP2` | Joint UMAP coordinates when requested and available. |
| `EmbeddingMethod` | `pca`, `tsne`, or `umap`. |
| `n_input_columns` | Number of nonconstant numeric input columns retained. |

Coordinate tables are named `<prefix>_joint_<method>_embedding.csv`; corresponding
figures use the selected plot format. Minimal mode saves only the selected
method; full mode always includes PCA. Continuous
embedding outputs add `_continuous` to the prefix and use fitted regular-grid
trajectory values (`<prefix>_continuous_joint_trajectories.csv`).

## 4. Discrete lag comparisons

Files: `<prefix>_cross_omics_lag_all_pairs.csv` and
`<prefix>_cross_omics_lag_top_pairs.csv`. Pairs are compared within each condition.

| Column | Meaning |
| --- | --- |
| `TranscriptModule`, `MetaboliteModule` | Paired modality-specific module identifiers. |
| `TranscriptState`, `MetaboliteState`, `Condition` | Condition-specific identities. |
| `TranscriptTrajectoryMetric`, `MetaboliteTrajectoryMetric` | Response statistic used for each modality; also included in continuous lag tables. |
| `LagSearchMode`, `LagDirection`, `SynchronousSimilarityThreshold` | Search policy, allowed direction and positive synchronous threshold; also included in continuous lag tables. |
| `AssociationStatus` | `Synchronous_association`, `Weak_zero_lag_association`, `Lag_candidate`, `No_positive_association`, or `Insufficient_information`. Also included in continuous lag tables. |
| `LagAnalysisStatus` | `Skipped_synchronous`, `Evaluated`, `No_nonzero_lags_configured`, or `Insufficient_overlap_or_variation`; also included in continuous lag tables. |
| `NTestedLags`, `NValidNonzeroLags` | Number of shifts actually tested, including zero, and number of scorable nonzero shifts. Also included in continuous lag tables. |
| `TranscriptPattern`, `MetabolitePattern` | Observed trajectory patterns. |
| `TranscriptOverallTrend`, `MetaboliteOverallTrend` | First-to-last trend labels. |
| `TranscriptPeak`, `MetabolitePeak` | Observed signed peak time labels. |
| `TranscriptDynamicRange`, `MetaboliteDynamicRange` | Observed trajectory ranges. |
| `TranscriptMemberCoherence`, `MetaboliteMemberCoherence` | Respective member concordance fractions. |
| `Similarity_Lag0`, `RMSE_Lag0` | Cosine similarity and root-mean-square error with no displacement. |
| `BestLagSteps` | Selected shift in measured-time indices. Positive means transcriptomics leads; negative means metabolomics leads. |
| `BestLagTimeMedian` | Median time displacement for the aligned measured points, when numeric times can be resolved. |
| `LagTimeDifferences` | Semicolon-separated actual time displacements, useful with irregular sampling. |
| `BestLagSimilarity`, `BestLagRMSE` | Cosine similarity and error at the selected lag. |
| `SimilarityGain` | `BestLagSimilarity - Similarity_Lag0`. |
| `NAlignedTimepoints`, `MinAlignedTimepoints` | Finite aligned measured positions and required minimum (three). |
| `RelationshipType` | Direction for positive associations; otherwise weak/no-positive/insufficient-information status. |

Finite paired observations are aligned first, then independently centered and
L2-normalized. Cosine is therefore Pearson correlation over the aligned overlap.
At least three positions are required; undefined scores and lags are left blank.
The default synchronous-first search retains zero lag at similarity >= 0.80 and
otherwise searches RNA-leading shifts. `--lag_search exhaustive` and
`--lag_direction both` enable exhaustive and bidirectional searches. The best
tested lag maximizes cosine similarity, with error then smaller absolute lag
used to break ties. A negative optimum is not labeled a positive association.
The top-pairs
table applies `--min_lag_similarity`, sorts by similarity and gain, then retains
`--top_lag_pairs` rows across conditions. Lag similarity is a prioritization score.

## 5. Continuous trajectories and summaries

Enabled by `--continuous_trajectory`, and automatically in pseudotime mode.
Files: `<prefix>_{RNA|MET}_continuous_trajectories.csv` and
`<prefix>_{RNA|MET}_continuous_descriptors.csv`.

| Trajectory column | Meaning |
| --- | --- |
| `Time` | Numeric coordinate on the output grid. |
| `ObservedTimepoint` | Whether this coordinate is an original measured time. |
| `RegularGridPoint` | Whether it belongs to the regular modeling grid; a point can have both flags. |
| `ObservedTrajectoryValue`, `ObservedResponse` | Observed trajectory value and its compatibility alias; absent at unmeasured times. |
| `PredictedTrajectoryValue`, `PredictedResponse` | Fitted value and its compatibility alias. |
| `CI_Lower`, `CI_Upper` | Pointwise replicate-bootstrap interval; undefined when bootstrapping is disabled or unsuccessful. |
| `TrajectoryModel` | Model actually used, including any fallback. |
| `NObservedTimepoints` | Number of original measured time points, independent of grid size. |

| Descriptor column | Meaning |
| --- | --- |
| `TrajectoryModelRequested`, `TrajectoryModelUsed` | Requested model and actual fit/fallback. |
| `ContinuousGridStep` | Regular grid spacing in the metadata time units. |
| `BootstrapRequested`, `BootstrapSuccessful` | Requested resamples and successful fitted bootstrap curves. |
| `ContinuousPeakTime`, `ContinuousPeakResponse` | Signed peak time/value on the regular grid. |
| `ContinuousAbsPeakTime`, `ContinuousAbsPeakResponse` | Absolute peak time and signed value there. |
| `ContinuousDominantResponse` | Classification at the fitted absolute peak; `NA` in pseudotime mode. |
| `ContinuousResponseOnsetTime`, `ContinuousResponseEndTime` | First/last regular-grid times passing the response threshold in the dominant response direction; undefined in pseudotime mode. |
| `ContinuousResponseDuration` | End minus onset; this spans intervening inactive intervals, if any. |
| `OnsetLeftCensored` | Whether the response was already active at the first grid time. |
| `ContinuousMaxSlope`, `ContinuousMinSlope` | Largest/smallest fitted gradient on the regular grid. |
| `ContinuousMaxSlopeTime`, `ContinuousMinSlopeTime` | Times of those gradients. |
| `MeanCIWidth` | Mean width of finite bootstrap intervals on the output grid. |

Grid points represent fitted curves; they do not add biological observations.

## 6. Continuous lag comparisons

Files: `<prefix>_continuous_lag_all_pairs.csv` and
`<prefix>_continuous_lag_top_pairs.csv`. Module/state/condition identifiers and
pattern annotations accompany these fields:

| Column | Meaning |
| --- | --- |
| `TrajectoryModelRNA`, `TrajectoryModelMET` | Models used for each trajectory. |
| `ContinuousSimilarity_Lag0`, `ContinuousRMSE_Lag0`, `ContinuousCCF_Lag0` | No-shift cosine similarity, error, and correlation diagnostic. |
| `BestContinuousLagTime` | Unpenalized optimum under the recorded search policy, in metadata time units; positive means RNA leads. Blank if undefined. |
| `BestContinuousSimilarity`, `BestContinuousRMSE` | Cosine similarity and error at that shift. |
| `BestContinuousCrossCorrelation` | Correlation diagnostic at the selected shift; the lag is selected using cosine similarity. |
| `ContinuousSimilarityGain` | Improvement in cosine similarity over lag zero. |
| `NAlignedGridPoints` | Number of aligned fitted points, not biological replicates. |
| `ContinuousRelationshipType` | Direction for positive associations; otherwise weak/no-positive/insufficient-information status. |
| `RNA_ContinuousPeakTime`, `MET_ContinuousPeakTime`, `ContinuousPeakLag` | Signed peak times and metabolite-minus-transcript peak displacement. |
| `RNA_ContinuousAbsPeakTime`, `MET_ContinuousAbsPeakTime`, `ContinuousAbsPeakLag` | Absolute peak times and their displacement. |
| `RNA_ResponseOnsetTime`, `MET_ResponseOnsetTime`, `ContinuousOnsetLag` | Response onset times and their displacement; undefined in pseudotime mode. |
| `RNA_OnsetLeftCensored`, `MET_OnsetLeftCensored` | Flags indicating response already active at the start. |
| `RNA_MeanCIWidth`, `MET_MeanCIWidth` | Mean fitted uncertainty widths. |
| `ModelEstimatedLag` | `True`, distinguishing this estimate from observed-time shifts. |

These columns describe the unpenalized optimization under the recorded policy.
The continuous scoring formula is unchanged; the default search policy changed.
New
columns `BestLagRaw`, `BestLagSupported`, `SupportedContinuousSimilarity`,
`SupportedContinuousSimilarityGain`, `OverlapFraction`, `LagEvidenceScore`,
`ObservedTimepointSupport`, and `LagSupportStatus` describe the separate
overlap-aware selection. Support metrics with a `Raw` prefix describe the raw
optimum; unprefixed support metrics describe the supported candidate and are
blank when none qualifies. Both full-window and matched-window zero-lag
comparisons are reported. See the [complete column definitions and selection
rules](overlap_aware_lags.md).

Full output additionally writes `*_continuous_lag_supported_pairs.csv` and
`*_continuous_lag_candidates.csv`. The existing top-pairs table retains its raw
ranking. Continuous plots use only the supported ranking, so fewer plots or no
plots may be generated when no candidate meets the requirements.

## 7. Optional Granger results

`--granger` writes `<prefix>_granger_status.txt` describing completion or why the
analysis was skipped. `<prefix>_granger_results.csv` is produced when the tests
reach the result-writing stage. Original measured times must meet the minimum
count (default 12) and spacing checks; interpolated points are excluded.

| Column | Meaning |
| --- | --- |
| `Direction` | `RNA_to_MET` or `MET_to_RNA`. |
| `LagOrder` | Autoregressive lag order tested. |
| `NRealTimepoints`, `NValuesTested` | Original time-point count and values retained after filtering/transformation. |
| `Transform` | `none` or `difference`. |
| `FStatistic`, `PValue` | Test statistic and unadjusted probability. |
| `DF_Denom`, `DF_Num` | Test degrees of freedom. |
| `AdjPValue_BH` | Benjamini–Hochberg correction across the returned tests. |
| `Interpretation` | `predictive_precedence_not_biochemical_causality`. |

For calculations and exact conditional behavior, see [trajectories](../mate/trajectories.py),
[continuous fitting](../mate/continuous.py), [lag comparisons](../mate/lag.py), and
[statistics](../mate/statistics.py).

## Cross-time context associations

These outputs are added **only** with `--cross_time_covariance`, in both minimal
and full output modes. Existing output selection is unchanged when disabled.
They compare matched context-response vectors, rather than overlapping portions
of shifted trajectories. See [the method guide](cross_time_covariance.md).

| File suffix after `<prefix>` | Contents |
| --- | --- |
| `_cross_time_observed_all_pairs.csv` | All module pairs at every admissible measured-time combination; both covariance and Pearson plus separate ranks for each coordinate matrix. |
| `_cross_time_observed_covariance_pairs.csv` | One row per module pair at its maximum signed covariance coordinates, ranked across the complete pair universe. Pearson at those coordinates is a companion diagnostic. |
| `_cross_time_observed_pearson_pairs.csv` | Independently maximized signed Pearson coordinates and their complete-universe rankings; includes covariance at those coordinates. |
| `_cross_time_observed_status.json` | Matched/excluded context labels, context policy, candidate/time counts, ranking rules and completion/skip status. |
| `_cross_time_modeled_{all_pairs,covariance_pairs,pearson_pairs}.csv` and `_status.json` | Corresponding fitted-value evaluation, only with `--cross_time_modeled`. |
| `_cross_time_feature_pairs.csv` | Optional selected-pair member diagnostics and local ranks. |
| `_cross_time_feature_summary.csv` | Optional projection/covariance reconstruction checks per selected module pair. |

Thus the basic opt-in adds four files without exporting extra plots or the
historical full-output intermediates. An insufficient observed panel gives a
skipped status and headered empty association tables; existing analyses continue.
Requested modeled evaluation also gives empty tables and a skipped status if
the observed panel is insufficient.
Feature refinement writes its two files only when selected pairs can be scored.

| Column | Meaning |
| --- | --- |
| `TranscriptModule`, `MetaboliteModule` | Original modality-prefixed module IDs; overlapping membership is retained. |
| `RNATime`, `METTime` | Selected numeric coordinates in input time units. |
| `TimeSeparation` | MET time minus RNA time; not an identified biochemical delay. |
| `TemporalDirection` | `RNA_leading`, `MET_leading`, `synchronous`, or `undefined`; independent of score sign. |
| `CoordinateBasis` | `observed` responses or `modeled` fitted values. |
| `RNAObservedCoordinate`, `METObservedCoordinate` | Whether the coordinate coincides with a measured time; fitted rows still contain fitted values. |
| `NMatchedContexts`, `MatchedContexts` | Fixed experimental context count and JSON list of labels. These are neither replicate counts nor interpolated grid counts. |
| `Covariance`, `Pearson` | Signed sample covariance (ddof=1) and Pearson across those contexts. Pearson is undefined for a constant vector; covariance is zero. |
| `CovarianceSign`, `PearsonSign` | Signs in the complete time matrix: positive/negative/zero/undefined. |
| `AssociationMethod`, `Score`, `AssociationSign` | Method-specific maximum and sign in the best-pair tables. No absolute values or probabilities. |
| `PairStatus` | `valid`, `constant_context_response`, or `undefined_all_time_combinations`. |
| `BestTimeTieCount` | Number of equally maximal time combinations after rounding to 12 decimals. Earliest RNA then MET coordinate is retained. |
| `GlobalRank`, `GlobalRankWorstTie` | Best/worst descending competition ranks of this signed score across all RNA–MET pairs. |
| `METRankForRNA` | MET partner rank within this RNA module, average ties. |
| `RNARankForMET` | RNA partner rank within this MET module, average ties. |
| `MutualRank` | Exploratory sqrt(METRankForRNA × RNARankForMET), distinct from the association score. |
| `MutualRankGlobal` | Ascending competition rank of the exploratory mutual rank. |

In complete time matrices, rank columns are prefixed with `Covariance` or
`Pearson`, for example `CovarianceGlobalRank` and `PearsonRNARankForMET`. Their
universe is **one complete coordinate matrix**. Best-pair tables use the
unprefixed rank names; their universe is the independently maximized score
matrix for that method. A Pearson row need not choose the covariance row's
time coordinates. Scores rounded to 12 decimals define ties, without rounding
the exported scores. Undefined scores receive no rank.

Feature outputs additionally contain `RNAFeature`, `METFeature`, member indices,
local `CovarianceLocalMETRankForRNA` / `CovarianceLocalRNARankForMET` (and Pearson
counterparts), `RNAProjectionWeight`, `METProjectionWeight` and
`SignedCovarianceContribution`. Ranks are restricted to the selected module
members. The summary reports found member counts, each projection's maximum
reconstruction error, `SumSignedContributions`,
`CovarianceReconstructionResidual`, `ReconstructionVerified`, and
`DecompositionStatus`. Mean-response decomposition must verify numerically.
Reference effect-size decomposition is `unavailable_nonlinear_effect_size`;
its contribution and reconstruction totals are blank. Feature associations
still use that selected response metric. No feature time optimization or SVD
refitting is performed.
