# Overlap-aware continuous lag selection

MATE screens continuous temporal lags for temporal coverage and measured support.
Fingerprinting and module summarization are unchanged. Continuous results retain
an unpenalized optimum under the selected search policy and a separate supported
nonzero candidate. These are heuristic
evidence categories, not statistical significance or proof of a biological delay.
The policy applies in both reference/control and pseudotime designs.

## Selection

Both discrete and continuous comparisons first evaluate zero lag. By default,
`--lag_search synchronous_first` keeps that alignment when its positive
similarity reaches `--synchronous_similarity_threshold` (default 0.80).
Otherwise MATE evaluates the configured nonzero shifts. Use
`--lag_search exhaustive` to evaluate every configured shift for every pair.
`--lag_direction transcript_leads` is the default: positive lag compares RNA(t)
with MET(t + lag). `--lag_direction both` also searches negative shifts, where
MET precedes RNA. Negative similarity is retained as a diagnostic; the threshold
is signed, not an absolute-correlation threshold.

The archived implementations used exhaustive, bidirectional searching; no
synchronous-first gate was found. The gate is an explicit implementation of the
requested discovery policy. A failed synchronous threshold does not establish
that a delayed association exists. `AssociationStatus` and `LagAnalysisStatus`
distinguish synchrony, weak/no positive association, undefined information and
skipped versus evaluated lag searches.

Each analysis applies this gate in its own representation: measured positions
for discrete results, fitted regular-grid values for continuous results.
Their zero-lag scores and gate decisions can differ. In particular, a regular
time grid gives longer intervals more weight than the three equally weighted
observed anchors in an irregularly sampled experiment.

For each tested shift, compare RNA(t) with MET(t + lag), using the same centered,
L2-normalized similarity at every shift. For complete, equal time domains this
is Pearson correlation over the aligned window. Signed scores are retained;
the current search discovers positive shape associations rather than maximizing
absolute correlation to discover inverse associations.

Discrete comparisons now center the finite aligned overlap before L2
normalization, using the convention already present in the continuous scorer.
At least three aligned measured positions are required. Historical discrete
scoring centered the full profiles before cropping and accepted two positions;
this could match two below-average segments despite opposite local directions.
For three measured times, a one-step shift retains only two positions and is
reported as unscorable. An isolated RNA12–MET48 endpoint is not a correlation.
Continuous interpolation remains available to explore model-derived alignments.

A nonzero candidate must meet all these configurable requirements:

| Parameter | Default | Requirement |
| --- | --- | --- |
| `--continuous_min_overlap_fraction` | 0.70 | Retain at least this fraction of valid temporal duration. |
| `--continuous_min_similarity_gain` | 0.05 | Improve over full-window zero lag by at least this amount. |
| `--continuous_min_observed_support` | 4 | Retain at least this many distinct observed positions in **each** omics layer. |
| `--min_lag_similarity` | 0 | Reach the existing minimum similarity. |
| `--continuous_overlap_penalty` | 0 | Subtract lambda * (1 - overlap) from the ranking score; zero means filtering only. |

The default selects the greatest similarity among eligible nonzero candidates.
Ties use gain, smaller absolute lag, then negative lag as a deterministic final
tie-break. An optional positive penalty enables overlap-penalized ranking.
Zero lag is always the baseline; it is never required to pass a positive gain
test or returned as a supported **nonzero** lag.

Temporal coverage is overlap duration divided by the shorter total valid domain
duration. Equal complete intervals of length T give `1 - abs(lag)/T`. For unequal
grids, intersect their temporal domains after shifting MET; do not require equal
timestamps or extrapolate. Missing predicted values split the supported domain;
intervals spanning missing values do not contribute duration or aligned samples.
This duration fraction is distinct from the fraction of model grid points.

Measured support counts unique finite observed time coordinates within each
layer's retained intervals. It does not count replicates or interpolated points.
For a binned analysis, these are the observed bin positions; MATE cannot recover
unbinned sampling support from binned trajectories. Counts do not imply that
positions are statistically independent, especially along autocorrelated curves.

Full-window gain compares different windows. Therefore every candidate also
reports zero-lag and shifted similarities on exactly the same retained RNA
coordinates where both comparisons are possible, and their difference. These
matched-window values are diagnostics, not an additional eligibility gate in
the filtering-only approach. A positive full-window gain with little matched-window gain can indicate
favourable window selection and needs inspection.

## Results and compatibility

The minimal output file count is unchanged. The continuous all-pairs CSV gains
new columns; the existing `BestContinuousLagTime`, `BestContinuousSimilarity`,
`ContinuousSimilarityGain`, `NAlignedGridPoints`, and relationship fields describe
the unpenalized result under the recorded search policy. The continuous scoring
formula is unchanged, but new search defaults can change the selected lag.
`--lag_search exhaustive --lag_direction both` restores the old search policy;
it does not undo the discrete centering correction. Exact historical discrete
results require the archived source retained with the audit.

| New column | Meaning |
| --- | --- |
| `BestLagRaw` | Alias of the unpenalized optimum under the selected search policy; blank if undefined. |
| `BestLagSupported` | Eligible nonzero optimum; blank when no such candidate exists. |
| `SupportedContinuousSimilarity`, `SupportedContinuousSimilarityGain` | Similarity and full-window gain of the supported candidate. |
| `OverlapDuration`, `ReferenceDuration`, `OverlapFraction` | Supported candidate's coverage measurements. |
| `ObservedTimepointSupportRNA`, `ObservedTimepointSupportMET`, `ObservedTimepointSupport` | Distinct observed counts per layer and their minimum at the supported lag. |
| `ZeroLagSimilarity_OverlapWindow`, `WindowMatchedLagSimilarity`, `WindowMatchedSimilarityGain` | Same-window diagnostic scores at the supported lag. |
| `SupportedNAlignedGridPoints` | Model grid points aligned at the supported lag, not observed-data support. |
| `LagEvidenceScore` | Supported similarity minus the configured additive penalty. |
| `RawOverlapFraction`, `RawObservedTimepointSupport`, and other `Raw*` support metrics | Equivalent diagnostics at the raw optimum, even when excluded. |
| `RawLagEligible`, `RawLagExclusionReason` | Whether the raw optimum qualifies; reasons it fails. |
| `RawLagEvidenceScore`, `SupportZeroLagSimilarity_FullWindow` | Raw candidate's penalized score and the baseline used by the support evaluator. |
| `LagSupportStatus` | Evidence category described below. |
| `MinOverlapFraction`, `MinSimilarityGain`, `MinObservedSupport`, `OverlapPenalty` | Settings recorded for reproducibility. |

Supported-only measurements are blank when no nonzero lag qualifies. Raw
measurements remain available. Categories are:

- `Supported_lag_candidate`: at least one nonzero candidate qualifies, even if
  the raw optimum itself fails and a different shift is selected.
- `Exploratory_lag_candidate`: no supported candidate, but the raw nonzero
  optimum reaches the minimum similarity and has insufficient coverage or
  observed support. Other exclusion reasons may also apply.
- `No_supported_nonzero_lag`: no candidate qualifies and the preceding
  exploratory condition does not apply. This does **not** establish synchrony.

With `--full_output`, `*_continuous_lag_top_pairs.csv` retains
the unpenalized ranking. Two additional tables are saved:

- `*_continuous_lag_supported_pairs.csv`: primary supported ranking, limited
  by `--continuous_top_pairs`; empty with headers if none qualify.
- `*_continuous_lag_candidates.csv`: all tested shifts for every evaluated pair,
  their support metrics, eligibility/reasons, and raw/supported selection flags.
  This audit table can be large and is omitted in minimal mode.

Continuous diagnostic plots show only supported candidates, with coverage and
observed counts in the title. Fewer than the requested plot limit, or no plots,
can be correct. Unpenalized scores remain in the tables for comparison.
Use a fresh output directory; previous run files are not automatically removed.

For bin3, +111 retains about 54% of temporal duration and +90 about 63%, so both
fail the default 70% requirement. The same pairs may have shorter eligible lags.
This exclusion is a support rule, not evidence those large delays are false.

For tomato's 12/24/48-hour design, the observed duration is 36 hours.
`--continuous_lag_max 12` excludes longer shifts from the search. A maximum of
36 allows all configured shifts through the last endpoint without extrapolating;
the +36 alignment has zero duration and cannot have a similarity score. The
70% coverage rule permits supported shifts only up to 10.8 hours, and the default
four-observation rule cannot be met by a three-timepoint experiment. Raw model
candidates remain available for exploration. Increasing grid density never
increases measured support. Early RNA induction followed by later accumulation
also need not have matching trajectory shapes; the current shape score does not
model a production–accumulation mechanism.

## Calibration experiment

Run from the repository root:

```bash
python scripts/benchmark_lag_support.py \
  --output_dir results/lag_support_benchmark --replicates 20 --seed 2026
```

The benchmark simulates synchronous, short-delay (+12), long-delay (+40), and
unrelated pairs over a 0–100 domain. It varies 5/12/40 observed positions,
regular/independent irregular sampling, two noise levels, and random trajectory
shapes. Observed trajectories are linearly interpolated before the **complete**
candidate search from -50 to +50 in steps of 2. Threshold sweeps compare raw
maximum similarity, filtering only, and additive penalties, including observed
support thresholds of 3 and 4. These are paired comparisons on the same data.

`lag_support_simulations.csv` contains every simulated pair/configuration;
`lag_support_summary.csv` stratifies recovery, false nonzero calls, reported-lag
error, and overlap by experiment and thresholds. Recovery requires an estimate
within one lag step of the known delay. Error is conditional on reporting an
estimate, so inspect recovery and reporting rates alongside it. False-lag rates
are meaningful for synchronous/unrelated cases; delayed cases measure recovery.
Raw maximum similarity is an alignment rule without a significance test, so a
nonzero raw optimum on unrelated data is not a statistically declared discovery.

Long delays can become unreportable by design: +40 retains only 60% of this
domain and cannot qualify at 70%. Inspect shorter, incorrect alternatives as
well as abstentions. The simulation is a calibration tool, not validation that
the defaults control false discoveries in arbitrary biological experiments.

An initial run with seed 2026 and ten replicates per sampling/noise combination
evaluated 480 pairs (120 per scenario). At overlap 0.70, gain 0.05, and minimum
observed support 4, the filtering-only method gave:

| Scenario | Raw method | Filtering only |
| --- | --- | --- |
| Unrelated: fraction with a nonzero estimate | 97.5% | 75.8% |
| Synchronous: fraction with a nonzero estimate | 49.2% | 25.8% |
| Short delay: recovery within one lag step | 60.0% | 62.5% |
| Long delay: recovery within one lag step | 56.7% | 0% |

The true +40 shift cannot pass 70% coverage. Filtering nevertheless reported
some **other** nonzero shift in 90% of these long-delay simulations, illustrating
that constrained optimization can substitute an incorrect shorter lag. An
additive penalty of 0.50 changed selected lags but did not change the proportion
with an eligible nonzero candidate, and did not improve recovery here.

These results support retaining the raw estimates and treating the new status
as a screening category. They do not validate the defaults as a false-discovery
procedure. A null-calibrated significance assessment or additional eligibility
criteria require separate evaluation before making that claim. The generated
tables are in `data/results/lag_support_benchmark_seed2026/`; repeat this run by
passing `--replicates 10` to the command above.
