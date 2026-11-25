# Cross-time covariance across matched contexts

Cross-time covariance is an optional association method alongside MATE's
existing synchronous and lagged trajectory similarity. Enable it with
`--cross_time_covariance`. Existing modules, SVD fingerprints, response metrics,
embeddings, transition labels and trajectory models are unchanged. Without this
flag, the output files and numerical results are unchanged.

## Definition and experimental requirements

For RNA module A at time t and MET module B at time u, assemble response vectors
x = [A(context 1, t), ..., A(context C, t)] and
y = [B(context 1, u), ..., B(context C, u)]. MATE calculates:

```
Covariance(t,u) = sum_c [(x_c - mean(x)) (y_c - mean(y))] / (C - 1)
Pearson(t,u)    = sum_c [(x_c - mean(x)) (y_c - mean(y))]
                 / sqrt(sum_c (x_c - mean(x))² sum_c (y_c - mean(y))²)
```

The observations here are **matched experimental contexts**, such as elicitor
treatments, genotypes or perturbations, selected by `--stratify_by`. In reference
mode these are non-reference treatment contexts; responses use the existing
matched-reference mean differences by default. Replicates are averaged within
context and time. The optional `--trajectory_metric effect_size` or
`--replicate_variability` uses the existing standardized responses instead.
Pseudotime/ordered-time contexts use observed module means, as elsewhere in MATE.
The user must choose scientifically comparable contexts and appropriate matched
references. A shared reference may itself introduce dependence among responses.

By default at least **three complete matched contexts** are required. A single
trajectory, pooled contexts (`--stratify_by none`) or single-context pseudotime
analysis cannot use this method: MATE records a skipped status and retains the
existing trajectory analyses. `--cross_time_min_contexts 2` explicitly permits
a two-context diagnostic, but Pearson is then necessarily +1 or -1 for
nonconstant vectors. Three contexts still provide only two centered contrasts;
large scores can be unstable. More interpolated points do not add contexts.

MATE uses one fixed finite panel across **all candidate modules and selected
times in both layers**. An absent context, missing module/context row or
nonfinite response excludes that context from the entire comparison, with the
reason recorded in the status JSON. It does not silently change the context
panel for each molecular pair. Existing trajectory construction may already
exclude metadata groups missing selected time points and prints those exclusions.
Duplicate module/context rows are rejected. Constant vectors have covariance
zero and undefined Pearson; undefined scores receive no rank.

## Time coordinates and rankings

The observed output includes **every** admissible measured RNA-time/MET-time
combination. The default is MET time >= RNA time. `--cross_time_direction both`
also includes MET-leading coordinates. Coordinates are numeric values parsed
from the existing trajectory time labels (including scientific notation or a
consistent optional unit suffix such as `hpi`), in the input time units. There is
no ordinal index fallback or assumption of equally spaced measurements. Convert
mixed unit labels in the metadata to one numeric unit first. For
12, 24 and 48 hours, the six default combinations are:

| RNA time | MET times |
| --- | --- |
| 12 | 12, 24, 48 |
| 24 | 24, 48 |
| 48 | 48 |

Each coordinate combination has a complete RNA x MET covariance matrix and a
separate Pearson matrix. Each receives global and reciprocal rankings across
the **entire** module universe. Separate best-pair tables maximize signed
covariance and signed Pearson independently across admissible coordinates, then
rank those complete best-score matrices. No absolute values, threshold filtering,
composite score or synchronous-first gate is applied to this new method. Thus
an all-negative pair retains its least negative value. The full matrix preserves
its other values for inspection. The existing lag-search policy remains
independent and unchanged.

Scores are rounded to 12 decimal places **only for ranking and best-coordinate
tie decisions**; reported scores retain their computed values. Global rank uses
competition/min rank, with the worst tied rank also reported. Directional ranks
use average ties. Exploratory mutual rank is sqrt(METRankForRNA * RNARankForMET),
with its global rank ordered ascending. This is a separate rank diagnostic,
never a replacement covariance/Pearson score. Best-coordinate ties select the
first ascending RNA time, then ascending MET time, and report a tie count.
Overlapping module memberships remain separate candidates. Repeated pathway
annotations of the same module pair are not independent biological discoveries.

## Optional modeled coordinates

`--cross_time_modeled` adds a separate evaluation of the existing fitted response
curves. It requires `--cross_time_covariance` and continuous trajectory modeling
(`--continuous_trajectory`, or pseudotime mode). The selected existing model is
used without alteration or refitting for covariance. The evaluated coordinates
are the existing output grid, including observed coordinates. Rows carry
`CoordinateBasis=modeled`; `RNAObservedCoordinate` and `METObservedCoordinate`
identify whether each coordinate coincides with a measured time. Even at measured
coordinates these modeled outputs use fitted values, which smoothing models may
not interpolate exactly. The observed output always uses the original means or
effect-size responses, separately.

The observed module and context universe is held fixed for modeled evaluation.
Missing fitted values produce an explicit error rather than a different panel.
A finer grid increases the number of coordinate comparisons, output size and
opportunity to maximize a score; it does not increase independent support. All
compared cells use the same C contexts, rather than a shrinking temporal overlap.
This method compares two chosen response vectors; it does **not** shift and
correlate entire overlapping trajectories. Observed time combinations remain
the primary evidence. Large modeled grids can generate large all-pairs CSVs;
the calculation streams one coordinate matrix at a time.

## Optional local feature diagnostics

Use either `--cross_time_feature_top_n N` or
`--cross_time_feature_pairs selected_pairs.csv`. The latter contains full
`TranscriptModule,MetaboliteModule` IDs. Repeated selected pairs are collapsed;
unknown IDs are rejected. Features are evaluated at the **observed best
covariance coordinates** of each selected module pair, using the same context
panel and input preprocessing. No independent feature time search is performed.
Local gene-to-MET and MET-to-gene ranks are restricted to the found members of
that selected pair; they are not full-transcriptome discovery ranks. Missing
members are not invented; overlapping memberships are retained, and member
indices distinguish any repeated occurrences within a module.

Existing oriented SVD projection weights are recovered from the actual stored
fingerprint and the same feature x sample matrix. No fingerprint is refitted
or reoriented to maximize cross-omics association. The recovery preserves both
unit right singular vectors and the historical unnormalized singleton case.
For linear mean responses, with existing weights a_g and b_m:

```
Cov(module A, module B) = sum_g,m a_g b_m Cov(feature g, feature m)
```

The signed terms can cancel. Their sum and reconstruction residual are exported
and checked numerically; a failed reconstruction raises an error. These weights
include the original SVD orientation and normalization. Reference effect-size
responses apply nonlinear, feature-specific variance denominators, so the linear
covariance decomposition is unavailable: local effect-size feature associations
are still exported, but signed contribution totals remain blank and the status
explains why. Pseudotime profiles remain means even when effect-size transition
labels are selected, so their linear decomposition remains available.

## Interpretation limits

- Covariance retains between-context response magnitude. It may favor strong,
  broadly shared treatment responses; inspect Pearson, reciprocal ranks and
  the underlying responses alongside it. Constant offsets of the entire context
  vector cancel, but context-dependent baselines or reference responses matter.
- Positive covariance means contexts deviate in the same direction from their
  respective context means. It is not proof of induction in both omics layers.
- Negative covariance describes opposing context patterns, not MET-leading
  temporal ordering. Direction comes from MET time minus RNA time.
- Reciprocal ranking does not automatically eliminate common-response hubs.
- Module-level association does not establish an individual enzyme–product
  relationship. Signed projection contributions are neither reaction rates
  nor causal contributions.
- A selected RNA12–MET48 association has a **36-hour observed separation**.
  It is not an experimentally established 36-hour biochemical delay.
- Scores and ranks are not probabilities or significance estimates. Searching
  many coordinates and overlapping modules must inform subsequent validation.

## Regression benchmark

The unchanged matched-Mk1 tomato benchmark contains 385 RNA modules, 45 MET
modules and three fungal/chitin elicitor contexts. DR25 observed mean responses
reproduce the standalone results:

| Pair | Covariance | Global rank | Mutual rank | RNA → MET hours |
| --- | --- | --- | --- | --- |
| RNA8–MET24 | 0.149505 | 1 | 1.000 | 12 → 48 |
| RNA16–MET24 | 0.137269 | 8 | 2.236 | 12 → 48 |
| RNA8–MET11 | 0.142389 | 6 | 1.732 | 12 → 12 |

Tests include the complete candidate universe and 87 unique reference module
pairs covering all retained falcarindiol, THT and HCAA annotations, with frozen
expected covariance/Pearson scores and ranks. The compact fixture contains only
saved module means, not regenerated modules. For a fresh full run, use
`scripts/validate_cross_time_covariance.py` to compare all scores/ranks and all
six time matrices with the independent archive and verify historical checksums.
