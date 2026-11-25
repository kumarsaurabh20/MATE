# MATE v0.1 example commands

Run these commands from the MATE repository root unless stated otherwise.
The bundled falcarindiol-layout example uses **synthetic data** and predefined
modules; it contains no experimental falcarindiol measurements.

## Install with Conda

```bash
conda env create -f environment.yml
conda activate mate
python -m mate --help
```

The environment uses Python 3.11 and installs MATE in editable mode, including
UMAP, statsmodels, and pytest. It reads dependency definitions from
`pyproject.toml`. The environment file is a portable installation recipe, not a
fully pinned lockfile.

To update an existing `mate` environment after pulling changes:

```bash
conda env update -n mate -f environment.yml
conda activate mate
```

## Install with pip

In an existing Python environment:

```bash
python -m pip install -r requirements.txt
python -m mate --help
```

For development and regression tests, include the development extra:

```bash
python -m pip install -e ".[umap,stats,dev]"
python -m pytest -q
```

## Run the bundled reference-mode example

```bash
python examples/falcarindiol/run_example.py
```

This creates two SQLite module databases in `examples/falcarindiol/results/`
and runs the reference-aware analysis against the `Mock` condition. PCA is
selected explicitly; UMAP and t-SNE are not requested for this quick example.

## Include continuous trajectories

```bash
python examples/falcarindiol/run_example.py \
  --continuous \
  --output-dir examples/falcarindiol/results/continuous
```

This uses linear interpolation and 20 replicate-bootstrap resamples, plus a
second PCA of the fitted curves. The settings keep the demonstration small.
Outputs in different directories are kept separate; rerunning in the same
directory replaces the corresponding demo outputs and module tables.

## Use the command-line interface directly

First run the bundled reference example above to create its module databases.
Then set the following paths **from the repository root**:

```bash
mate_repo="$PWD"
mate_data="$mate_repo/examples/falcarindiol"
mate_results="$mate_data/results"
```

The commands below write each analysis into its own directory using
`--output_dir`. MATE creates missing directories automatically and keeps input
paths relative to your current working directory. `--outfile` is a filename
prefix, not a path. Without `--output_dir`, outputs go to the current directory.

For all supported experimental designs, runs default to only the complete discrete lag table, the complete continuous
lag table when fitting runs, RNA/MET trajectory descriptors, and one selected
embedding CSV/figure. Select
`--embedding_method pca`, `umap`, or `tsne`; the default is UMAP. Add
`--continuous_embedding` to use fitted trajectories for that single embedding.
Add `--full_output` to also save continuous descriptors, ranked pairs, QC, pattern summaries,
fitted curves, and per-pair plots. Granger analysis requires full output.
The alias `--full-output` is also accepted. See the
[output-mode table](output_columns.md#output-modes) for the complete list.

For example, the bundled runner can produce full continuous outputs with:

```bash
python examples/falcarindiol/run_example.py --continuous --full-output \
  --output-dir examples/falcarindiol/results/continuous_full
```

### Reference-aware trajectories

The default `--trajectory_metric delta` averages replicates and subtracts the
matched reference mean at each time point. The resulting mean-response profile
is used for patterns, embeddings, continuous curves and lag comparisons.

```bash
python -m mate \
  --transcriptomics_table "$mate_data/transcriptomics_example.csv" \
  --metabolomics_table "$mate_data/metabolomics_example.csv" \
  --transcriptomics_db "$mate_results/transcriptomics_modules.sqlite" \
  --metabolomics_db "$mate_results/metabolomics_modules.sqlite" \
  --metadata "$mate_data/metadata_example.csv" \
  --trajectory_mode reference --reference_condition Mock \
  --stratify_by condition --time_values "12,24,48" \
  --embedding_method pca --max_lag_steps 1 --lag_plot_top_n 3 \
  --output_dir "$mate_results/reference_cli" --outfile reference
```

To opt in to responses divided by pooled replicate SD, add:

```text
--replicate_variability --effect_size_threshold 0.5
```

`--replicate-variability` and `--trajectory_metric effect_size` select the same
behavior. The variability flag and `--trajectory_metric` are mutually exclusive.
Explicit `effect_size` also reproduces the earlier default for historical runs.
In reference mode the choice changes the numerical trajectories and their lag
scores, not just their UP/DOWN labels. With `delta`, labels use
`--trajectory_flat_threshold` (default 0.1, in module fingerprint units); set it
to 0 to label every nonzero mean change. Labels do not gate lag comparisons.

The default search is synchronous-first with positive threshold 0.80, followed
by RNA-leading lag evaluation when that threshold is not reached. To set these
choices explicitly, add:

```text
--lag_search synchronous_first --synchronous_similarity_threshold 0.80
--lag_direction transcript_leads
```

Use `--lag_search exhaustive --lag_direction both` for all configured shifts in
both directions. Positive lag always means RNA precedes MET. A discrete shift
needs at least three aligned measured positions; with three original times,
nonzero discrete shifts are undefined rather than scored using two points.

For reference-aware continuous fitting, add these options to that command
(or use the bundled continuous example):

```text
--continuous_trajectory --continuous_embedding
--trajectory_model linear --continuous_bootstrap 20
--continuous_grid_step 3 --continuous_lag_max 12 --continuous_lag_step 3
```

Continuous lag support defaults apply in every design. To specify them explicitly:

```bash
--continuous_min_overlap_fraction 0.70 \
--continuous_min_similarity_gain 0.05 \
--continuous_min_observed_support 4 \
--continuous_overlap_penalty 0
```

These are screening thresholds, not statistical significance. A sparse series
may have no supported nonzero lag; this does not establish synchrony. Raw
optima remain in the all-pairs CSV. The [method guide](overlap_aware_lags.md)
explains the supported ranking, optional audit tables, and calibration benchmark.

For tomato's 12/24/48-hour design, `--continuous_lag_max 12` limits model
exploration to delays of 12 hours. To inspect longer alignments, increase it
(for example to 36 with step 3). The +36 endpoint has zero overlap and no score.
The default coverage and observed-support rules remain separate from raw model
exploration; three observed times cannot satisfy the default requirement of four
measured positions per layer. No additional measurements are created by interpolation.

### Reference-free ordered trajectories

```bash
python -m mate \
  --transcriptomics_table "$mate_data/transcriptomics_example.csv" \
  --metabolomics_table "$mate_data/metabolomics_example.csv" \
  --transcriptomics_db "$mate_results/transcriptomics_modules.sqlite" \
  --metabolomics_db "$mate_results/metabolomics_modules.sqlite" \
  --metadata "$mate_data/metadata_example.csv" \
  --trajectory_mode pseudotime --stratify_by condition \
  --time_values "12,24,48" --trajectory_model linear \
  --continuous_bootstrap 20 --continuous_grid_step 3 \
  --continuous_lag_max 12 --continuous_lag_step 3 \
  --continuous_plot_top_n 3 --embedding_method pca \
  --max_lag_steps 1 --lag_plot_top_n 3 \
  --output_dir "$mate_results/pseudotime_cli" --outfile pseudotime
```

Here `Mock` and `Treatment` are each analyzed as their own ordered series.
No reference subtraction occurs. This demonstrates the interface; MATE follows
the supplied time ordering and does not infer pseudotime from these tables.
Pseudotime profiles always use observed timepoint means. The optional
`--replicate_variability` changes only adjacent transition statistics in this
mode, without variance-scaling those lag profiles.

To select a nonlinear embedding, replace `--embedding_method pca` with `umap`
or `tsne`; UMAP requires the corresponding optional dependency. Use
`--full_output --embedding_method both` for PCA, UMAP, and t-SNE together.

For your own data, replace the five input paths and the condition/time labels.
Consult the [input example](../examples/falcarindiol/README.md) and
[output column guide](output_columns.md) for formats and interpretations.

## Script launcher and installed command

These entry points accept the same analysis arguments:

```bash
python MATE_v0_1.py --help
python -m mate --help
mate --help
```

The versioned script command is run from the repository root. The package and
installed command can be used from any directory after installation.

Check the installed version with `python -m mate --version` or `mate --version`.

## Input errors and troubleshooting

MATE checks all five input paths before starting the analysis or creating the
output directory. Missing, unreadable, empty, or directory paths produce a
concise error identifying the corresponding command-line argument. Nearby
filenames are suggested for common typos such as `.csv.csv`; correct the command
and rerun. Relative paths are resolved from the directory where you invoke MATE.
SQLite module databases are opened read-only.

Empty or malformed CSV tables, invalid SQLite databases, configuration errors,
and file access failures stop the command with an error on standard error and a
nonzero exit status. Required inputs are never skipped. Add `--debug` to your
analysis command to see the full traceback when troubleshooting. Unexpected
internal errors retain their traceback.

## Cross-time covariance across matched contexts

Add `--cross_time_covariance` to an existing paired-omics command. It uses the
contexts selected by `--stratify_by`; at least three complete non-reference
contexts are required by default. Existing trajectory/lag outputs are retained.
For the matched-Mk1 fungal/chitin tomato experiment (run from the repository):

```bash
python -m mate \
  --transcriptomics_table data_tomato/jeon2020_fungal_transcriptomics_feature_zscaled_filtered.csv \
  --metabolomics_table data_tomato/jeon2020_fungal_metabolomics_feature_zscaled.csv \
  --transcriptomics_db data_tomato/tomato_coex.sqlite \
  --metabolomics_db data_tomato/tomato_coabun.sqlite \
  --metadata data_tomato/validation_2026-11-25/sources/metadata_Mk1.csv \
  --trajectory_mode reference --reference_condition MK \
  --time_column time --time_values 12,24,48 --stratify_by condition \
  --trajectory_metric delta --decay_rate 25 \
  --cross_time_covariance --embedding_method pca \
  --outfile Mk1_covariance --output_dir data_tomato/results_covariance
```

This preserves the six measured time combinations, including RNA12–MET48.
The default direction is synchronous/RNA-leading. Add
`--cross_time_direction both` to evaluate both temporal orders. This option is
independent of `--lag_direction` and `--lag_search` in the existing trajectory
comparison. `--cross_time_min_contexts 2` permits a two-context diagnostic only;
Pearson then degenerates to ±1 for nonconstant vectors.

Optional feature refinement uses either `--cross_time_feature_top_n 10` or
`--cross_time_feature_pairs selected_pairs.csv`. Example selected-pair CSV:

```csv
TranscriptModule,MetaboliteModule
RNA::cluster008_DR_25_8,MET::cluster024_DR_25_24
RNA::cluster016_DR_25_16,MET::cluster024_DR_25_24
RNA::cluster008_DR_25_8,MET::cluster011_DR_25_11
```

To additionally evaluate the existing modeled curves, add:

```text
--continuous_trajectory --trajectory_model linear --continuous_grid_step 3 --cross_time_modeled
```

Observed and modeled matrices remain separate. Interpolated positions do not
increase the number of matched contexts. A selected 12→48 coordinate pair
reports 36 hours of observed separation, not an identified biochemical delay.
See [the method guide](cross_time_covariance.md) for limitations and ranking rules.

To verify a fresh matched-Mk1 run against the completed standalone analysis:

```bash
python scripts/validate_cross_time_covariance.py \
  --results_prefix data_tomato/results_covariance/Mk1_covariance \
  --output_dir data_tomato/results_covariance/verification
```

Include selected feature refinement in that MATE run to also verify its signed
contribution decomposition. The verification script reads the historical audit
files and checksums without changing them.
