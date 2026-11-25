# Synthetic example

This directory demonstrates the requested falcarindiol example layout using
**synthetic data**. It contains no measured falcarindiol data, validated pathway
assignments, or real gene/metabolite identifiers.

## Inputs

| File | Contents |
| --- | --- |
| `metadata_example.csv` | Mock and Treatment conditions at 12, 24, and 48 hours, with three replicates per condition/time: 18 samples. |
| `transcriptomics_example.csv` | Six synthetic transcript features measured in those samples. |
| `metabolomics_example.csv` | Six synthetic metabolite features measured in those samples. |
| `transcriptomics_modules.csv` | Three predefined transcript modules, each containing two features. |
| `metabolomics_modules.csv` | Three independent metabolite modules, each containing two features. |

The values use simple rising, falling, and peaked response profiles with small
replicate variation (NumPy random seed 42). They demonstrate file formats and
exercise the workflow; they do not model a particular biological experiment.
Module definitions are supplied as readable CSV files. The runner creates the
two SQLite databases required by MATE, with a `clone_DR_25` table in each.

## Run

From the repository root, install and run:

```bash
python -m pip install -r requirements.txt
python examples/falcarindiol/run_example.py
```

Outputs and generated databases go to `examples/falcarindiol/results/`, which is
ignored by Git. Rerunning replaces the demo tables and outputs in that directory.

To include continuous fitting and choose a different output directory:

```bash
python examples/falcarindiol/run_example.py --continuous --output-dir /tmp/mate-example
```

The example selects PCA with `--embedding_method pca`. The optional continuous demonstration uses linear interpolation
and 20 bootstrap resamples for a quick run. The example therefore also works
with the minimal installation, `python -m pip install -e .`.

Mean treatment-minus-mock responses are used by default. To demonstrate the
optional variance-standardized response instead, run:

```bash
python examples/falcarindiol/run_example.py --replicate-variability \
  --output-dir examples/falcarindiol/results/variance_standardized
```

The equivalent MATE option is `--trajectory_metric effect_size` or
`--replicate_variability`. This changes the response values used for lag analysis
as well as their transition labels.

The default output mode saves only all-pairs lag tables, RNA/MET trajectory
descriptors, and one embedding coordinate CSV/figure. Add
`--full-output` to the runner (or `--full_output` to MATE directly) to also
save intermediate tables, pattern summaries, fitted curves, and individual
lag-pair diagnostic plots:

```bash
python examples/falcarindiol/run_example.py --continuous --full-output \
  --output-dir examples/falcarindiol/results/continuous_full
```

The runner invokes the `MATE_v0_1.py` launcher. For custom analyses,
use `python -m mate --help` and supply your own feature tables, metadata, and
module databases. MATE's `--outfile` is a filename prefix; `--output_dir`
selects an output directory and creates it if needed. Without `--output_dir`,
outputs are written in the current working directory. The runner sets that
directory for you.

## Inspect the results

Start with `example_cross_omics_lag_all_pairs.csv` and the
`example_joint_pca_embedding.csv`/`.png` module representation. With
`--continuous`, also inspect `example_continuous_lag_all_pairs.csv`; that demo
selects the fitted-curve embedding, named
`example_continuous_joint_pca_embedding.csv`/`.png`.

With `--full-output`, continuous descriptors, ranked pairs, observed and continuous
embeddings, fitted-curve tables, QC reports, and diagnostic plots are also saved.

See the [output column guide](../../docs/output_columns.md) and
[workflow diagram](../../docs/workflow.png).
