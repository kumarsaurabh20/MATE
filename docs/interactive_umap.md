# Interactive UMAP views

MATE can generate two standalone, offline HTML visualizations of its joint transcriptomics–metabolomics UMAP embedding:

- **Synchronous view:** highlights cross-omics module relationships using synchronous similarity (`|Lag0Similarity|`).
- **Lag-aware view:** highlights relationships using the best lag-aligned similarity (`|BestLagSimilarity|`).

Both views support module exploration, gene and metabolite searches, and threshold-based highlighting of related modules.

## Live demo

Explore the [interactive UMAP demo](https://kaawtar.github.io/MATE-public/demo/):

- [Synchronous view](https://kaawtar.github.io/MATE-public/demo/synchronous.html)
- [Lag-aware view](https://kaawtar.github.io/MATE-public/demo/lag-aware.html)

The demo uses illustrative data generated from the bundled Falcarindiol-style example.

## Installation

Install the optional dependencies:

```bash
pip install -e ".[interactive,umap]"
```

This installs Plotly and UMAP support.

## Generate views during a MATE run

Add `--interactive_umap` to your usual MATE command:

```bash
python -m mate \
  --transcriptomics_table transcriptomics.csv \
  --metabolomics_table metabolomics.csv \
  --transcriptomics_db transcriptomics_modules.sqlite \
  --metabolomics_db metabolomics_modules.sqlite \
  --interactive_umap
```

The option automatically enables UMAP if it is not already selected.

MATE writes two standalone HTML files using the run's output prefix:

- `<prefix>_interactive_umap_synchronous.html`
- `<prefix>_interactive_umap_lag_aware.html`

## Generate views from an existing run

You can generate the interactive views from existing MATE output files without rerunning the analysis:

```bash
python -m mate.interactive_umap --prefix MATE
```

Replace `MATE` with the output prefix of your existing run.

The generator locates the UMAP coordinates and, when available, loads the trajectory descriptors, module membership tables, and cross-omics lag-pair results.

To specify the UMAP coordinates explicitly:

```bash
python -m mate.interactive_umap \
  --prefix MATE \
  --umap_csv path/to/umap_coordinates.csv
```

## Similarity thresholds

Both viewers use a default similarity threshold of `0.50`.

You can customize them independently during a MATE run:

```bash
python -m mate \
  --transcriptomics_table transcriptomics.csv \
  --metabolomics_table metabolomics.csv \
  --transcriptomics_db transcriptomics_modules.sqlite \
  --metabolomics_db metabolomics_modules.sqlite \
  --interactive_umap \
  --umap_sync_threshold 0.60 \
  --umap_lag_threshold 0.70
```

For an existing run:

```bash
python -m mate.interactive_umap \
  --prefix MATE \
  --umap_sync_threshold 0.60 \
  --umap_lag_threshold 0.70
```

Thresholds must be between 0 and 1.

## Open the visualizations

Open either generated HTML file in a modern web browser (Chrome, Firefox, or Edge).

The generated files are self-contained and can be viewed offline. No running Python server is required.

## Live demo

Explore the two views using the bundled illustrative example:

- [Synchronous UMAP](demo/synchronous.html)
- [Lag-aware UMAP](demo/lag-aware.html)

[Return to the demo landing page](demo/index.html).

**Note:** The bundled demo uses illustrative Falcarindiol-style example data. It is provided to demonstrate the visualization interface and should not be interpreted as new experimental findings or biological validation.