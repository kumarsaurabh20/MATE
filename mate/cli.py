"""Command-line arguments and entry point for MATE."""

import argparse
import sqlite3
import sys
from typing import List, Optional

from . import __version__


def get_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            f"MATE v{__version__}: Multi-omics Analysis through Trajectory Embeddings. "
            "Processes transcriptomics and metabolomics modules independently, "
            "then integrates their temporal behavior."
        )
    )
    parser.add_argument("--version", action="version", version=f"MATE v{__version__}")

    # Required dual-omics inputs
    parser.add_argument(
        "--transcriptomics_table",
        required=True,
        help="Transcriptomics feature table: feature/gene IDs in first column, samples in remaining columns."
    )
    parser.add_argument(
        "--metabolomics_table",
        required=True,
        help="Metabolomics feature table: feature/metabolite IDs in first column, samples in remaining columns."
    )
    parser.add_argument(
        "--transcriptomics_db",
        required=True,
        help="SQLite database containing independently derived transcriptomics modules."
    )
    parser.add_argument(
        "--metabolomics_db",
        required=True,
        help="SQLite database containing independently derived metabolomics modules."
    )
    parser.add_argument(
        "-m", "--metadata",
        required=True,
        help="Metadata CSV containing sample and time/timepoint columns."
    )

    # General
    parser.add_argument(
        "--debug", action="store_true",
        help="Show the full traceback for input, configuration, and file access errors."
    )
    parser.add_argument("-o", "--outfile", default="MATE", help="Output filename prefix. Default: MATE.")
    parser.add_argument(
        "--output_dir", "--outdir", "--output-dir", default=".",
        help="Directory for analysis outputs; created if needed. Default: current directory."
    )
    parser.add_argument(
        "--full_output", "--full-output", action="store_true",
        help=(
            "Save all intermediate tables, pattern summaries, and per-pair diagnostic plots "
            "for any experimental design. "
            "By default, save only all-pairs lag tables, RNA/MET trajectory descriptors, "
            "and one selected embedding table/figure."
        )
    )
    parser.add_argument(
        "-dr", "--decay_rate", default=25, type=int,
        help="Decay rate used to select DR_<value> module tables. Default: 25."
    )
    parser.add_argument(
        "--no_zscore", action="store_true",
        help="Do not row-wise z-score features before metafingerprint calculation."
    )
    parser.add_argument(
        "--plot_format", default="png", choices=["png", "pdf", "svg"],
        help="Plot format. Default: png."
    )

    # Trajectories
    parser.add_argument(
        "--n_timepoints", default=0, type=int,
        help="Number of ordered measured time points. Minimum 2. Default 0 uses all resolved points."
    )
    parser.add_argument(
        "--time_values", default="",
        help="Comma-separated ordered time values, e.g. '12,24,48'."
    )
    parser.add_argument(
        "--time_column", default="",
        help="Metadata time column. If omitted, MATE tries time/timepoint/dpi."
    )
    parser.add_argument(
        "--trajectory_flat_threshold", default=0.10, type=float,
        help=("Absolute mean-response change at or below which a transition is FLAT. "
              "Affects labels, not lag similarity. Use 0 to label every nonzero change. Default: 0.10.")
    )

    parser.add_argument(
        "--stratify_by",
        default="condition",
        help=(
            "Metadata column used to calculate separate trajectories for each "
            "experimental condition/treatment. Default: condition. Use 'none' "
            "to reproduce pooled trajectories."
        )
    )

    parser.add_argument(
        "--trajectory_mode",
        default="reference",
        choices=["reference", "pseudotime"],
        help=(
            "Trajectory design. 'reference' calculates treatment responses relative "
            "to a matched mock/reference at each time point. 'pseudotime' follows "
            "module fingerprints directly along the ordered time/pseudotime axis and "
            "does not require a mock/reference. Default: reference."
        )
    )

    parser.add_argument(
        "--reference_condition",
        default="",
        help=(
            "Value in --stratify_by identifying the matched reference/mock "
            "condition, e.g. MK, Mock, Control. Required only when "
            "--trajectory_mode reference."
        )
    )
    response_metric = parser.add_mutually_exclusive_group()
    response_metric.add_argument(
        "--trajectory_metric",
        default="delta",
        choices=["delta", "effect_size"],
        help=(
            "Trajectory response statistic. Default 'delta' averages replicates and, "
            "in reference mode, subtracts the matched reference mean at each time. "
            "'effect_size' additionally divides those responses by pooled replicate SD, "
            "changing trajectories, embeddings and lag scores. In pseudotime mode, "
            "profiles always use timepoint means; this option controls transition statistics."
        )
    )
    response_metric.add_argument(
        "--replicate_variability", "--replicate-variability",
        dest="trajectory_metric", action="store_const", const="effect_size",
        help=("Opt in to variance-standardized responses, equivalent to "
              "--trajectory_metric effect_size. Cannot be combined with --trajectory_metric.")
    )
    parser.add_argument(
        "--effect_size_threshold",
        default=0.50,
        type=float,
        help=(
            "Absolute standardized effect-size threshold for UP/DOWN classification "
            "when --trajectory_metric effect_size. Default: 0.50."
        )
    )

    # Continuous-time trajectory reconstruction
    parser.add_argument(
        "--continuous_trajectory", action="store_true",
        help=(
            "Enable model-assisted continuous-time reconstruction after the "
            "reference-aware observed trajectory has been calculated."
        )
    )
    parser.add_argument(
        "--trajectory_model", default="auto",
        choices=["auto", "linear", "pchip", "gam"],
        help=(
            "Continuous trajectory model. auto uses linear for <=4 measured "
            "time points and a low-complexity GAM for >=5. Default: auto."
        )
    )
    parser.add_argument(
        "--continuous_grid_step", default=3.0, type=float,
        help=(
            "Spacing of the modelled temporal grid in the same units as metadata "
            "time values. Default: 3.0."
        )
    )
    parser.add_argument(
        "--continuous_bootstrap", default=200, type=int,
        help=(
            "Number of replicate bootstrap resamples used for uncertainty bands. "
            "Set 0 to disable. Default: 200."
        )
    )
    parser.add_argument(
        "--continuous_ci", default=0.95, type=float,
        help="Bootstrap confidence level for continuous trajectories. Default: 0.95."
    )
    parser.add_argument(
        "--continuous_seed", default=42, type=int,
        help="Random seed for replicate bootstrap. Default: 42."
    )
    parser.add_argument(
        "--gam_min_timepoints", default=5, type=int,
        help=(
            "Minimum number of REAL measured time points required for GAM fitting. "
            "Default: 5."
        )
    )
    parser.add_argument(
        "--gam_splines", default=4, type=int,
        help="Spline basis size for GAM trajectories. Default: 4."
    )
    parser.add_argument(
        "--gam_alpha", default=1.0, type=float,
        help="GAM smoothness penalty. Larger values produce smoother curves. Default: 1.0."
    )
    parser.add_argument(
        "--continuous_lag_max", default=None, type=float,
        help=(
            "Maximum continuous lag to test in time units. Default is half the "
            "observed temporal span."
        )
    )
    parser.add_argument(
        "--continuous_lag_step", default=None, type=float,
        help=(
            "Lag search increment in time units. Default uses --continuous_grid_step."
        )
    )
    parser.add_argument(
        "--continuous_top_pairs", default=50, type=int,
        help="Number of top continuous-time RNA-MET pairs to save. Default: 50."
    )
    parser.add_argument(
        "--continuous_min_overlap_fraction", default=0.70, type=float,
        help="Minimum retained temporal duration for a supported nonzero lag. Default: 0.70."
    )
    parser.add_argument(
        "--continuous_min_similarity_gain", default=0.05, type=float,
        help="Minimum improvement over full-window lag zero for a supported lag. Default: 0.05."
    )
    parser.add_argument(
        "--continuous_min_observed_support", default=4, type=int,
        help="Minimum distinct observed time positions retained in EACH omics layer. Default: 4."
    )
    parser.add_argument(
        "--continuous_overlap_penalty", default=0.0, type=float,
        help="Optional additive overlap penalty strength; 0 selects filtering only. Default: 0."
    )
    parser.add_argument(
        "--continuous_plot_top_n", default=12, type=int,
        help="Number of top continuous-time lag pairs to plot. Default: 12."
    )
    parser.add_argument(
        "--continuous_embedding", action="store_true",
        help=(
            "Embed the modelled curves on the regular temporal grid. In minimal "
            "mode this replaces the observed embedding; full output also retains the observed embedding."
        )
    )

    # Optional predictive directionality for genuinely dense measured time courses.
    parser.add_argument(
        "--granger", action="store_true",
        help=(
            "Run optional Granger predictive-direction tests on ORIGINAL measured "
            "time points only. Interpolated points are never used as observations. "
            "Requires --full_output to save results."
        )
    )
    parser.add_argument(
        "--granger_min_timepoints", default=12, type=int,
        help=(
            "Minimum number of REAL measured time points required before Granger "
            "analysis is allowed. Default: 12."
        )
    )
    parser.add_argument(
        "--granger_max_lag", default=1, type=int,
        help="Maximum autoregressive lag order for Granger tests. Default: 1."
    )
    parser.add_argument(
        "--granger_transform", default="difference",
        choices=["none", "difference"],
        help=(
            "Transformation applied to observed trajectories before Granger tests. "
            "Default: first difference."
        )
    )
    parser.add_argument(
        "--granger_scope", default="top", choices=["top", "all"],
        help=(
            "Run Granger tests on top lag candidates or all RNA-MET pairs. "
            "Default: top."
        )
    )
    parser.add_argument(
        "--granger_top_n", default=100, type=int,
        help="Maximum candidate pairs used when --granger_scope top. Default: 100."
    )

    # Joint embeddings
    parser.add_argument(
        "--embedding_method", default="umap",
        choices=["pca", "umap", "tsne", "none", "both"],
        help=(
            "Select the main embedding: pca, umap or tsne. 'none' is a legacy alias "
            "for pca. 'both' requires --full_output. Full output also retains PCA. Default: umap."
        )
    )
    parser.add_argument(
        "--embedding_metric", default="euclidean",
        help="Distance metric for UMAP/t-SNE and related analyses. Default: euclidean."
    )
    parser.add_argument(
        "--embedding_color_by", default="Pattern",
        help="Annotation used to color joint embeddings. Default: Pattern."
    )
    parser.add_argument(
        "--embedding_size_by", default="DynamicRange",
        help="Descriptor used to scale point size. Default: DynamicRange."
    )
    parser.add_argument("--tsne_perplexity", default=30.0, type=float)
    parser.add_argument("--umap_neighbors", default=15, type=int)
    parser.add_argument("--umap_min_dist", default=0.10, type=float)

    # Lag-aware cross-omics comparison
    parser.add_argument(
        "--max_lag_steps", default=2, type=int,
        help="Maximum discrete timepoint shift tested. Positive lag means transcriptomics leads."
    )
    parser.add_argument(
        "--lag_direction", default="transcript_leads",
        choices=["transcript_leads", "both"],
        help="Default: lag 0 and positive RNA-leading lags. Use 'both' to also test metabolite-leading lags."
    )
    parser.add_argument(
        "--lag_search", default="synchronous_first", choices=["synchronous_first", "exhaustive"],
        help=("Default: retain a sufficiently positive synchronous association before searching lags. "
              "Use 'exhaustive' to evaluate every configured lag for every module pair.")
    )
    parser.add_argument(
        "--synchronous_similarity_threshold", default=0.80, type=float,
        help="Positive similarity sufficient to retain lag zero in synchronous-first mode. Default: 0.80."
    )
    parser.add_argument("--top_lag_pairs", default=50, type=int)
    parser.add_argument("--lag_plot_top_n", default=12, type=int)
    parser.add_argument("--min_lag_similarity", default=0.0, type=float)

    # Complementary associations across matched experimental contexts
    parser.add_argument(
        "--cross_time_covariance", action="store_true",
        help="Add observed cross-time covariance and Pearson across matched contexts from --stratify_by. Off by default."
    )
    parser.add_argument(
        "--cross_time_direction", choices=["transcript_leads", "both"], default="transcript_leads",
        help="Cross-time coordinate search: MET time >= RNA time by default; 'both' includes MET-leading coordinates."
    )
    parser.add_argument(
        "--cross_time_min_contexts", type=int, default=3,
        help="Minimum complete matched contexts for covariance (default 3; minimum 2). Replicates and interpolated positions are not contexts."
    )
    parser.add_argument(
        "--cross_time_modeled", action="store_true",
        help="Also export cross-time covariance on existing fitted trajectories; requires continuous modelling and --cross_time_covariance."
    )
    refinement = parser.add_mutually_exclusive_group()
    refinement.add_argument(
        "--cross_time_feature_top_n", type=int, default=0,
        help="Refine this many highest observed covariance module pairs at feature level (default 0)."
    )
    refinement.add_argument(
        "--cross_time_feature_pairs", default="",
        help="Refine selected observed pairs from a CSV with TranscriptModule and MetaboliteModule columns."
    )

    # Module coherence
    parser.add_argument(
        "--module_coherence_threshold", default=0.50, type=float,
        help="Cosine threshold for fraction of module members agreeing with module trajectory."
    )

    return parser.parse_args(argv)


def run() -> None:
    """Parse the command line and run the analysis."""
    options = get_args()

    try:
        # Diagnose path typos before importing plotting/scientific backends.
        from .errors import validate_input_files

        validate_input_files(options)
        from .pipeline import main

        main(options)
    except (ValueError, OSError, sqlite3.Error, ImportError) as exc:
        if options.debug:
            raise
        print(f"MATE error: {exc}", file=sys.stderr)
        print("Use --debug to show the full traceback.", file=sys.stderr)
        raise SystemExit(2) from None
