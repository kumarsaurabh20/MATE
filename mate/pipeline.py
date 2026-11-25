"""Orchestration of the MATE dual-omics analysis and output files."""

import argparse
import os
from pathlib import Path

import pandas as pd

from . import __version__
from .continuous import build_continuous_trajectories
from .cross_time import (
    modeled_context_panel,
    observed_context_panel,
    run_cross_time_associations,
    validate_cross_time_options,
)
from .cross_time_features import refine_cross_time_features
from .embeddings import (
    prepare_continuous_embedding_table,
    prepare_joint_fingerprint_table,
    run_joint_embedding,
)
from .fingerprints import calculate_fingerprints_for_matrix, prefix_module_ids
from .errors import validate_input_files
from .integration import (
    merge_coherence_into_descriptors,
    module_member_coherence,
    module_member_coherence_pseudotime,
    shared_pattern_tables,
)
from .io import (
    common_sample_columns,
    load_clusters,
    normalize_feature_table,
    read_feature_table,
    read_metadata,
)
from .lag import (
    _validate_lag_search,
    continuous_cross_omics_lag_analysis,
    cross_omics_lag_analysis,
)
from .lag_support import validate_lag_support
from .plotting import (
    plot_continuous_lag_pair_diagnostics,
    plot_lag_pair_diagnostics,
    plot_trajectory_module_counts,
    plot_trajectory_profiles,
)
from .statistics import run_granger_directionality
from .trajectories import (
    calculate_pseudotime_trajectory_descriptors,
    calculate_trajectory_descriptors,
)
from .utils import safe_output_prefix


def run_dual_omics_mode(options: argparse.Namespace) -> None:
    """
    Full MATE dual-omics workflow.

    Transcriptomics and metabolomics are processed independently until their
    module metafingerprints and trajectories have been generated. Integration
    then occurs at the module trajectory/fingerprint level.
    """
    full_output = getattr(options, "full_output", False)
    continuous_enabled = (
        options.continuous_trajectory or options.trajectory_mode == "pseudotime"
    )
    validate_cross_time_options(options, continuous_enabled)
    _validate_lag_search(
        options.lag_search,
        options.synchronous_similarity_threshold,
        options.lag_direction,
    )
    validate_lag_support(
        options.continuous_min_overlap_fraction,
        options.continuous_min_similarity_gain,
        options.continuous_min_observed_support,
        options.continuous_overlap_penalty,
    )
    if not full_output and options.embedding_method == "both":
        raise ValueError("Minimal output requires one --embedding_method: pca, umap or tsne. Use --full_output for 'both'.")
    if not full_output and options.granger:
        raise ValueError("--granger requires --full_output to retain its results and status files.")
    if not full_output and options.continuous_embedding and not continuous_enabled:
        raise ValueError("--continuous_embedding requires --continuous_trajectory or --trajectory_mode pseudotime.")

    validate_input_files(options)
    output_dir = Path(getattr(options, "output_dir", ".")).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_prefix = os.path.join(output_dir, safe_output_prefix(options.outfile))

    print("\n" + "=" * 78)
    print(f"MATE v{__version__}")
    print("=" * 78)
    print(f"Output directory: {output_dir.resolve()}")
    print(f"Output mode: {'full' if full_output else 'minimal (use --full_output for all exports)'}")
    print("Transcriptomics and metabolomics modules are calculated independently.")

    if options.trajectory_mode == "reference":
        if not str(options.reference_condition).strip():
            raise ValueError(
                "--reference_condition is required when --trajectory_mode reference."
            )
        print(
            f"Trajectory mode: reference-aware; each treatment is compared with "
            f"matched reference '{options.reference_condition}' at every selected time point."
        )
    else:
        if str(options.reference_condition).strip():
            print(
                "WARNING: --reference_condition is ignored in "
                "--trajectory_mode pseudotime."
            )
        print(
            "Trajectory mode: pseudotime/ordered-time; module trajectories are "
            "followed directly without a mock/reference condition."
        )
        print(
            "NOTE: MATE uses the supplied chronological/pseudotime ordering; "
            "it does not infer pseudotime from the omics matrices."
        )

    if options.trajectory_mode == "reference":
        if options.trajectory_metric == "delta":
            print("Trajectory values: treatment-minus-reference means; replicates are averaged without variance scaling.")
        else:
            print("Trajectory values: variance-standardized treatment responses; replicate SD affects embeddings and lag scores.")
    else:
        print("Trajectory values: observed timepoint means.")
        if options.trajectory_metric == "effect_size":
            print("Transition classes use variance-standardized adjacent differences; lag profiles remain observed means.")
    print("Transition labels annotate trajectories; they do not filter lag comparisons.")
    print(f"Lag discovery: {options.lag_search}; synchronous threshold={options.synchronous_similarity_threshold:g}; direction={options.lag_direction}.")
    print("Integration occurs after modality-specific trajectories are obtained.\n")

    metadata = read_metadata(options.metadata)

    transcript_df = read_feature_table(options.transcriptomics_table)
    metabolite_df = read_feature_table(options.metabolomics_table)

    transcript_df = normalize_feature_table(
        transcript_df,
        do_zscore=not options.no_zscore,
    )
    metabolite_df = normalize_feature_table(
        metabolite_df,
        do_zscore=not options.no_zscore,
    )

    common_samples = common_sample_columns(
        transcript_df,
        metabolite_df,
        metadata,
    )

    transcript_df = transcript_df[["feature"] + common_samples].copy()
    metabolite_df = metabolite_df[["feature"] + common_samples].copy()

    transcript_clusters = load_clusters(
        options.transcriptomics_db,
        options.decay_rate,
    )
    metabolite_clusters = load_clusters(
        options.metabolomics_db,
        options.decay_rate,
    )

    transcript_clusters = prefix_module_ids(transcript_clusters, "RNA")
    metabolite_clusters = prefix_module_ids(metabolite_clusters, "MET")

    # Core trajectory tables also contain module IDs and members.
    if full_output:
        transcript_clusters.to_csv(f"{output_prefix}_RNA_modules.csv", index=False)
        metabolite_clusters.to_csv(f"{output_prefix}_MET_modules.csv", index=False)

    # ------------------------------
    # Independent fingerprints
    # ------------------------------
    transcript_fp, transcript_missing = calculate_fingerprints_for_matrix(
        transcript_df,
        transcript_clusters,
        desc="Transcriptomics module fingerprints",
    )
    metabolite_fp, metabolite_missing = calculate_fingerprints_for_matrix(
        metabolite_df,
        metabolite_clusters,
        desc="Metabolomics module fingerprints",
    )

    if full_output:
        transcript_fp.to_csv(
            f"{output_prefix}_RNA_global_fingerprints.csv",
            index=False,
        )
        metabolite_fp.to_csv(
            f"{output_prefix}_MET_global_fingerprints.csv",
            index=False,
        )

    if full_output and not transcript_missing.empty:
        transcript_missing.to_csv(
            f"{output_prefix}_RNA_missing_features.csv",
            index=False,
        )
    if full_output and not metabolite_missing.empty:
        metabolite_missing.to_csv(
            f"{output_prefix}_MET_missing_features.csv",
            index=False,
        )

    # ------------------------------
    # Independent trajectories
    # ------------------------------
    if options.trajectory_mode == "reference":
        transcript_desc = calculate_trajectory_descriptors(
            transcript_fp,
            metadata,
            time_column=options.time_column,
            time_values=options.time_values,
            n_timepoints=options.n_timepoints,
            flat_threshold=options.trajectory_flat_threshold,
            stratify_by=options.stratify_by,
            trajectory_metric=options.trajectory_metric,
            effect_size_threshold=options.effect_size_threshold,
            reference_condition=options.reference_condition,
        )
        metabolite_desc = calculate_trajectory_descriptors(
            metabolite_fp,
            metadata,
            time_column=options.time_column,
            time_values=options.time_values,
            n_timepoints=options.n_timepoints,
            flat_threshold=options.trajectory_flat_threshold,
            stratify_by=options.stratify_by,
            trajectory_metric=options.trajectory_metric,
            effect_size_threshold=options.effect_size_threshold,
            reference_condition=options.reference_condition,
        )

        transcript_coherence = module_member_coherence(
            transcript_df,
            transcript_clusters,
            transcript_desc,
            metadata,
            time_column=options.time_column,
            time_values=options.time_values,
            n_timepoints=options.n_timepoints,
            cosine_threshold=options.module_coherence_threshold,
            stratify_by=options.stratify_by,
            reference_condition=options.reference_condition,
            trajectory_metric=options.trajectory_metric,
        )
        metabolite_coherence = module_member_coherence(
            metabolite_df,
            metabolite_clusters,
            metabolite_desc,
            metadata,
            time_column=options.time_column,
            time_values=options.time_values,
            n_timepoints=options.n_timepoints,
            cosine_threshold=options.module_coherence_threshold,
            stratify_by=options.stratify_by,
            reference_condition=options.reference_condition,
            trajectory_metric=options.trajectory_metric,
        )
    else:
        transcript_desc = calculate_pseudotime_trajectory_descriptors(
            transcript_fp,
            metadata,
            time_column=options.time_column,
            time_values=options.time_values,
            n_timepoints=options.n_timepoints,
            flat_threshold=options.trajectory_flat_threshold,
            stratify_by=options.stratify_by,
            trajectory_metric=options.trajectory_metric,
            effect_size_threshold=options.effect_size_threshold,
        )
        metabolite_desc = calculate_pseudotime_trajectory_descriptors(
            metabolite_fp,
            metadata,
            time_column=options.time_column,
            time_values=options.time_values,
            n_timepoints=options.n_timepoints,
            flat_threshold=options.trajectory_flat_threshold,
            stratify_by=options.stratify_by,
            trajectory_metric=options.trajectory_metric,
            effect_size_threshold=options.effect_size_threshold,
        )

        transcript_coherence = module_member_coherence_pseudotime(
            transcript_df,
            transcript_clusters,
            transcript_desc,
            metadata,
            time_column=options.time_column,
            time_values=options.time_values,
            n_timepoints=options.n_timepoints,
            cosine_threshold=options.module_coherence_threshold,
            stratify_by=options.stratify_by,
        )
        metabolite_coherence = module_member_coherence_pseudotime(
            metabolite_df,
            metabolite_clusters,
            metabolite_desc,
            metadata,
            time_column=options.time_column,
            time_values=options.time_values,
            n_timepoints=options.n_timepoints,
            cosine_threshold=options.module_coherence_threshold,
            stratify_by=options.stratify_by,
        )

    transcript_desc = merge_coherence_into_descriptors(
        transcript_desc,
        transcript_coherence,
    )
    metabolite_desc = merge_coherence_into_descriptors(
        metabolite_desc,
        metabolite_coherence,
    )

    transcript_desc.to_csv(
        f"{output_prefix}_RNA_trajectory_descriptors.csv",
        index=False,
    )
    metabolite_desc.to_csv(
        f"{output_prefix}_MET_trajectory_descriptors.csv",
        index=False,
    )

    cross_time_panel = None
    if getattr(options, "cross_time_covariance", False):
        cross_time_panel = observed_context_panel(transcript_desc, metabolite_desc)
        cross_time_best, cross_time_status = run_cross_time_associations(
            cross_time_panel, output_prefix,
            direction=options.cross_time_direction,
            min_contexts=options.cross_time_min_contexts,
        )
        if cross_time_status["Status"] == "complete":
            refine_cross_time_features(
                cross_time_best["covariance"], cross_time_panel,
                transcript_df, metabolite_df, transcript_fp, metabolite_fp,
                metadata, options, output_prefix,
            )

    # Separate trajectory summaries are retained for biological inspection.
    if full_output:
        plot_trajectory_module_counts(
            transcript_desc,
            f"{output_prefix}_RNA",
            plot_format=options.plot_format,
        )
        plot_trajectory_module_counts(
            metabolite_desc,
            f"{output_prefix}_MET",
            plot_format=options.plot_format,
        )
        plot_trajectory_profiles(
            transcript_desc,
            f"{output_prefix}_RNA",
            plot_format=options.plot_format,
        )
        plot_trajectory_profiles(
            metabolite_desc,
            f"{output_prefix}_MET",
            plot_format=options.plot_format,
        )

    # ------------------------------
    # Same-pattern integration
    # ------------------------------
    if full_output:
        shared_pattern_tables(
            transcript_desc,
            metabolite_desc,
            output_prefix,
        )

    # ------------------------------
    # Joint observed embedding
    # ------------------------------
    combined = prepare_joint_fingerprint_table(
        transcript_fp,
        metabolite_fp,
        transcript_desc,
        metabolite_desc,
    )
    if full_output:
        combined.to_csv(
            f"{output_prefix}_joint_module_fingerprints.csv",
            index=False,
        )

    # Full output preserves the historical PCA plus optional nonlinear methods.
    # Minimal output saves exactly the selected method on one trajectory basis.
    if full_output:
        methods = ["pca"]
        if options.embedding_method == "both":
            methods.extend(["umap", "tsne"])
        elif options.embedding_method in {"umap", "tsne"}:
            methods.append(options.embedding_method)
    else:
        methods = ["pca" if options.embedding_method == "none" else options.embedding_method]

    def save_embeddings(frame: pd.DataFrame, embedding_prefix: str) -> None:
        for method in methods:
            try:
                run_joint_embedding(
                    frame,
                    method=method,
                    output_prefix=embedding_prefix,
                    metric=options.embedding_metric,
                    tsne_perplexity=options.tsne_perplexity,
                    umap_neighbors=options.umap_neighbors,
                    umap_min_dist=options.umap_min_dist,
                    color_by=options.embedding_color_by,
                    size_by=options.embedding_size_by,
                    plot_format=options.plot_format,
                )
            except Exception as exc:
                if not full_output or method == "pca":
                    raise
                print(f"WARNING: joint {method} embedding failed: {exc}")

    if full_output or not options.continuous_embedding:
        save_embeddings(combined, output_prefix)

    # ------------------------------
    # Optional continuous-time modelling layer
    # ------------------------------
    continuous_top_pairs = pd.DataFrame()
    if continuous_enabled:
        print("\n" + "-" * 78)
        print(f"MATE v{__version__} continuous-time / pseudotime trajectory reconstruction")
        print("Modelled grid points are representations of fitted curves, not new observations.")
        if options.trajectory_mode == "pseudotime":
            print(
                "Pseudotime mode requires no mock/reference; response-onset fields "
                "that require a biological reference are intentionally left undefined."
            )
        print("-" * 78)

        transcript_cont_long, transcript_cont_desc, transcript_grid = build_continuous_trajectories(
            transcript_fp,
            transcript_desc,
            metadata,
            modality="Transcriptomics",
            time_column=options.time_column,
            time_values=options.time_values,
            n_timepoints=options.n_timepoints,
            stratify_by=options.stratify_by,
            reference_condition=options.reference_condition,
            trajectory_mode=options.trajectory_mode,
            trajectory_metric=options.trajectory_metric,
            flat_threshold=options.trajectory_flat_threshold,
            effect_size_threshold=options.effect_size_threshold,
            trajectory_model=options.trajectory_model,
            grid_step=options.continuous_grid_step,
            n_bootstrap=options.continuous_bootstrap,
            ci_level=options.continuous_ci,
            random_seed=options.continuous_seed,
            gam_min_timepoints=options.gam_min_timepoints,
            gam_splines=options.gam_splines,
            gam_alpha=options.gam_alpha,
        )
        metabolite_cont_long, metabolite_cont_desc, metabolite_grid = build_continuous_trajectories(
            metabolite_fp,
            metabolite_desc,
            metadata,
            modality="Metabolomics",
            time_column=options.time_column,
            time_values=options.time_values,
            n_timepoints=options.n_timepoints,
            stratify_by=options.stratify_by,
            reference_condition=options.reference_condition,
            trajectory_mode=options.trajectory_mode,
            trajectory_metric=options.trajectory_metric,
            flat_threshold=options.trajectory_flat_threshold,
            effect_size_threshold=options.effect_size_threshold,
            trajectory_model=options.trajectory_model,
            grid_step=options.continuous_grid_step,
            n_bootstrap=options.continuous_bootstrap,
            ci_level=options.continuous_ci,
            random_seed=options.continuous_seed + 100003,
            gam_min_timepoints=options.gam_min_timepoints,
            gam_splines=options.gam_splines,
            gam_alpha=options.gam_alpha,
        )

        if full_output:
            transcript_cont_long.to_csv(
                f"{output_prefix}_RNA_continuous_trajectories.csv", index=False
            )
            metabolite_cont_long.to_csv(
                f"{output_prefix}_MET_continuous_trajectories.csv", index=False
            )
            transcript_cont_desc.to_csv(
                f"{output_prefix}_RNA_continuous_descriptors.csv", index=False
            )
            metabolite_cont_desc.to_csv(
                f"{output_prefix}_MET_continuous_descriptors.csv", index=False
            )
            print("Saved continuous descriptor tables for both modalities.")

        if getattr(options, "cross_time_modeled", False):
            modeled_panel = modeled_context_panel(
                transcript_cont_long, metabolite_cont_long, cross_time_panel,
            )
            run_cross_time_associations(
                modeled_panel, output_prefix,
                direction=options.cross_time_direction,
                min_contexts=options.cross_time_min_contexts,
            )

        continuous_all_pairs, continuous_top_pairs = continuous_cross_omics_lag_analysis(
            transcript_cont_long,
            metabolite_cont_long,
            transcript_desc,
            metabolite_desc,
            transcript_cont_desc,
            metabolite_cont_desc,
            output_prefix=output_prefix,
            lag_max=options.continuous_lag_max,
            lag_step=options.continuous_lag_step,
            default_grid_step=options.continuous_grid_step,
            lag_direction=options.lag_direction,
            top_n=options.continuous_top_pairs,
            min_similarity=options.min_lag_similarity,
            save_top_pairs=full_output,
            min_overlap_fraction=options.continuous_min_overlap_fraction,
            min_similarity_gain=options.continuous_min_similarity_gain,
            min_observed_support=options.continuous_min_observed_support,
            overlap_penalty=options.continuous_overlap_penalty,
            save_candidates=full_output,
            search_mode=options.lag_search,
            synchronous_threshold=options.synchronous_similarity_threshold,
        )

        if full_output:
            plot_continuous_lag_pair_diagnostics(
                continuous_top_pairs,
                transcript_cont_long,
                metabolite_cont_long,
                output_prefix=output_prefix,
                top_n=options.continuous_plot_top_n,
                plot_format=options.plot_format,
            )

        if options.continuous_embedding:
            continuous_joint = prepare_continuous_embedding_table(
                transcript_cont_long,
                metabolite_cont_long,
                transcript_desc,
                metabolite_desc,
            )
            if full_output:
                continuous_joint.to_csv(
                    f"{output_prefix}_continuous_joint_trajectories.csv", index=False
                )
            if not continuous_joint.empty:
                save_embeddings(continuous_joint, f"{output_prefix}_continuous")

    # ------------------------------
    # Lag-aware cross-omics analysis
    # ------------------------------
    all_pairs, top_pairs = cross_omics_lag_analysis(
        transcript_desc,
        metabolite_desc,
        output_prefix=output_prefix,
        max_lag_steps=options.max_lag_steps,
        lag_direction=options.lag_direction,
        top_n=options.top_lag_pairs,
        min_similarity=options.min_lag_similarity,
        save_top_pairs=full_output,
        search_mode=options.lag_search,
        synchronous_threshold=options.synchronous_similarity_threshold,
    )

    if full_output:
        plot_lag_pair_diagnostics(
            top_pairs,
            transcript_desc,
            metabolite_desc,
            output_prefix=output_prefix,
            top_n=options.lag_plot_top_n,
            plot_format=options.plot_format,
        )

    # Optional Granger predictive directionality. IMPORTANT: only ORIGINAL
    # measured trajectory points are used; continuous/interpolated grids are excluded.
    if options.granger:
        if options.granger_scope == "all":
            granger_candidates = all_pairs
        elif continuous_enabled and not continuous_top_pairs.empty:
            granger_candidates = continuous_top_pairs.head(options.granger_top_n)
        else:
            granger_candidates = top_pairs.head(options.granger_top_n)

        run_granger_directionality(
            granger_candidates,
            transcript_desc,
            metabolite_desc,
            output_prefix=output_prefix,
            min_real_timepoints=options.granger_min_timepoints,
            max_lag=options.granger_max_lag,
            transform=options.granger_transform,
            scope=options.granger_scope,
            top_n=options.granger_top_n,
        )

    print("\nPaired-omics MATE analysis complete.")
    print(
        "Positive BestLagSteps means the transcriptomics module precedes the "
        "metabolomics module."
    )
    print(
        "Lag-aligned similarity is supporting temporal evidence; it is not "
        "treated as proof of biochemical causality."
    )
    if options.continuous_trajectory:
        print(
            "Continuous-time lags are model-estimated temporal displacements. "
            "They do not increase the number of biological observations."
        )
    if options.granger:
        print(
            "Granger results, when enabled, indicate predictive precedence rather "
            "than biochemical causality."
        )


def main(options: argparse.Namespace) -> None:
    """Run the MATE dual-omics workflow."""
    run_dual_omics_mode(options)
