"""Optional local feature diagnostics using existing module projections."""

import numpy as np
import pandas as pd

from .cross_time import (
    context_associations,
    numeric_time_coordinates,
    read_selected_pairs,
    reciprocal_ranks,
)
from .fingerprints import build_feature_lookup, extract_cluster_matrix
from .trajectories import (
    fingerprint_sample_columns,
    resolve_stratify_column,
    resolve_time_column,
    standardized_mean_difference,
)


def recover_existing_projection(feature_df, fingerprint, sample_columns):
    """Recover oriented linear weights from the existing vector, without refitting SVD.

    For the stored right singular vector v, a = (Xv)(v'v)/((Xv)'(Xv)).
    This also preserves the historical unnormalized singleton fingerprint.
    """
    _, extracted, _ = extract_cluster_matrix(
        fingerprint, build_feature_lookup(feature_df)
    )
    if extracted.empty:
        raise ValueError(f"No member features available for {fingerprint['ID']}.")
    x = np.nan_to_num(
        extracted[sample_columns].to_numpy(float), nan=0, posinf=0, neginf=0
    )
    v = fingerprint[sample_columns].to_numpy(float)
    q = x @ v
    if not np.isfinite(v).all() or float(q @ q) <= 0:
        raise ValueError(
            f"Cannot recover the existing projection for {fingerprint['ID']}."
        )
    weights = q * float(v @ v) / float(q @ q)
    residual = float(np.max(np.abs(weights @ x - v)))
    if not np.allclose(weights @ x, v, rtol=1e-9, atol=1e-11):
        raise ValueError(
            f"Existing projection does not reconstruct {fingerprint['ID']} (max error {residual:g})."
        )
    return extracted.feature.astype(str).tolist(), x, weights, residual


def _feature_responses(x, samples, metadata, contexts, time, options):
    md = metadata.copy()
    time_col = resolve_time_column(md, options.time_column)
    stratify_col = resolve_stratify_column(md, options.stratify_by)
    if stratify_col is None:
        raise ValueError("Feature cross-time refinement requires matched contexts.")
    md["sample"] = md["sample"].astype(str).str.strip()
    md[stratify_col] = md[stratify_col].astype(str).str.strip()
    labels = md[time_col].astype(str).str.strip().unique().tolist()
    numeric = numeric_time_coordinates(labels)
    selected = [
        label
        for label, value in zip(labels, numeric)
        if np.isclose(value, time, rtol=0, atol=1e-9)
    ]
    if len(selected) != 1:
        raise ValueError(
            f"Feature refinement cannot uniquely map time {time} to metadata labels."
        )
    md = md.loc[md[time_col].astype(str).str.strip() == selected[0]]
    sample_index = {str(s): i for i, s in enumerate(samples)}

    def group_values(context):
        names = md.loc[md[stratify_col] == str(context), "sample"].tolist()
        indices = [sample_index[s] for s in names if s in sample_index]
        if not indices:
            raise ValueError(
                f"Missing samples for feature refinement context {context} at {time}."
            )
        return x[:, indices]

    profiles = []
    for ctx in contexts:
        tr = group_values(ctx)
        if options.trajectory_mode == "reference":
            ref = group_values(options.reference_condition)
            if options.trajectory_metric == "effect_size":
                profile = np.array(
                    [standardized_mean_difference(a, b) for a, b in zip(ref, tr)]
                )
            else:
                profile = tr.mean(axis=1) - ref.mean(axis=1)
        else:
            profile = tr.mean(axis=1)
        profiles.append(profile)
    return np.asarray(profiles)


def refine_cross_time_features(
    best_covariance,
    panel,
    rna_df,
    met_df,
    rna_fp,
    met_fp,
    metadata,
    options,
    output_prefix,
):
    """Local rankings at observed module coordinates; module memberships unchanged."""
    top_n = getattr(options, "cross_time_feature_top_n", 0)
    path = getattr(options, "cross_time_feature_pairs", "")
    if not top_n and not path:
        return
    if best_covariance.empty:
        print(
            "Cross-time feature refinement skipped: no eligible matched-context panel."
        )
        return
    columns = ["TranscriptModule", "MetaboliteModule"]
    selected = (
        read_selected_pairs(path)
        if path
        else best_covariance.loc[best_covariance.Score.notna(), columns].head(top_n)
    )
    lookup = best_covariance.set_index(columns)
    unknown = [
        pair
        for pair in selected.itertuples(index=False, name=None)
        if pair not in lookup.index
    ]
    if unknown:
        raise ValueError(
            f"Feature refinement contains module pairs outside the scored universe: {unknown[:5]}"
        )
    rfp, mfp = rna_fp.set_index("ID", drop=False), met_fp.set_index("ID", drop=False)
    rs, ms = fingerprint_sample_columns(rna_fp), fingerprint_sample_columns(met_fp)
    linear = (
        options.trajectory_mode != "reference" or options.trajectory_metric == "delta"
    )
    details, summaries, cache = [], [], {}

    def projection(modality, module):
        key = (modality, module)
        if key not in cache:
            cache[key] = recover_existing_projection(
                rna_df if modality == "RNA" else met_df,
                (rfp if modality == "RNA" else mfp).loc[module],
                rs if modality == "RNA" else ms,
            )
        return cache[key]

    for rmod, mmod in selected.itertuples(index=False, name=None):
        row = lookup.loc[(rmod, mmod)]
        if not np.isfinite(row.RNATime) or not np.isfinite(row.METTime):
            continue
        rnames, rx, rw, rr = projection("RNA", rmod)
        mnames, mx, mw, mr = projection("MET", mmod)
        r = _feature_responses(rx, rs, metadata, panel.contexts, row.RNATime, options)
        m = _feature_responses(mx, ms, metadata, panel.contexts, row.METTime, options)
        cov, pearson = context_associations(r, m)
        contributions = (
            rw[:, None] * mw[None, :] * cov if linear else np.full(cov.shape, np.nan)
        )
        total = float(contributions.sum()) if linear else np.nan
        residual = total - row.Score if linear else np.nan
        verified = (
            bool(np.isclose(total, row.Score, rtol=1e-8, atol=1e-11))
            if linear
            else False
        )
        if linear and not verified:
            raise ValueError(
                f"Feature contributions do not reconstruct covariance for {rmod} / {mmod}: residual {residual:g}."
            )
        frame = pd.DataFrame(
            {
                "TranscriptModule": rmod,
                "MetaboliteModule": mmod,
                "RNAFeature": np.repeat(rnames, len(mnames)),
                "METFeature": np.tile(mnames, len(rnames)),
                "RNAMemberIndex": np.repeat(np.arange(len(rnames)), len(mnames)),
                "METMemberIndex": np.tile(np.arange(len(mnames)), len(rnames)),
                "RNATime": row.RNATime,
                "METTime": row.METTime,
                "TimeSeparation": row.TimeSeparation,
                "CoordinateBasis": "observed",
                "NMatchedContexts": len(panel.contexts),
                "MatchedContexts": row.MatchedContexts,
                "ModuleCovariance": row.Score,
                "Covariance": cov.ravel(),
                "Pearson": pearson.ravel(),
                "RNAProjectionWeight": np.repeat(rw, len(mnames)),
                "METProjectionWeight": np.tile(mw, len(rnames)),
                "SignedCovarianceContribution": contributions.ravel(),
                "DecompositionStatus": (
                    "verified" if linear else "unavailable_nonlinear_effect_size"
                ),
            }
        )
        for method, values in [("Covariance", cov), ("Pearson", pearson)]:
            ranks = reciprocal_ranks(values)
            frame[method + "LocalMETRankForRNA"] = ranks["METRankForRNA"].ravel()
            frame[method + "LocalRNARankForMET"] = ranks["RNARankForMET"].ravel()
        details.append(frame)
        summaries.append(
            {
                "TranscriptModule": rmod,
                "MetaboliteModule": mmod,
                "RNATime": row.RNATime,
                "METTime": row.METTime,
                "ModuleCovariance": row.Score,
                "NMatchedContexts": len(panel.contexts),
                "NFoundRNAFeatures": len(rnames),
                "NFoundMETFeatures": len(mnames),
                "RNAProjectionMaxError": rr,
                "METProjectionMaxError": mr,
                "SumSignedContributions": total,
                "CovarianceReconstructionResidual": residual,
                "ReconstructionVerified": verified,
                "DecompositionStatus": (
                    "verified" if linear else "unavailable_nonlinear_effect_size"
                ),
            }
        )
    if details:
        pd.concat(details, ignore_index=True).to_csv(
            f"{output_prefix}_cross_time_feature_pairs.csv", index=False
        )
        pd.DataFrame(summaries).to_csv(
            f"{output_prefix}_cross_time_feature_summary.csv", index=False
        )
        print(
            f"Cross-time feature refinement: {len(summaries)} unique module pairs at their observed coordinates."
        )
