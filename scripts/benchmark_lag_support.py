#!/usr/bin/env python3
"""Reproducible calibration experiment for overlap-aware lag screening.

Run from the repository root. This benchmark reruns the entire candidate-lag
search for every simulated pair. Rates below are empirical recovery/false-call
rates in these simulations, not calibrated p-values for experimental results.
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mate.lag_support import evaluate_lag_candidates, select_supported_lag


def _trajectory(rng):
    centres = np.array([20., 43., 68.]) + rng.uniform(-5, 5, 3)
    widths = rng.uniform(5, 12, 3)
    amplitudes = rng.uniform(.4, 1.2, 3) * rng.choice([-1, 1], 3)

    def curve(t):
        return sum(a * np.exp(-((t - c) / w) ** 2)
                   for a, c, w in zip(amplitudes, centres, widths))

    return curve


def run_benchmark(replicates, seed):
    rng = np.random.default_rng(seed)
    grid = np.arange(101.)
    lags = np.arange(-50., 51., 2.)
    rows = []
    pair_index = 0
    for n_observed in [5, 12, 40]:
        for irregular in [False, True]:
            for noise in [.05, .20]:
                for scenario, delay in [("synchronous", 0.), ("short_delay", 12.),
                                        ("long_delay", 40.), ("unrelated", np.nan)]:
                    for replicate in range(replicates):
                        pair_index += 1
                        def sample_times():
                            if irregular:
                                return np.r_[0., np.sort(rng.uniform(0, 100, n_observed - 2)), 100.]
                            return np.linspace(0, 100, n_observed)

                        rt, mt = sample_times(), sample_times()
                        rna_curve = _trajectory(rng)
                        met_curve = _trajectory(rng) if scenario == "unrelated" else rna_curve
                        shift = 0 if scenario == "unrelated" else delay
                        rv = rna_curve(rt) + rng.normal(0, noise, n_observed)
                        mv = met_curve(mt - shift) + rng.normal(0, noise, n_observed)
                        candidates = evaluate_lag_candidates(
                            grid, np.interp(grid, rt, rv), grid, np.interp(grid, mt, mv),
                            lags, rt, mt,
                        )
                        raw = max(candidates, key=lambda c: (c["Similarity"], -abs(c["Lag"])))
                        base = dict(Pair=pair_index, Replicate=replicate, Scenario=scenario,
                                    TrueLag=delay, NObserved=n_observed, Irregular=irregular,
                                    Noise=noise, Seed=seed)

                        def record(method, overlap, gain, penalty, minimum_observed, selected):
                            estimate = selected["Lag"] if selected else np.nan
                            called = bool(selected is not None and abs(estimate) > 1e-12)
                            true_delay = scenario in {"short_delay", "long_delay"}
                            rows.append({
                                **base, "Method": method, "MinOverlap": overlap,
                                "MinGain": gain, "Penalty": penalty,
                                "MinObserved": minimum_observed, "EstimatedLag": estimate,
                                "NonzeroLagCalled": called,
                                "FalseLagCall": called and not true_delay,
                                "LagAbsoluteError": abs(estimate - delay)
                                if selected and np.isfinite(delay) else np.nan,
                                "RecoveredWithinOneStep": bool(
                                    true_delay and called and abs(estimate - delay) <= 2
                                ),
                                "SelectedOverlap": selected["OverlapFraction"] if selected else np.nan,
                            })

                        record("raw_max_similarity", np.nan, np.nan, 0., 0, raw)
                        for overlap in [.60, .70, .80]:
                            for gain in [.03, .05, .10]:
                                for minimum_observed in [3, 4]:
                                    for penalty in [0., .25, .50]:
                                        eligible = []
                                        for c in candidates:
                                            if (abs(c["Lag"]) > 1e-12
                                                and c["Similarity"] >= 0
                                                and c["OverlapFraction"] + 1e-12 >= overlap
                                                and c["SimilarityGain"] + 1e-12 >= gain
                                                and c["ObservedTimepointSupport"] >= minimum_observed):
                                                eligible.append({**c, "Eligible": True,
                                                    "LagEvidenceScore": c["Similarity"]
                                                    - penalty * (1 - c["OverlapFraction"])})
                                        selected = select_supported_lag(eligible)
                                        record("filtering_A" if penalty == 0 else "penalized_B",
                                               overlap, gain, penalty, minimum_observed, selected)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--replicates", default=20, type=int)
    parser.add_argument("--seed", default=2026, type=int)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("--replicates must be >= 1")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = run_benchmark(args.replicates, args.seed)
    results.to_csv(args.output_dir / "lag_support_simulations.csv", index=False)
    grouping = ["Method", "MinOverlap", "MinGain", "Penalty", "MinObserved", "Scenario",
                "NObserved", "Irregular", "Noise"]
    summary = results.groupby(grouping, dropna=False).agg(
        SimulatedPairs=("Pair", "size"),
        NonzeroCallRate=("NonzeroLagCalled", "mean"),
        FalseLagCallRate=("FalseLagCall", "mean"),
        RecoveryRate=("RecoveredWithinOneStep", "mean"),
        MeanAbsoluteLagErrorWhenReported=("LagAbsoluteError", "mean"),
        MeanSelectedOverlap=("SelectedOverlap", "mean"),
    ).reset_index()
    summary.to_csv(args.output_dir / "lag_support_summary.csv", index=False)
    default = results[(results.Method == "raw_max_similarity") | (
        (results.MinOverlap == .7) & (results.MinGain == .05)
        & (results.MinObserved == 4) & results.Penalty.isin([0, .5]))]
    print(default.groupby(["Method", "Scenario"]).agg(
        Pairs=("Pair", "size"), NonzeroCallRate=("NonzeroLagCalled", "mean"),
        RecoveryRate=("RecoveredWithinOneStep", "mean"),
        MeanAbsoluteErrorWhenReported=("LagAbsoluteError", "mean"),
    ).round(3).to_string())
    print(f"Saved {results.Pair.nunique()} simulated pairs and threshold sweeps to {args.output_dir}")


if __name__ == "__main__":
    main()
