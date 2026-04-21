"""End-to-end quickstart for the unified measurement reconciler.

Runs the full pipeline on the default synthetic scenario:

1. Generate an MMM panel, MTA journeys, and geo-experiment priors
   from a single ground-truth model.
2. Fit the lightweight MMM and MTA estimators.
3. Combine both with the geo priors using the precision-weighted
   reconciler.
4. Print the per-channel reconciled shares alongside the originals and
   the ground truth, and report the MAE improvement.
"""

from __future__ import annotations

import pandas as pd

from unified_measurement import (
    UnifiedReconciler,
    disagreement_score,
    fit_mmm,
    fit_mta,
    generate_unified_scenario,
    reconciliation_improvement,
)


def main(seed: int = 7) -> None:
    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", 20)

    print("Generating synthetic unified scenario (104 weeks, 5k users)...")
    scenario = generate_unified_scenario(seed=seed)
    channels = scenario.channels

    print("Fitting lightweight MMM...")
    mmm = fit_mmm(
        scenario.mmm_data,
        channels=channels,
        controls=["price_index", "seasonality", "trend"],
        target="conversions",
    )

    print("Fitting lightweight MTA (Markov removal-effect)...")
    mta = fit_mta(scenario.mta_journeys, channels=channels, n_boot=30, seed=seed)

    print(f"Geo priors available for: {[p.channel for p in scenario.geo_priors]}")

    reconciler = UnifiedReconciler(
        mmm=mmm,
        mta=mta,
        geo_priors=scenario.geo_priors,
        weights="inverse_variance",
    )
    report = reconciler.reconcile()
    frame = report.to_frame()

    view = frame[
        [
            "mmm_mean",
            "mta_mean",
            "geo_mean",
            "reconciled_mean",
            "reconciled_se",
            "source",
        ]
    ].copy()
    view["truth"] = scenario.truth.loc[channels, "true_share"].values
    print("\nChannel shares, all sources:")
    print(view.round(3))

    imp = reconciliation_improvement(
        mmm=mmm,
        mta=mta,
        reconciled_shares=frame["reconciled_mean"].values,
        truth=scenario.truth.loc[channels, "true_share"].values,
    )
    print(
        "\nMAE versus ground truth:"
        f"\n  MMM only:        {imp['mmm_mae']:.4f}"
        f"\n  MTA only:        {imp['mta_mae']:.4f}"
        f"\n  Reconciled:      {imp['reconciled_mae']:.4f}"
        f"\n  Improvement vs best single: "
        f"{100.0 * imp['improvement_vs_best_single']:.1f}%"
    )

    d = disagreement_score(mmm, mta)
    print(
        "\nMMM vs MTA disagreement:"
        f"\n  L1 sum of abs diffs: {d.l1:.4f}"
        f"\n  L2 root-sum-square:  {d.l2:.4f}"
        f"\n  Max per-channel:     {d.max_diff:.4f}"
    )


if __name__ == "__main__":
    main()
