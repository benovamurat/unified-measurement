"""Focused disagreement audit.

Shows how to use the diagnostics module to build an MMM-vs-MTA
discrepancy register: the channels where the two models disagree by
more than a threshold, whether those channels already have
experimental evidence, and where the reconciled estimate lands.

Runs silently on the default scenario and saves a heatmap figure to
``./figures/disagreement_heatmap.png`` if the directory exists.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from unified_measurement import (
    UnifiedReconciler,
    disagreement_heatmap,
    disagreement_score,
    fit_mmm,
    fit_mta,
    flag_disagreements,
    generate_unified_scenario,
)


def main(seed: int = 11) -> None:
    pd.set_option("display.width", 140)
    scenario = generate_unified_scenario(seed=seed, n_users=6_000)

    mmm = fit_mmm(
        scenario.mmm_data,
        channels=scenario.channels,
        controls=["price_index", "seasonality", "trend"],
    )
    mta = fit_mta(scenario.mta_journeys, channels=scenario.channels, n_boot=30, seed=seed)

    score = disagreement_score(mmm, mta)
    print("Portfolio-level disagreement:")
    print(
        f"  L1: {score.l1:.4f}  L2: {score.l2:.4f}  max: {score.max_diff:.4f}"
    )

    flags = flag_disagreements(
        mmm, mta, geo_priors=scenario.geo_priors, threshold=0.08
    )
    print("\nPer-channel disagreement flags (threshold = 0.08):")
    print(flags.round(3))

    report = UnifiedReconciler(
        mmm=mmm, mta=mta, geo_priors=scenario.geo_priors,
    ).reconcile()
    merged = flags.join(
        report.to_frame()[["reconciled_mean", "source"]]
    )
    print("\nReconciled view:")
    print(merged.round(3))

    figures_dir = Path(__file__).resolve().parent.parent / "figures"
    if figures_dir.exists():
        fig = disagreement_heatmap(flags)
        out = figures_dir / "disagreement_heatmap.png"
        fig.savefig(out, dpi=120)
        print(f"\nHeatmap saved to {out}")


if __name__ == "__main__":
    main()
