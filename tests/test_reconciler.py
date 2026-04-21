"""Tests for the reconciler.

The core claim: on the synthetic scenario where truth is known, a
precision-weighted reconciliation of MMM, MTA, and geo priors produces
a per-channel estimate closer to truth than either MMM or MTA alone.
"""

from __future__ import annotations

import numpy as np
import pytest

from unified_measurement import (
    UnifiedReconciler,
    fit_mmm,
    fit_mta,
    generate_unified_scenario,
    reconcile,
    reconciliation_improvement,
)


def _run_scenario(seed: int = 13):
    scenario = generate_unified_scenario(seed=seed, n_users=5_000)
    mmm = fit_mmm(
        scenario.mmm_data,
        channels=scenario.channels,
        controls=["price_index", "seasonality", "trend"],
    )
    mta = fit_mta(
        scenario.mta_journeys, channels=scenario.channels, n_boot=20, seed=seed
    )
    return scenario, mmm, mta


def test_reconciled_mae_beats_mmm_only_and_mta_only():
    scenario, mmm, mta = _run_scenario(seed=13)
    report = UnifiedReconciler(
        mmm=mmm, mta=mta, geo_priors=scenario.geo_priors
    ).reconcile()
    rec = report.to_frame()["reconciled_mean"].values
    truth = scenario.truth.loc[scenario.channels, "true_share"].values
    mmm_mae = np.abs(mmm.share_mean - truth).mean()
    mta_mae = np.abs(mta.markov_share - truth).mean()
    rec_mae = np.abs(rec - truth).mean()
    assert rec_mae < mmm_mae
    # Reconciled should be strictly at least as good as MTA alone.
    # Allow a tiny numerical slack for bootstrap noise.
    assert rec_mae <= mta_mae + 1e-6


def test_reconciliation_improvement_reports_positive_gain():
    scenario, mmm, mta = _run_scenario(seed=23)
    report = reconcile(mmm=mmm, mta=mta, geo_priors=scenario.geo_priors)
    rec = report.to_frame()["reconciled_mean"].values
    truth = scenario.truth.loc[scenario.channels, "true_share"].values
    imp = reconciliation_improvement(mmm, mta, rec, truth)
    assert imp["reconciled_mae"] < imp["mmm_mae"]
    assert imp["improvement_vs_best_single"] >= 0.0


def test_geo_prior_dominates_when_precision_floor_active():
    scenario, mmm, mta = _run_scenario(seed=5)
    report = UnifiedReconciler(
        mmm=mmm, mta=mta, geo_priors=scenario.geo_priors
    ).reconcile()
    frame = report.to_frame()
    for prior in scenario.geo_priors:
        # For channels with a geo prior, reconciled value sits near the
        # prior's mean (precision floor guarantees dominant weight).
        delta = abs(frame.loc[prior.channel, "reconciled_mean"] - prior.mean)
        assert delta < 0.05


def test_reconciled_source_tag_includes_geo_for_validated_channels():
    scenario, mmm, mta = _run_scenario(seed=9)
    report = UnifiedReconciler(
        mmm=mmm, mta=mta, geo_priors=scenario.geo_priors
    ).reconcile()
    frame = report.to_frame()
    validated = {p.channel for p in scenario.geo_priors}
    for ch, row in frame.iterrows():
        if ch in validated:
            assert row["source"].startswith("geo:")
        else:
            assert "geo" not in row["source"]


def test_channels_mismatch_raises():
    scenario, mmm, mta = _run_scenario(seed=3)
    mta.channels[0] = "renamed"
    with pytest.raises(ValueError):
        UnifiedReconciler(mmm=mmm, mta=mta)


def test_hierarchical_widens_se_for_disagreeing_channels():
    scenario, mmm, mta = _run_scenario(seed=19)
    inv_var = UnifiedReconciler(
        mmm=mmm, mta=mta, geo_priors=(), weights="inverse_variance"
    ).reconcile().to_frame()
    hier = UnifiedReconciler(
        mmm=mmm, mta=mta, geo_priors=(), weights="hierarchical"
    ).reconcile().to_frame()
    # Hierarchical SE must be at least as wide everywhere.
    assert (hier["reconciled_se"] >= inv_var["reconciled_se"] - 1e-9).all()
    # For the most-disagreeing channel, hierarchical should be strictly wider.
    worst = inv_var["mmm_mean"].sub(inv_var["mta_mean"]).abs().idxmax()
    assert hier.loc[worst, "reconciled_se"] > inv_var.loc[worst, "reconciled_se"]


def test_equal_weights_scheme_runs():
    scenario, mmm, mta = _run_scenario(seed=2)
    frame = UnifiedReconciler(
        mmm=mmm, mta=mta, geo_priors=scenario.geo_priors, weights="equal"
    ).reconcile().to_frame()
    assert not frame["reconciled_mean"].isna().any()


def test_invalid_weights_raises():
    scenario, mmm, mta = _run_scenario(seed=4)
    with pytest.raises(ValueError):
        UnifiedReconciler(mmm=mmm, mta=mta, weights="vibes")


def test_unknown_prior_channel_raises():
    from unified_measurement import GeoPrior

    scenario, mmm, mta = _run_scenario(seed=6)
    bad_prior = GeoPrior(
        channel="not_a_channel", mean=0.2, se=0.02, source_study="fake"
    )
    with pytest.raises(ValueError):
        UnifiedReconciler(mmm=mmm, mta=mta, geo_priors=[bad_prior])
