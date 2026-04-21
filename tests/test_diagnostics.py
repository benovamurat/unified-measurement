"""Tests for the diagnostics module."""

from __future__ import annotations

import numpy as np
import pytest

from unified_measurement import (
    disagreement_score,
    fit_mmm,
    fit_mta,
    flag_disagreements,
    generate_unified_scenario,
    reconciliation_improvement,
)


def test_disagreement_score_basic_shape():
    scenario = generate_unified_scenario(seed=15, n_users=2_000)
    mmm = fit_mmm(
        scenario.mmm_data,
        channels=scenario.channels,
        controls=["price_index", "seasonality", "trend"],
    )
    mta = fit_mta(scenario.mta_journeys, channels=scenario.channels, n_boot=10, seed=15)
    score = disagreement_score(mmm, mta)
    assert score.l1 >= 0
    assert score.l2 >= 0
    assert score.max_diff >= 0
    assert len(score.per_channel) == len(scenario.channels)
    assert (score.per_channel >= 0).all()


def test_flag_disagreements_threshold():
    scenario = generate_unified_scenario(seed=21, n_users=2_000)
    mmm = fit_mmm(
        scenario.mmm_data,
        channels=scenario.channels,
        controls=["price_index", "seasonality", "trend"],
    )
    mta = fit_mta(scenario.mta_journeys, channels=scenario.channels, n_boot=10, seed=21)
    # Using a very high threshold should flag nothing.
    none_flagged = flag_disagreements(mmm, mta, threshold=1.0)
    assert not none_flagged["flagged"].any()

    # Using a very low threshold should flag essentially everything.
    all_flagged = flag_disagreements(mmm, mta, threshold=0.0)
    assert all_flagged["flagged"].sum() >= len(scenario.channels) - 1

    # Geo-prior column must respect membership.
    with_priors = flag_disagreements(mmm, mta, geo_priors=scenario.geo_priors)
    prior_channels = {p.channel for p in scenario.geo_priors}
    for ch in scenario.channels:
        expected = ch in prior_channels
        assert with_priors.loc[ch, "has_geo_prior"] == expected


def test_reconciliation_improvement_values():
    scenario = generate_unified_scenario(seed=33, n_users=2_000)
    mmm = fit_mmm(
        scenario.mmm_data,
        channels=scenario.channels,
        controls=["price_index", "seasonality", "trend"],
    )
    mta = fit_mta(scenario.mta_journeys, channels=scenario.channels, n_boot=10, seed=33)
    truth = scenario.truth.loc[scenario.channels, "true_share"].values
    imp = reconciliation_improvement(mmm, mta, mta.markov_share, truth)
    # Passing mta_share as reconciled gives zero improvement vs mta.
    assert pytest.approx(imp["reconciled_mae"], abs=1e-9) == imp["mta_mae"]
    assert pytest.approx(imp["improvement_vs_mta"], abs=1e-9) == 0.0


def test_channel_alignment_enforced():
    scenario = generate_unified_scenario(seed=44, n_users=1_500)
    mmm = fit_mmm(
        scenario.mmm_data,
        channels=scenario.channels,
        controls=["price_index", "seasonality", "trend"],
    )
    mta = fit_mta(scenario.mta_journeys, channels=scenario.channels, n_boot=5, seed=44)
    mta.channels[0] = "renamed"
    with pytest.raises(ValueError):
        disagreement_score(mmm, mta)
    with pytest.raises(ValueError):
        flag_disagreements(mmm, mta)
