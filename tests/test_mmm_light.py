"""Unit tests for the trimmed Bayesian MMM."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from unified_measurement import LightMMM, fit_mmm, generate_unified_scenario


def test_fit_produces_positive_shares_that_sum_to_one():
    scenario = generate_unified_scenario(seed=11)
    result = fit_mmm(
        scenario.mmm_data,
        channels=scenario.channels,
        controls=["price_index", "seasonality", "trend"],
    )
    assert result.share_mean.shape == (len(scenario.channels),)
    assert np.all(result.share_mean >= 0.0)
    assert pytest.approx(result.share_mean.sum(), rel=1e-6) == 1.0


def test_fit_converges_on_short_panel():
    scenario = generate_unified_scenario(seed=17, n_weeks=78)
    result = fit_mmm(
        scenario.mmm_data,
        channels=scenario.channels,
        controls=["price_index", "seasonality", "trend"],
    )
    # R^2 should be non-trivially positive on the synthetic DGP. The
    # trimmed MMM uses fixed adstock/Hill parameters, so we don't expect
    # to explain most of the variance in a short, noisy panel; we only
    # require a real signal fit.
    assert result.r_squared > 0.3
    assert result.sigma > 0.0
    # Non-degenerate standard errors.
    assert np.all(result.beta_se > 0.0)


def test_fit_rejects_missing_column():
    scenario = generate_unified_scenario(seed=3)
    bad = scenario.mmm_data.drop(columns=["facebook_spend"])
    with pytest.raises(KeyError):
        fit_mmm(bad, channels=scenario.channels)


def test_high_spend_channel_gets_nonzero_share():
    scenario = generate_unified_scenario(seed=31)
    result = fit_mmm(
        scenario.mmm_data,
        channels=scenario.channels,
        controls=["price_index", "seasonality", "trend"],
    )
    # Facebook is the highest-truth-share channel.
    fb_idx = scenario.channels.index("facebook")
    assert result.share_mean[fb_idx] > 0.05


def test_class_interface_matches_functional():
    scenario = generate_unified_scenario(seed=5)
    model = LightMMM(
        channels=scenario.channels,
        controls=["price_index", "seasonality", "trend"],
    )
    r = model.fit(scenario.mmm_data)
    r2 = fit_mmm(
        scenario.mmm_data,
        channels=scenario.channels,
        controls=["price_index", "seasonality", "trend"],
    )
    np.testing.assert_allclose(r.beta_mean, r2.beta_mean)
    np.testing.assert_allclose(r.share_mean, r2.share_mean)
