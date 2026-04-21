"""Unit tests for the Markov removal-effect MTA."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from unified_measurement import LightMTA, fit_mta, generate_unified_scenario


def test_markov_shares_sum_to_one():
    scenario = generate_unified_scenario(seed=29, n_users=3_000)
    result = fit_mta(
        scenario.mta_journeys, channels=scenario.channels, n_boot=10, seed=29
    )
    assert result.markov_share.shape == (len(scenario.channels),)
    assert np.all(result.markov_share >= 0.0)
    assert pytest.approx(result.markov_share.sum(), abs=1e-9) == 1.0


def test_first_touch_shares_sum_to_one():
    scenario = generate_unified_scenario(seed=41, n_users=3_000)
    result = fit_mta(
        scenario.mta_journeys, channels=scenario.channels, n_boot=5, seed=41
    )
    total = result.first_touch_share.sum()
    # First-touch is only defined for converting journeys; allow for
    # the small rounding slack that accrues when no one converts (tiny
    # scenarios). Still must integrate to 1.
    assert pytest.approx(total, abs=1e-6) == 1.0


def test_bootstrap_produces_positive_se():
    scenario = generate_unified_scenario(seed=7, n_users=2_000)
    result = fit_mta(
        scenario.mta_journeys, channels=scenario.channels, n_boot=20, seed=7
    )
    assert np.all(result.markov_se >= 0.0)
    # At least one channel should have a materially non-zero SE.
    assert result.markov_se.max() > 0.0


def test_rejects_missing_columns():
    scenario = generate_unified_scenario(seed=1, n_users=500)
    bad = scenario.mta_journeys.drop(columns=["step"])
    with pytest.raises(KeyError):
        fit_mta(bad, channels=scenario.channels, n_boot=2)


def test_single_channel_dominant_share():
    # Build an extreme journey dataset where only one channel drives
    # conversions. Markov removal must assign nearly all share to that
    # channel.
    rng = np.random.default_rng(0)
    channels = ["a", "b", "c"]
    rows = []
    uid = 0
    for _ in range(400):
        # Converting journey: mostly channel a.
        rows.append(
            {"user_id": uid, "step": 0, "day": 0, "channel": "a", "converted": 0}
        )
        rows.append(
            {"user_id": uid, "step": 1, "day": 1, "channel": "a", "converted": 1}
        )
        uid += 1
    for _ in range(600):
        # Non-converting journeys touching all channels equally.
        rows.append(
            {"user_id": uid, "step": 0, "day": 0, "channel": "b", "converted": 0}
        )
        rows.append(
            {"user_id": uid, "step": 1, "day": 1, "channel": "c", "converted": 0}
        )
        uid += 1
    journeys = pd.DataFrame(rows)
    result = fit_mta(journeys, channels=channels, n_boot=5, seed=0)
    # Channel a must have the largest removal effect and carry majority share.
    a_idx = channels.index("a")
    assert result.markov_share[a_idx] > 0.5
    assert np.argmax(result.markov_share) == a_idx
