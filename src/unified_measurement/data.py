"""Synthetic data generator for a unified-measurement scenario.

Produces three datasets drawn from a single generative model so the
ground-truth per-channel incremental contribution is known. This lets the
reconciler be evaluated against a known target rather than against each
individual estimator, which is the point of the harness.

The three datasets are:

* ``mmm_data`` - a weekly aggregate DataFrame suitable for a time-series
  regression: spend per channel, controls (price, seasonality, trend),
  and the observed outcome (weekly conversions).
* ``mta_journeys`` - user-level journey logs compatible with the Markov
  removal-effect estimator. Each row is one touchpoint in one user's
  path; the last row in a path carries the conversion label.
* ``geo_priors`` - a short list of ``GeoPrior`` objects, one per
  experimentally validated channel, with posterior mean incremental CPA
  and its standard error. The priors are drawn from the true coefficient
  plus Gaussian noise scaled by ``geo_prior_noise`` to simulate a finite
  experiment.

The true channel coefficients (the target for reconciliation) are
returned under ``truth`` so tests can score any reconciled estimate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from .geo_priors import GeoPrior


DEFAULT_CHANNELS: tuple[str, ...] = (
    "facebook",
    "google_search",
    "youtube",
    "display",
    "linear_tv",
)


@dataclass(frozen=True)
class UnifiedScenario:
    """Container returned by :func:`generate_unified_scenario`."""

    mmm_data: pd.DataFrame
    mta_journeys: pd.DataFrame
    geo_priors: List[GeoPrior]
    truth: pd.DataFrame
    channels: List[str]

    def as_dict(self) -> Dict[str, object]:
        return {
            "mmm_data": self.mmm_data,
            "mta_journeys": self.mta_journeys,
            "geo_priors": self.geo_priors,
            "truth": self.truth,
            "channels": self.channels,
        }


def _adstock(x: np.ndarray, decay: float, max_lag: int = 4) -> np.ndarray:
    """Geometric adstock used inside the data generator.

    Kept local so the generator is self-contained and identical across
    test runs regardless of the estimator-side implementation.
    """

    weights = decay ** np.arange(max_lag + 1)
    weights = weights / weights.sum()
    out = np.zeros_like(x, dtype=float)
    for lag, w in enumerate(weights):
        if lag == 0:
            out += w * x
        else:
            out[lag:] += w * x[:-lag]
    return out


def _hill(x: np.ndarray, half: float, steep: float = 1.5) -> np.ndarray:
    """Hill saturation - diminishing returns beyond ``half``."""

    xp = np.power(x, steep)
    return xp / (xp + half ** steep)


def generate_unified_scenario(
    n_weeks: int = 104,
    n_users: int = 5_000,
    channels: Sequence[str] = DEFAULT_CHANNELS,
    seed: int = 7,
    geo_prior_noise: float = 0.10,
    geo_channels: Sequence[str] | None = None,
) -> UnifiedScenario:
    """Generate one aligned MMM / MTA / geo-prior scenario.

    Parameters
    ----------
    n_weeks:
        Number of weekly observations in the MMM panel.
    n_users:
        Number of synthetic users whose journeys feed the MTA estimator.
    channels:
        Marketing channels in the scenario. The defaults are a realistic
        mid-market mix (two digital-search, two digital-display, one
        offline).
    seed:
        Seed for the numpy generator. All randomness flows from this one
        seed so scenarios are reproducible.
    geo_prior_noise:
        Relative noise on the experimentally validated priors: each
        prior's posterior mean is drawn from ``N(true, noise * true)``
        and its SE is set to ``noise * true``. A larger value simulates
        a less precise geo-experiment.
    geo_channels:
        Channels for which a geo-experiment has been run. Defaults to the
        two highest-spend channels, matching the real-world pattern of
        experimentally validating the top of the budget first.

    Returns
    -------
    UnifiedScenario
        Dataclass with three datasets plus a ``truth`` DataFrame giving
        the data-generating per-channel incremental contribution (in
        share-of-conversions units).
    """

    rng = np.random.default_rng(seed)
    channels = list(channels)
    n_channels = len(channels)

    # True latent channel betas in (approximately) comparable units. The
    # relative ordering is what matters for reconciliation: facebook
    # strong, google_search moderate, youtube mid, display smaller,
    # linear_tv weaker per-dollar.
    true_beta = np.array(
        [0.32, 0.24, 0.18, 0.14, 0.12], dtype=float
    )[:n_channels]
    true_beta = true_beta / true_beta.sum()

    # --- MMM panel -------------------------------------------------------
    weeks = np.arange(n_weeks)
    seasonality = 1.0 + 0.15 * np.sin(2 * np.pi * weeks / 52)
    trend = 1.0 + 0.004 * weeks
    price_index = 1.0 + rng.normal(0, 0.02, size=n_weeks).cumsum() * 0.05
    price_index = np.clip(price_index, 0.85, 1.15)

    spend = np.zeros((n_weeks, n_channels))
    base_spend = np.array([80_000, 60_000, 45_000, 30_000, 50_000], dtype=float)[
        :n_channels
    ]
    for c in range(n_channels):
        level = base_spend[c] * seasonality
        noise = rng.lognormal(mean=0.0, sigma=0.25, size=n_weeks)
        spend[:, c] = level * noise

    decays = np.linspace(0.55, 0.35, n_channels)
    halfs = np.array([1.2, 1.0, 0.9, 0.8, 1.3])[:n_channels]

    # Transform spend through adstock + saturation, and mix with betas.
    # Scale each column to unit mean first so betas stay on a common
    # scale across channels.
    contributions = np.zeros_like(spend)
    for c in range(n_channels):
        s = spend[:, c] / max(spend[:, c].mean(), 1.0)
        a = _adstock(s, decay=decays[c])
        h = _hill(a, half=halfs[c])
        contributions[:, c] = h * true_beta[c]

    base_conversion_rate = 1_200.0
    conv_mean = base_conversion_rate * (
        1.0
        + contributions.sum(axis=1)
        + 0.05 * (price_index - 1.0) * -1.0
        + 0.03 * (seasonality - 1.0)
        + 0.02 * (trend - 1.0)
    )
    conversions = np.maximum(
        rng.normal(loc=conv_mean, scale=conv_mean * 0.05),
        0.0,
    )

    mmm_frame = pd.DataFrame(
        {
            "week": weeks,
            "price_index": price_index,
            "seasonality": seasonality,
            "trend": trend,
            "conversions": conversions,
        }
    )
    for c, name in enumerate(channels):
        mmm_frame[f"{name}_spend"] = spend[:, c]

    # --- MTA journeys ---------------------------------------------------
    # Each user sees a sequence of touches. The probability of seeing a
    # touch on channel c in any given step is proportional to the
    # channel's average spend share. Conversion probability rises with
    # the weighted sum of true_beta across seen channels, matching the
    # MMM generative process.
    spend_share = base_spend / base_spend.sum()
    mta_rows: list[dict[str, object]] = []
    avg_path_len = 4.0
    # Offset beta so channels contribute realistically to per-user
    # conversion without blowing the rate above 1.
    path_beta = true_beta * 0.35
    for user_id in range(n_users):
        path_len = max(1, rng.poisson(avg_path_len))
        idx = rng.choice(
            n_channels, size=path_len, replace=True, p=spend_share
        )
        # Sort by a random day so channels have a time order.
        days = np.sort(rng.integers(0, 28, size=path_len))
        unique_touched = np.unique(idx)
        latent = 0.05 + path_beta[unique_touched].sum()
        converted = int(rng.uniform() < min(latent, 0.95))
        for step, (c_idx, d) in enumerate(zip(idx, days)):
            is_last = step == path_len - 1
            mta_rows.append(
                {
                    "user_id": user_id,
                    "step": step,
                    "day": int(d),
                    "channel": channels[c_idx],
                    "converted": int(converted) if is_last else 0,
                }
            )
    mta_journeys = pd.DataFrame(mta_rows)

    # --- Geo-experiment priors -----------------------------------------
    # Priors are given in the same share-of-conversions units as the
    # MMM / MTA outputs so reconciliation works directly.
    if geo_channels is None:
        geo_channels = [
            channels[i]
            for i in np.argsort(base_spend[:n_channels])[-2:][::-1]
        ]
    priors: List[GeoPrior] = []
    for name in geo_channels:
        idx = channels.index(name)
        true_share = true_beta[idx]
        noise = rng.normal(0.0, geo_prior_noise * true_share)
        mean = max(true_share + noise, 1e-3)
        se = max(geo_prior_noise * true_share, 1e-3)
        priors.append(
            GeoPrior(
                channel=name,
                mean=float(mean),
                se=float(se),
                source_study=f"geo_study_{name}_q{1 + (seed % 4)}",
                n_test_geos=30,
                n_control_geos=30,
            )
        )

    truth = pd.DataFrame(
        {
            "channel": channels,
            "true_share": true_beta,
            "avg_spend": base_spend[:n_channels],
        }
    ).set_index("channel")

    return UnifiedScenario(
        mmm_data=mmm_frame,
        mta_journeys=mta_journeys,
        geo_priors=priors,
        truth=truth,
        channels=channels,
    )
