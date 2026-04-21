"""Diagnostic helpers for comparing measurement sources.

The article's "Measurement Discrepancy Register" becomes two numbers
here:

* :func:`disagreement_score` - scalar summary of how much MMM and MTA
  disagree across the portfolio. The square-root of the sum of squared
  per-channel differences is reported alongside the L1 sum.
* :func:`flag_disagreements` - per-channel flag table: which channels
  disagree by more than a threshold and which model's estimate is
  higher. The table also reports whether the channel has an
  experimental prior available (i.e. whether the disagreement will be
  resolved by the reconciler in favour of the geo evidence).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
import pandas as pd

from .mmm_light import MMMResult
from .mta_light import MTAResult
from .geo_priors import GeoPrior


@dataclass
class DisagreementScore:
    l1: float
    l2: float
    max_diff: float
    per_channel: pd.Series

    def to_dict(self) -> dict:
        return {
            "l1": self.l1,
            "l2": self.l2,
            "max_diff": self.max_diff,
            "per_channel": self.per_channel.to_dict(),
        }


def disagreement_score(mmm: MMMResult, mta: MTAResult) -> DisagreementScore:
    """Compute L1/L2 disagreement between MMM and MTA share vectors."""

    if list(mmm.channels) != list(mta.channels):
        raise ValueError(
            "MMM and MTA channel orderings disagree; "
            "align before computing disagreement."
        )
    diffs = np.abs(mmm.share_mean - mta.markov_share)
    series = pd.Series(diffs, index=list(mmm.channels), name="abs_diff")
    return DisagreementScore(
        l1=float(diffs.sum()),
        l2=float(np.sqrt((diffs ** 2).sum())),
        max_diff=float(diffs.max()) if len(diffs) else 0.0,
        per_channel=series,
    )


def flag_disagreements(
    mmm: MMMResult,
    mta: MTAResult,
    geo_priors: Sequence[GeoPrior] = (),
    threshold: float = 0.10,
) -> pd.DataFrame:
    """Return a per-channel flag table for MMM vs MTA disagreement.

    Parameters
    ----------
    threshold:
        Absolute difference in share units above which the channel is
        flagged. Defaults to 0.10 (10 percentage points of share).

    Returns
    -------
    pandas.DataFrame
        Columns: ``mmm_share``, ``mta_share``, ``abs_diff``,
        ``higher_source``, ``flagged``, ``has_geo_prior``.
    """

    if list(mmm.channels) != list(mta.channels):
        raise ValueError("MMM and MTA channel orderings disagree.")
    channels = list(mmm.channels)
    diffs = mmm.share_mean - mta.markov_share
    abs_diffs = np.abs(diffs)
    higher_source = np.where(diffs > 0, "mmm", "mta")
    higher_source = np.where(abs_diffs < 1e-9, "tie", higher_source)
    flagged = abs_diffs > threshold
    prior_set = {p.channel for p in geo_priors}
    has_prior = np.array([ch in prior_set for ch in channels])
    frame = pd.DataFrame(
        {
            "mmm_share": mmm.share_mean,
            "mta_share": mta.markov_share,
            "abs_diff": abs_diffs,
            "higher_source": higher_source,
            "flagged": flagged,
            "has_geo_prior": has_prior,
        },
        index=channels,
    )
    frame.index.name = "channel"
    return frame


def reconciliation_improvement(
    mmm: MMMResult,
    mta: MTAResult,
    reconciled_shares: Sequence[float],
    truth: Sequence[float],
) -> dict:
    """Score how much reconciliation reduced MAE against a known truth.

    This is a scoring helper for tests and the worked example. The
    article claims unified measurement typically halves the error
    versus any single source; the synthetic scenario is set up so that
    reconciliation delivers a meaningful reduction.
    """

    truth_arr = np.asarray(list(truth), dtype=float)
    mmm_mae = float(np.abs(np.asarray(mmm.share_mean) - truth_arr).mean())
    mta_mae = float(np.abs(np.asarray(mta.markov_share) - truth_arr).mean())
    rec_mae = float(np.abs(np.asarray(reconciled_shares) - truth_arr).mean())
    best_single = min(mmm_mae, mta_mae)
    improvement_vs_mmm = (mmm_mae - rec_mae) / mmm_mae if mmm_mae > 0 else 0.0
    improvement_vs_mta = (mta_mae - rec_mae) / mta_mae if mta_mae > 0 else 0.0
    improvement_vs_best = (
        (best_single - rec_mae) / best_single if best_single > 0 else 0.0
    )
    return {
        "mmm_mae": mmm_mae,
        "mta_mae": mta_mae,
        "reconciled_mae": rec_mae,
        "improvement_vs_mmm": improvement_vs_mmm,
        "improvement_vs_mta": improvement_vs_mta,
        "improvement_vs_best_single": improvement_vs_best,
    }
