"""A trimmed multi-touch attribution estimator.

Implements two MTA methods on user-journey logs:

* **Markov removal-effect attribution** (Shao and Li, 2011). Fit a first-
  order Markov chain over the states ``{start, ch_1, ..., ch_k, converted,
  null}``. For each channel, compute the drop in the absorption
  probability after redirecting all edges into that channel to ``null``.
  Normalise the drops across channels to get the attribution share.
* **First-touch attribution**. The share of converting journeys whose
  first channel was each channel. Used as a sanity-check baseline.

Standard errors come from a lightweight user-level bootstrap: resample
users (not touches) with replacement ``n_boot`` times and rerun the
Markov estimator. This preserves within-user correlation, which is the
main source of uncertainty in journey-based attribution.

Journey schema
--------------

``journeys`` is a long DataFrame with at least these columns:

* ``user_id`` - stable user identifier.
* ``step`` - zero-indexed position of the touch in the user's journey.
* ``channel`` - the touched channel for that step.
* ``converted`` - 0/1 flag; 1 on the final row of a converting journey.

Rows are expected to be sorted within each user by ``step``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


START_STATE = "__start__"
CONV_STATE = "__conv__"
NULL_STATE = "__null__"


@dataclass
class MTAResult:
    """Container for the Markov + first-touch attribution output."""

    channels: List[str]
    markov_share: np.ndarray
    markov_se: np.ndarray
    first_touch_share: np.ndarray
    first_touch_se: np.ndarray
    base_conversion_rate: float
    n_users: int
    n_conversions: int

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "channel": self.channels,
                "markov_share": self.markov_share,
                "markov_se": self.markov_se,
                "first_touch_share": self.first_touch_share,
                "first_touch_se": self.first_touch_se,
            }
        ).set_index("channel")


class LightMTA:
    """Markov removal + first-touch attribution with user bootstrap."""

    def __init__(
        self,
        channels: Sequence[str],
        n_boot: int = 50,
        seed: int = 11,
    ) -> None:
        self.channels = list(channels)
        self.n_boot = n_boot
        self.seed = seed
        self._result: Optional[MTAResult] = None

    # ------------------------------------------------------------------
    # Core Markov fitter
    # ------------------------------------------------------------------

    def _fit_one(self, journeys: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, float]:
        """Return (markov_share, first_touch_share, baseline_rate).

        Computes the two attribution vectors from one dataset.
        """

        paths, converted = self._paths_from_frame(journeys)
        shares_markov = self._markov_shares(paths, converted)
        shares_first = self._first_touch_shares(paths, converted)
        base = float(np.mean(converted)) if len(converted) else 0.0
        return shares_markov, shares_first, base

    def _paths_from_frame(
        self, journeys: pd.DataFrame
    ) -> Tuple[List[List[str]], np.ndarray]:
        # Ensure deterministic ordering.
        sorted_ = journeys.sort_values(["user_id", "step"])
        grouped = sorted_.groupby("user_id", sort=False)
        paths: List[List[str]] = []
        converted: List[int] = []
        for _, group in grouped:
            chans = [c for c in group["channel"].tolist() if c in self.channels]
            if not chans:
                continue
            paths.append(chans)
            converted.append(int(group["converted"].max()))
        return paths, np.asarray(converted, dtype=int)

    def _build_transition(self, paths: Sequence[Sequence[str]], converted: np.ndarray):
        states = [START_STATE] + list(self.channels) + [CONV_STATE, NULL_STATE]
        idx = {s: i for i, s in enumerate(states)}
        n_states = len(states)
        counts = np.zeros((n_states, n_states), dtype=float)
        for path, conv in zip(paths, converted):
            prev = START_STATE
            for ch in path:
                counts[idx[prev], idx[ch]] += 1.0
                prev = ch
            absorb = CONV_STATE if conv == 1 else NULL_STATE
            counts[idx[prev], idx[absorb]] += 1.0
        # Absorbing states stay put.
        counts[idx[CONV_STATE], idx[CONV_STATE]] = 1.0
        counts[idx[NULL_STATE], idx[NULL_STATE]] = 1.0
        row_totals = counts.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            P = np.where(row_totals > 0, counts / row_totals, 0.0)
        return P, idx

    def _absorb_prob(self, P: np.ndarray, idx: Dict[str, int]) -> float:
        """Probability of reaching CONV_STATE starting from START_STATE.

        The Markov chain has two absorbing states; for a chain of the
        size used here (~8 states), iterating the transition matrix for
        a bounded number of steps converges to the absorption prob in
        microseconds. No matrix-inverse needed.
        """

        state_vec = np.zeros(P.shape[0])
        state_vec[idx[START_STATE]] = 1.0
        for _ in range(200):
            state_vec = state_vec @ P
            # Early-exit when non-absorbing mass has collapsed.
            non_absorb = sum(
                state_vec[idx[s]] for s in (START_STATE, *self.channels)
            )
            if non_absorb < 1e-9:
                break
        return float(state_vec[idx[CONV_STATE]])

    def _markov_shares(
        self, paths: Sequence[Sequence[str]], converted: np.ndarray
    ) -> np.ndarray:
        if len(paths) == 0 or converted.sum() == 0:
            return np.full(len(self.channels), 1.0 / max(len(self.channels), 1))
        P, idx = self._build_transition(paths, converted)
        base = self._absorb_prob(P, idx)
        drops = np.zeros(len(self.channels))
        for i, ch in enumerate(self.channels):
            P_ch = P.copy()
            # Redirect all mass going INTO channel ch to NULL.
            col = idx[ch]
            # Mass going into ch from every row -> push to NULL.
            to_null = P_ch[:, col].copy()
            P_ch[:, col] = 0.0
            P_ch[:, idx[NULL_STATE]] += to_null
            drops[i] = max(base - self._absorb_prob(P_ch, idx), 0.0)
        total = drops.sum()
        if total <= 0:
            return np.full(len(self.channels), 1.0 / len(self.channels))
        return drops / total

    def _first_touch_shares(
        self, paths: Sequence[Sequence[str]], converted: np.ndarray
    ) -> np.ndarray:
        counts = np.zeros(len(self.channels))
        chan_to_idx = {ch: i for i, ch in enumerate(self.channels)}
        total_conv = 0
        for path, conv in zip(paths, converted):
            if conv != 1 or not path:
                continue
            first = path[0]
            if first in chan_to_idx:
                counts[chan_to_idx[first]] += 1.0
                total_conv += 1
        if total_conv == 0:
            return np.full(len(self.channels), 1.0 / len(self.channels))
        return counts / total_conv

    # ------------------------------------------------------------------
    # Public fit
    # ------------------------------------------------------------------

    def fit(self, journeys: pd.DataFrame) -> MTAResult:
        """Fit the MTA estimator with a user-level bootstrap."""

        required = {"user_id", "step", "channel", "converted"}
        missing = required - set(journeys.columns)
        if missing:
            raise KeyError(f"MTA journeys missing columns: {sorted(missing)}")

        markov_point, first_point, base = self._fit_one(journeys)

        rng = np.random.default_rng(self.seed)
        users = journeys["user_id"].unique()
        n_users = len(users)
        boot_markov = np.zeros((self.n_boot, len(self.channels)))
        boot_first = np.zeros((self.n_boot, len(self.channels)))
        # Build an index map so bootstrap resampling is fast.
        by_user = {u: g for u, g in journeys.groupby("user_id")}
        for b in range(self.n_boot):
            sample_ids = rng.choice(users, size=n_users, replace=True)
            resampled = pd.concat(
                [by_user[u] for u in sample_ids], ignore_index=True
            )
            # Re-index user ids so bootstrap duplicates become distinct users.
            resampled = resampled.copy()
            new_ids = np.repeat(np.arange(n_users), [len(by_user[u]) for u in sample_ids])
            resampled["user_id"] = new_ids
            m_s, f_s, _ = self._fit_one(resampled)
            boot_markov[b] = m_s
            boot_first[b] = f_s

        markov_se = boot_markov.std(axis=0, ddof=1) if self.n_boot > 1 else np.zeros(len(self.channels))
        first_se = boot_first.std(axis=0, ddof=1) if self.n_boot > 1 else np.zeros(len(self.channels))

        n_conv = int(journeys.groupby("user_id")["converted"].max().sum())
        self._result = MTAResult(
            channels=list(self.channels),
            markov_share=markov_point,
            markov_se=markov_se,
            first_touch_share=first_point,
            first_touch_se=first_se,
            base_conversion_rate=float(base),
            n_users=n_users,
            n_conversions=n_conv,
        )
        return self._result

    @property
    def result(self) -> MTAResult:
        if self._result is None:
            raise RuntimeError("MTA has not been fit; call .fit(journeys) first.")
        return self._result


def fit_mta(
    journeys: pd.DataFrame,
    channels: Sequence[str],
    n_boot: int = 50,
    seed: int = 11,
) -> MTAResult:
    """Functional wrapper for a one-shot MTA fit."""

    return LightMTA(channels=channels, n_boot=n_boot, seed=seed).fit(journeys)
