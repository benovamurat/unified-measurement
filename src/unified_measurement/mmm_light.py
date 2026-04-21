"""A trimmed Bayesian MMM estimator.

This is deliberately the smallest working MMM: geometric adstock,
Hill saturation, normal-inverse-gamma conjugate regression. No MCMC,
no PyMC hard dependency. The goal is a per-channel posterior mean plus
standard error that the reconciler can combine with MTA and geo
evidence - not to replace a production MMM.

Algorithm
---------

For each channel ``c`` with spend ``x_c(t)``:

1. Apply a geometric adstock with fixed decay ``alpha_c`` (default 0.5):

   .. math::

      w_c(t) = \\sum_{k=0}^{L} \\alpha_c^k \\cdot x_c(t - k) \\;/\\; Z

   where ``Z`` is a sum-normaliser so constant spend maps to constant
   adstock.

2. Apply a Hill saturation with fixed half-saturation point equal to
   the channel mean spend and steepness 1.5:

   .. math::

      H_c(t) = \\frac{w_c(t)^s}{w_c(t)^s + K_c^s}.

3. Stack the transformed channels with the raw controls into a design
   matrix ``X`` and fit

   .. math::

      y = X \\beta + \\varepsilon, \\quad \\varepsilon \\sim N(0, \\sigma^2).

4. Use a Normal-Inverse-Gamma conjugate posterior: with a weakly
   informative zero-mean prior and ``lambda I`` precision, the posterior
   over ``beta`` is multivariate-t, but for the purpose of per-channel
   posterior mean + SE we use the well-known closed-form posterior
   mean and the diagonal of the posterior variance.

The point estimator is identical to a ridge regression with tuning
parameter ``lambda``. The SE is the usual ``sigma * sqrt(diag(V))``
where ``V = (X'X + lambda I)^{-1}``. Channel shares are computed by
normalising the positive portion of the fitted contributions.

Why not MCMC. The reconciler only needs a posterior mean and a
variance per channel to do a precision-weighted combination. A full
MCMC posterior over every transform parameter is overkill for that
single summary statistic; the trim here is intentional.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd


def _geometric_adstock(x: np.ndarray, decay: float, max_lag: int = 6) -> np.ndarray:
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
    safe_half = max(half, 1e-9)
    xp = np.power(np.maximum(x, 0.0), steep)
    return xp / (xp + safe_half ** steep)


@dataclass
class MMMResult:
    """Container for the lightweight MMM posterior summary."""

    channels: List[str]
    beta_mean: np.ndarray
    beta_se: np.ndarray
    share_mean: np.ndarray
    share_se: np.ndarray
    sigma: float
    r_squared: float
    n_obs: int
    controls: List[str] = field(default_factory=list)
    adstock_decay: float = 0.5

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "channel": self.channels,
                "beta_mean": self.beta_mean,
                "beta_se": self.beta_se,
                "share_mean": self.share_mean,
                "share_se": self.share_se,
            }
        ).set_index("channel")


class LightMMM:
    """Normal-inverse-gamma conjugate MMM with adstock and Hill.

    Parameters
    ----------
    channels:
        Ordered list of channel base names. The fit method expects the
        DataFrame to contain ``{channel}_spend`` columns.
    controls:
        Extra columns used as linear controls (no transforms).
    target:
        Column to predict. Defaults to ``"conversions"``.
    adstock_decay:
        Geometric decay rate shared across channels. Kept fixed in the
        conjugate fit to avoid nonlinear identifiability issues.
    max_lag:
        Length of the adstock kernel in weeks.
    ridge:
        L2 regularisation (lambda) on the coefficient prior. Acts as the
        prior precision in the conjugate update.
    """

    def __init__(
        self,
        channels: Sequence[str],
        controls: Sequence[str] = (),
        target: str = "conversions",
        adstock_decay: float = 0.5,
        max_lag: int = 6,
        ridge: float = 1.0,
    ) -> None:
        self.channels = list(channels)
        self.controls = list(controls)
        self.target = target
        self.adstock_decay = adstock_decay
        self.max_lag = max_lag
        self.ridge = ridge
        self._result: Optional[MMMResult] = None
        self._design_columns: List[str] = []

    def _transform_channel(self, spend: np.ndarray) -> np.ndarray:
        a = _geometric_adstock(spend, decay=self.adstock_decay, max_lag=self.max_lag)
        half = max(a.mean(), 1e-9)
        return _hill(a, half=half)

    def _design(self, data: pd.DataFrame) -> tuple[np.ndarray, List[str], List[np.ndarray]]:
        columns: List[str] = []
        channel_cols: List[np.ndarray] = []
        for ch in self.channels:
            col = f"{ch}_spend"
            if col not in data.columns:
                raise KeyError(
                    f"Column {col!r} missing from MMM data. Available: "
                    f"{list(data.columns)[:10]}..."
                )
            spend = data[col].to_numpy(dtype=float)
            transformed = self._transform_channel(spend)
            channel_cols.append(transformed)
            columns.append(ch)
        X = np.column_stack(channel_cols)
        control_cols: List[np.ndarray] = []
        for ctrl in self.controls:
            if ctrl not in data.columns:
                raise KeyError(f"Control {ctrl!r} missing from MMM data")
            control_cols.append(data[ctrl].to_numpy(dtype=float))
        if control_cols:
            X = np.column_stack([X] + control_cols)
            columns.extend(self.controls)
        # Intercept
        X = np.column_stack([np.ones(X.shape[0]), X])
        columns = ["intercept"] + columns
        return X, columns, channel_cols

    def fit(self, data: pd.DataFrame) -> MMMResult:
        """Fit the MMM on ``data`` and return an ``MMMResult``.

        The fit is a single closed-form linear solve; there is no
        iterative optimisation, no sampler, and no warm-up. For a 104-
        week panel with 5 channels this runs in well under a second.
        """

        if self.target not in data.columns:
            raise KeyError(f"Target column {self.target!r} missing from MMM data")
        y = data[self.target].to_numpy(dtype=float)
        X, columns, channel_cols = self._design(data)
        n, p = X.shape

        # Ridge posterior mean and variance.
        XtX = X.T @ X
        lam_I = self.ridge * np.eye(p)
        # Don't penalise intercept.
        lam_I[0, 0] = 0.0
        V = np.linalg.inv(XtX + lam_I)
        beta = V @ X.T @ y
        resid = y - X @ beta
        dof = max(n - p, 1)
        sigma2 = float((resid @ resid) / dof)
        sigma = float(np.sqrt(max(sigma2, 1e-12)))
        beta_var = sigma2 * np.diag(V)
        beta_se = np.sqrt(np.maximum(beta_var, 0.0))

        # Isolate channel portion (skip intercept slot 0).
        channel_beta = beta[1 : 1 + len(self.channels)]
        channel_se = beta_se[1 : 1 + len(self.channels)]

        # Contributions as channel share of the modelled positive
        # portion of y. Negative coefficients are clipped to zero for
        # share computation: the MMM's own SE still flags those channels
        # as noisy.
        contribs = np.column_stack(channel_cols) * np.maximum(channel_beta, 0.0)
        per_week_total = contribs.sum(axis=1)
        mask = per_week_total > 1e-9
        if mask.any():
            share_mean = contribs[mask].sum(axis=0) / contribs[mask].sum()
        else:
            share_mean = np.full(len(self.channels), 1.0 / len(self.channels))
        # Propagate SE proportionally to the share; this is a linear
        # approximation good enough for the reconciler's weighting step.
        share_se = np.where(
            np.abs(channel_beta) > 1e-9,
            share_mean * (channel_se / np.maximum(np.abs(channel_beta), 1e-9)),
            channel_se / max(np.sum(np.abs(channel_beta)), 1e-9),
        )

        ss_tot = float(((y - y.mean()) ** 2).sum())
        ss_res = float((resid ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

        self._design_columns = columns
        self._result = MMMResult(
            channels=list(self.channels),
            beta_mean=channel_beta,
            beta_se=channel_se,
            share_mean=share_mean,
            share_se=share_se,
            sigma=sigma,
            r_squared=float(r2),
            n_obs=n,
            controls=list(self.controls),
            adstock_decay=self.adstock_decay,
        )
        return self._result

    @property
    def result(self) -> MMMResult:
        if self._result is None:
            raise RuntimeError("MMM has not been fit; call .fit(data) first.")
        return self._result


def fit_mmm(
    data: pd.DataFrame,
    channels: Iterable[str],
    controls: Iterable[str] = (),
    target: str = "conversions",
    adstock_decay: float = 0.5,
    ridge: float = 1.0,
) -> MMMResult:
    """Functional wrapper for the most common case."""

    model = LightMMM(
        channels=list(channels),
        controls=list(controls),
        target=target,
        adstock_decay=adstock_decay,
        ridge=ridge,
    )
    return model.fit(data)
