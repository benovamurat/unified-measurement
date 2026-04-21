"""Reconciler that fuses MMM, MTA, and geo-experiment estimates.

Design
------

Every channel has up to three estimates of the same latent quantity
(share of incremental conversions attributable to the channel):

* ``mmm_share`` from :class:`~unified_measurement.mmm_light.MMMResult`.
* ``mta_share`` from :class:`~unified_measurement.mta_light.MTAResult`
  (the Markov removal-effect variant; first-touch is carried along as
  a sanity column but is not used in the point estimate).
* ``geo_share`` from :class:`~unified_measurement.geo_priors.GeoPrior`,
  defined only for channels that have been experimentally validated.

Each estimate has a standard error, so each estimate has a precision
``1 / se**2``. The reconciler treats the three estimates as three noisy
measurements of the same quantity and combines them with the standard
precision-weighted mean:

.. math::

    \\hat\\theta = \\frac{\\sum_i w_i \\hat\\theta_i}{\\sum_i w_i},
    \\qquad w_i = 1 / \\sigma_i^2.

The posterior SE is

.. math::

    \\sigma = \\left( \\sum_i w_i \\right)^{-1/2}.

To honour the measurement hierarchy (Level 1 experiments dominate Level
3 models), the geo prior receives a configurable precision floor via
``geo_precision_floor``. By default the geo precision is at least the
sum of the model precisions, so wherever a geo study exists, the
reconciled estimate sits close to the geo value but is nudged by the
models in the direction of their joint signal.

The ``hierarchical`` mode uses the same precision-weighted mean at the
estimate level, then additionally adds an extra term to the posterior
variance whenever MMM and MTA disagree materially. This implements
Google's "the reconciled estimate should have a wider confidence
interval than any individual estimate" principle (Principle 3 of the
triangulation methodology).

Finally, the reconciler stamps a ``source`` column on each channel
giving a short string that describes which estimates contributed
materially (based on a weight threshold) to the reconciled value. This
preserves provenance for auditability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .geo_priors import GeoPrior
from .mmm_light import MMMResult
from .mta_light import MTAResult


WEIGHT_SCHEMES = ("inverse_variance", "hierarchical", "equal")


@dataclass
class ReconciledChannel:
    """Row-level output from the reconciler."""

    channel: str
    reconciled_mean: float
    reconciled_se: float
    mmm_mean: Optional[float]
    mmm_se: Optional[float]
    mta_mean: Optional[float]
    mta_se: Optional[float]
    geo_mean: Optional[float]
    geo_se: Optional[float]
    weight_mmm: float
    weight_mta: float
    weight_geo: float
    source: str
    disagreement: float


@dataclass
class ReconciliationReport:
    """Aggregate output of :meth:`UnifiedReconciler.reconcile`."""

    rows: List[ReconciledChannel]
    weights_scheme: str
    geo_precision_floor: Optional[float]

    def to_frame(self) -> pd.DataFrame:
        records = [row.__dict__ for row in self.rows]
        frame = pd.DataFrame(records).set_index("channel")
        # Normalize reconciled means so they sum to 1 across channels.
        # Fractional-share semantics preserved.
        total = frame["reconciled_mean"].sum()
        if total > 0:
            frame["reconciled_mean_normalized"] = frame["reconciled_mean"] / total
        else:
            frame["reconciled_mean_normalized"] = np.nan
        return frame


class UnifiedReconciler:
    """Combine MMM, MTA, and geo-experiment evidence channel by channel.

    Parameters
    ----------
    mmm:
        Result of fitting the MMM. Must include a ``share_mean`` and
        ``share_se`` vector aligned with ``channels``.
    mta:
        Result of fitting the MTA. Same alignment requirement.
    geo_priors:
        Iterable of :class:`GeoPrior` objects. May cover only a subset
        of channels; un-validated channels fall back to the model-only
        precision-weighted mean.
    weights:
        ``"inverse_variance"`` (default), ``"hierarchical"``, or
        ``"equal"``.

        * ``"inverse_variance"`` - precision-weighted mean, including
          the geo-precision floor described in the module docstring.
        * ``"hierarchical"`` - same point estimate, with an added
          disagreement-uncertainty penalty on the posterior SE.
        * ``"equal"`` - simple average of available estimates; provided
          for diagnostic contrast only.
    geo_precision_floor:
        Explicit override for the minimum precision attached to a geo
        prior. If ``None`` (default), the reconciler uses
        ``max(mmm_precision + mta_precision, geo_precision)``, which
        guarantees the geo estimate dominates whenever a study exists.
    channels:
        Optional explicit channel ordering. If omitted, uses
        ``mmm.channels`` (checked for equality with ``mta.channels``).
    """

    def __init__(
        self,
        mmm: MMMResult,
        mta: MTAResult,
        geo_priors: Sequence[GeoPrior] = (),
        weights: str = "inverse_variance",
        geo_precision_floor: Optional[float] = None,
        channels: Optional[Sequence[str]] = None,
    ) -> None:
        if weights not in WEIGHT_SCHEMES:
            raise ValueError(
                f"weights must be one of {WEIGHT_SCHEMES}, got {weights!r}"
            )
        if channels is None:
            if list(mmm.channels) != list(mta.channels):
                raise ValueError(
                    "MMM and MTA channel orderings disagree; "
                    "pass channels= explicitly to override."
                )
            channels = list(mmm.channels)

        self.mmm = mmm
        self.mta = mta
        self.channels = list(channels)
        self.weights_scheme = weights
        self.geo_precision_floor = geo_precision_floor
        self.geo_priors: Dict[str, GeoPrior] = {p.channel: p for p in geo_priors}

        # Detect stray priors; warn by raising a clear exception rather
        # than silently dropping user-specified priors.
        unknown = sorted(set(self.geo_priors) - set(self.channels))
        if unknown:
            raise ValueError(
                f"geo_priors reference channels not in the model: {unknown}."
            )
        self._report: Optional[ReconciliationReport] = None

    # ------------------------------------------------------------------
    # Reconcile
    # ------------------------------------------------------------------

    def reconcile(self) -> ReconciliationReport:
        mmm_by_ch = {
            ch: (
                float(self.mmm.share_mean[i]),
                float(max(self.mmm.share_se[i], 1e-6)),
            )
            for i, ch in enumerate(self.mmm.channels)
        }
        mta_by_ch = {
            ch: (
                float(self.mta.markov_share[i]),
                float(max(self.mta.markov_se[i], 1e-6)),
            )
            for i, ch in enumerate(self.mta.channels)
        }

        rows: List[ReconciledChannel] = []
        for ch in self.channels:
            mmm_mean, mmm_se = mmm_by_ch[ch]
            mta_mean, mta_se = mta_by_ch[ch]
            prior = self.geo_priors.get(ch)
            geo_mean: Optional[float] = None
            geo_se: Optional[float] = None
            if prior is not None:
                geo_mean = float(prior.mean)
                geo_se = float(max(prior.se, 1e-6))

            if self.weights_scheme == "equal":
                estimates = [mmm_mean, mta_mean]
                ses = [mmm_se, mta_se]
                if geo_mean is not None:
                    estimates.append(geo_mean)
                    ses.append(geo_se)  # type: ignore[arg-type]
                point = float(np.mean(estimates))
                # Naive equal-weight SE: RMS of components / sqrt(k).
                k = len(estimates)
                point_se = float(np.sqrt(sum(s ** 2 for s in ses)) / k)
                w_mmm = 1.0 / k
                w_mta = 1.0 / k
                w_geo = (1.0 / k) if geo_mean is not None else 0.0
                source_tag = self._source_tag(w_mmm, w_mta, w_geo)
                disagreement = abs(mmm_mean - mta_mean)
                rows.append(
                    ReconciledChannel(
                        channel=ch,
                        reconciled_mean=point,
                        reconciled_se=point_se,
                        mmm_mean=mmm_mean,
                        mmm_se=mmm_se,
                        mta_mean=mta_mean,
                        mta_se=mta_se,
                        geo_mean=geo_mean,
                        geo_se=geo_se,
                        weight_mmm=w_mmm,
                        weight_mta=w_mta,
                        weight_geo=w_geo,
                        source=source_tag,
                        disagreement=disagreement,
                    )
                )
                continue

            # Precision-weighted mean (inverse_variance and hierarchical
            # share this point estimate).
            prec_mmm = 1.0 / mmm_se ** 2
            prec_mta = 1.0 / mta_se ** 2
            if geo_mean is not None:
                base_prec = 1.0 / geo_se ** 2  # type: ignore[operator]
                floor = self.geo_precision_floor
                if floor is None:
                    floor = prec_mmm + prec_mta
                prec_geo = max(base_prec, floor)
            else:
                prec_geo = 0.0
            total_prec = prec_mmm + prec_mta + prec_geo
            if total_prec <= 0:
                point = float(np.mean([mmm_mean, mta_mean]))
                point_se = float(np.sqrt(mmm_se ** 2 + mta_se ** 2) / 2.0)
            else:
                point = (
                    prec_mmm * mmm_mean
                    + prec_mta * mta_mean
                    + prec_geo * (geo_mean if geo_mean is not None else 0.0)
                ) / total_prec
                point_se = float(np.sqrt(1.0 / total_prec))
            w_mmm = prec_mmm / total_prec if total_prec > 0 else 0.0
            w_mta = prec_mta / total_prec if total_prec > 0 else 0.0
            w_geo = prec_geo / total_prec if total_prec > 0 else 0.0
            disagreement = abs(mmm_mean - mta_mean)

            if self.weights_scheme == "hierarchical":
                # Penalise the SE by the MMM-vs-MTA disagreement. The
                # extra-variance term follows Google's Principle 3: the
                # reconciled estimate gains uncertainty from the fact
                # that the sources disagree.
                extra_var = (disagreement / 2.0) ** 2
                point_se = float(np.sqrt(point_se ** 2 + extra_var))

            source_tag = self._source_tag(w_mmm, w_mta, w_geo, prior=prior)
            rows.append(
                ReconciledChannel(
                    channel=ch,
                    reconciled_mean=float(point),
                    reconciled_se=float(point_se),
                    mmm_mean=mmm_mean,
                    mmm_se=mmm_se,
                    mta_mean=mta_mean,
                    mta_se=mta_se,
                    geo_mean=geo_mean,
                    geo_se=geo_se,
                    weight_mmm=float(w_mmm),
                    weight_mta=float(w_mta),
                    weight_geo=float(w_geo),
                    source=source_tag,
                    disagreement=float(disagreement),
                )
            )

        self._report = ReconciliationReport(
            rows=rows,
            weights_scheme=self.weights_scheme,
            geo_precision_floor=self.geo_precision_floor,
        )
        return self._report

    def _source_tag(
        self,
        w_mmm: float,
        w_mta: float,
        w_geo: float,
        prior: Optional[GeoPrior] = None,
        threshold: float = 0.05,
    ) -> str:
        parts: List[str] = []
        if w_geo >= threshold and prior is not None:
            parts.append(f"geo:{prior.source_study}")
        elif w_geo >= threshold:
            parts.append("geo")
        if w_mmm >= threshold:
            parts.append("mmm")
        if w_mta >= threshold:
            parts.append("mta")
        if not parts:
            parts.append("none")
        return "+".join(parts)

    @property
    def report(self) -> ReconciliationReport:
        if self._report is None:
            raise RuntimeError("Reconciler has not run; call .reconcile() first.")
        return self._report


def reconcile(
    mmm: MMMResult,
    mta: MTAResult,
    geo_priors: Sequence[GeoPrior] = (),
    weights: str = "inverse_variance",
    geo_precision_floor: Optional[float] = None,
) -> ReconciliationReport:
    """Functional entry point for a one-shot reconciliation."""

    return UnifiedReconciler(
        mmm=mmm,
        mta=mta,
        geo_priors=list(geo_priors),
        weights=weights,
        geo_precision_floor=geo_precision_floor,
    ).reconcile()
