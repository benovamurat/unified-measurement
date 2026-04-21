"""Container type for geo-experiment priors.

The reconciler treats geo-experiment results as highly informative
Gaussian priors. A :class:`GeoPrior` is the minimum struct the rest of
the pipeline needs: the channel the study measured, the posterior mean
of the incremental effect, the standard error, and a label for the
source study so provenance is preserved through the reconciler.

The prior is expressed in the same units as the MMM and MTA outputs -
share of conversions attributable to the channel - so the reconciler can
combine all three signals without unit conversion. In practice a geo
study reports an incremental CPA or iROAS; convert to share-of-outcome
units by dividing the measured incremental outcome by the total outcome
over the test window.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class GeoPrior:
    """Informative Gaussian prior from a geo-experiment.

    Parameters
    ----------
    channel:
        Channel name. Must match the column name used in the MMM
        DataFrame (without the ``_spend`` suffix) and the ``channel``
        value used in the MTA journeys.
    mean:
        Posterior mean of the channel's incremental contribution, in
        share-of-conversions units.
    se:
        Posterior standard error of the mean. The reconciler treats
        ``se ** 2`` as the prior variance.
    source_study:
        Free-form label identifying the study or cycle that produced
        this prior - used by the reconciler to stamp a ``source`` on
        each reconciled estimate for auditability.
    n_test_geos, n_control_geos:
        Optional sample sizes retained for provenance. Not used in the
        reconciliation arithmetic.
    """

    channel: str
    mean: float
    se: float
    source_study: str
    n_test_geos: Optional[int] = None
    n_control_geos: Optional[int] = None
    metadata: dict = field(default_factory=dict)

    @property
    def precision(self) -> float:
        """Inverse variance. Undefined for ``se == 0``."""

        if self.se <= 0:
            raise ValueError(
                f"GeoPrior for {self.channel!r} has non-positive SE {self.se!r}; "
                "a prior with zero uncertainty would dominate reconciliation."
            )
        return 1.0 / (self.se ** 2)

    def as_dict(self) -> dict:
        return {
            "channel": self.channel,
            "mean": self.mean,
            "se": self.se,
            "source_study": self.source_study,
            "n_test_geos": self.n_test_geos,
            "n_control_geos": self.n_control_geos,
        }
