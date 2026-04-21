"""Unified measurement reconciler.

Companion code to the article "Unified Measurement Architecture:
Connecting MMM, MTA, and Experimentation Into a Single Source of
Truth" (https://productphilosophy.com/articles/unified-measurement-
architecture-mmm-mta-experimentation).

The package exposes three lightweight estimators, a geo-prior
container, a reconciler that fuses their outputs, a diagnostics module,
and a data generator that produces all three datasets from one
ground-truth model.

Public API
----------

* :class:`LightMMM`, :func:`fit_mmm` - a trimmed Bayesian MMM with
  adstock and Hill saturation.
* :class:`LightMTA`, :func:`fit_mta` - Markov removal-effect MTA with
  a first-touch sanity column and a user-level bootstrap.
* :class:`GeoPrior` - informative prior from a geo-experiment.
* :class:`UnifiedReconciler`, :func:`reconcile` - precision-weighted
  fusion of MMM, MTA, and geo estimates with configurable weighting
  schemes.
* :func:`disagreement_score`, :func:`flag_disagreements`,
  :func:`reconciliation_improvement` - diagnostics mirroring the
  "Measurement Discrepancy Register".
* :func:`generate_unified_scenario` - synthetic data with known truth.
* :func:`channel_contribution_waterfall`,
  :func:`disagreement_heatmap` - Matplotlib helpers.
"""

from .data import UnifiedScenario, generate_unified_scenario
from .diagnostics import (
    DisagreementScore,
    disagreement_score,
    flag_disagreements,
    reconciliation_improvement,
)
from .geo_priors import GeoPrior
from .mmm_light import LightMMM, MMMResult, fit_mmm
from .mta_light import LightMTA, MTAResult, fit_mta
from .plots import channel_contribution_waterfall, disagreement_heatmap
from .reconciler import (
    ReconciledChannel,
    ReconciliationReport,
    UnifiedReconciler,
    reconcile,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DisagreementScore",
    "GeoPrior",
    "LightMMM",
    "LightMTA",
    "MMMResult",
    "MTAResult",
    "ReconciledChannel",
    "ReconciliationReport",
    "UnifiedReconciler",
    "UnifiedScenario",
    "channel_contribution_waterfall",
    "disagreement_heatmap",
    "disagreement_score",
    "fit_mmm",
    "fit_mta",
    "flag_disagreements",
    "generate_unified_scenario",
    "reconcile",
    "reconciliation_improvement",
]
