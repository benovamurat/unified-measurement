# Unified Measurement Reconciler

![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Status](https://img.shields.io/badge/status-reference%20implementation-orange.svg)

## What is this

`unified-measurement` is a small, self-contained Python reference
implementation of the measurement architecture described in
[Unified Measurement Architecture](https://productphilosophy.com/articles/unified-measurement-architecture-mmm-mta-experimentation).
It fuses three disagreeing measurement sources -- Marketing Mix Modeling
(MMM), Multi-Touch Attribution (MTA), and geo-experiments -- into one
reconciled per-channel estimate with a confidence interval and an
audit-trail that records which source drove which number.

The package ships with three lightweight estimators, a reconciler, a
diagnostics module, and a synthetic data generator that produces all
three datasets from one ground-truth model. Every number in the worked
example below is reproducible from a clean checkout in under a minute.

## Why this exists

Marketing measurement is the textbook [three kingdoms
problem](https://productphilosophy.com/articles/unified-measurement-architecture-mmm-mta-experimentation):
MMM says Facebook drives 34% of revenue, MTA says Google drives 38%,
and the geo-experiment says both are delivering roughly half of what
either model claims. Three measurement systems, three different
answers, one budget to allocate.

The published article argues that the fix is neither "pick one and
ignore the others" nor "average the numbers and hope". It is a unified
architecture in which each method plays a calibrated role, with
experiments at the top of the hierarchy and models recalibrated against
experimental evidence. This repository is the smallest complete thing
that implements that architecture: enough code to run end-to-end on
synthetic data, enough structure to swap in real data without
rewriting anything.

The companion article is the motivation and the decision framework;
this repository is the statistical machinery underneath.

## Install

```bash
git clone https://github.com/benovamurat/unified-measurement.git
cd unified-measurement
pip install -e .
```

Python 3.10 or newer is required. Runtime dependencies are `numpy`,
`pandas`, `scipy`, `statsmodels`, and `matplotlib`.

## Quickstart

```python
from unified_measurement import (
    UnifiedReconciler,
    fit_mmm,
    fit_mta,
    generate_unified_scenario,
)

# 1. Generate aligned synthetic datasets: an MMM panel, MTA journeys,
#    and a list of geo-experiment priors, all drawn from one latent
#    ground-truth model.
scenario = generate_unified_scenario(n_weeks=104, n_users=5_000, seed=7)

# 2. Fit the lightweight estimators.
mmm = fit_mmm(
    scenario.mmm_data,
    channels=scenario.channels,
    controls=["price_index", "seasonality", "trend"],
)
mta = fit_mta(scenario.mta_journeys, channels=scenario.channels, n_boot=20, seed=7)

# 3. Reconcile.
report = UnifiedReconciler(
    mmm=mmm,
    mta=mta,
    geo_priors=scenario.geo_priors,
    weights="inverse_variance",
).reconcile()

print(report.to_frame().round(3))
```

Sample output (seed 7, default scenario):

```
               mmm_mean  mta_mean  geo_mean  reconciled_mean  reconciled_se                              source
channel
facebook          0.239     0.265     0.313            0.289          0.002       geo:geo_study_facebook_q4+mta
google_search     0.063     0.229     0.245            0.236          0.003  geo:geo_study_google_search_q4+mta
youtube           0.168     0.179       NaN            0.179          0.003                                 mta
display           0.295     0.139       NaN            0.139          0.003                                 mta
linear_tv         0.236     0.189       NaN            0.189          0.003                                 mta
```

The runnable version lives in `examples/quickstart.py`:

```bash
python examples/quickstart.py
```

For a focused disagreement audit with a flag register and a heatmap
figure, see `examples/disagreement_audit.py`.

## Method

### The three-way measurement model

Every channel has up to three estimates of the same latent quantity
(share of incremental conversions attributable to that channel):

* `mmm_share` from the lightweight Bayesian MMM in `mmm_light.py`.
* `mta_share` from the Markov removal-effect MTA in `mta_light.py`.
* `geo_share` from an experimentally validated `GeoPrior`, defined for
  channels that have had a geo-experiment run against them.

Each estimate has a standard error, so each estimate has a precision
`1 / se^2`. The reconciler treats the three estimates as three noisy
measurements of the same quantity and combines them with the standard
precision-weighted mean:

$$
\hat{\theta} = \frac{\sum_i w_i \hat{\theta}_i}{\sum_i w_i},
\qquad w_i = 1 / \sigma_i^2,
\qquad \sigma = \left( \sum_i w_i \right)^{-1/2}.
$$

### Enforcing the measurement hierarchy

To honour the article's measurement hierarchy -- experiments at the top,
calibrated models below -- the geo prior receives a precision floor. By
default the floor is `mmm_precision + mta_precision`, so wherever a geo
study exists, the reconciled estimate sits near the geo value but is
nudged by the models when they point consistently in the same
direction. This is how the package operationalises Google's triangulation
Principle 1: "no single method gets a veto", but experiments still
dominate.

### Hierarchical pooling and the disagreement penalty

When `weights="hierarchical"`, the reconciler adds a disagreement term
to the reconciled variance:

$$
\sigma_{\mathrm{hier}}^2
  = \sigma_{\mathrm{inv.var}}^2
  + \left( \frac{|\hat{\theta}_{\mathrm{MMM}} - \hat{\theta}_{\mathrm{MTA}}|}{2} \right)^2.
$$

This implements Google's triangulation Principle 3: the reconciled
estimate should have a wider confidence interval than any individual
estimate. The fact that two sources disagree is information about the
joint uncertainty, not just each source's internal noise.

### Disagreement diagnostics

`disagreement_score(mmm, mta)` returns the L1 and L2 norms of the
per-channel MMM-vs-MTA difference vector, plus the worst channel.

`flag_disagreements(mmm, mta, geo_priors, threshold=0.10)` produces a
per-channel table: which channels disagree by more than the threshold,
which model's estimate is higher, and whether the channel already has a
geo prior. Channels that are flagged AND lack a geo prior are the top
of the experimentation queue in the article's cadence.

## API

| Symbol                           | Module        | What it does |
| --- | --- | --- |
| `generate_unified_scenario(...)` | `data`        | Produce aligned MMM / MTA / geo datasets with known truth. |
| `GeoPrior(channel, mean, se, source_study, ...)` | `geo_priors` | Container for a geo-experiment posterior. |
| `LightMMM(channels, controls, adstock_decay, max_lag, ridge)` | `mmm_light` | Ridge-regression MMM with geometric adstock + Hill. |
| `LightMMM.fit(data)` / `fit_mmm(data, channels, ...)` | `mmm_light` | Fit the MMM and return an `MMMResult`. |
| `LightMTA(channels, n_boot, seed)` | `mta_light` | Markov removal-effect + first-touch MTA. |
| `LightMTA.fit(journeys)` / `fit_mta(journeys, channels, ...)` | `mta_light` | Fit with a user-level bootstrap for SEs. |
| `UnifiedReconciler(mmm, mta, geo_priors, weights, geo_precision_floor)` | `reconciler` | Fuse sources into a reconciled per-channel estimate. |
| `UnifiedReconciler.reconcile()` / `reconcile(mmm, mta, geo_priors, ...)` | `reconciler` | Run the reconciliation, returning a `ReconciliationReport`. |
| `disagreement_score(mmm, mta)` | `diagnostics` | L1, L2, and per-channel MMM-vs-MTA diffs. |
| `flag_disagreements(mmm, mta, geo_priors, threshold)` | `diagnostics` | Per-channel flag register with prior membership. |
| `reconciliation_improvement(mmm, mta, reconciled, truth)` | `diagnostics` | Score MAE reduction vs. MMM-only and MTA-only. |
| `channel_contribution_waterfall(report, ...)` | `plots` | Grouped bar chart of all sources + reconciled. |
| `disagreement_heatmap(flags, ...)` | `plots` | Heatmap rendering of the disagreement register. |

## Worked example: reconciliation improves agreement with truth

The synthetic scenario has a known ground-truth per-channel incremental
share, so we can measure exactly how much reconciliation improves on
either single estimator. Running the pipeline on five different seeds:

```
seed=7  : mmm_mae=0.1082  mta_mae=0.0277  reconciled_mae=0.0213  improvement vs best single: 23.1%
seed=13 : mmm_mae=0.0437  mta_mae=0.0311  reconciled_mae=0.0242  improvement vs best single: 22.3%
seed=23 : mmm_mae=0.0380  mta_mae=0.0318  reconciled_mae=0.0229  improvement vs best single: 28.1%
seed=37 : mmm_mae=0.0708  mta_mae=0.0334  reconciled_mae=0.0291  improvement vs best single: 12.7%
seed=42 : mmm_mae=0.0451  mta_mae=0.0323  reconciled_mae=0.0272  improvement vs best single: 15.8%
```

Mean absolute error against the known truth drops by 12% to 28%
relative to the best of MMM-only or MTA-only on every seed. The driver
is simple: the geo priors pin down the two highest-spend channels with
tight SEs, and the precision-weighted combination naturally pulls the
unvalidated channels toward whichever model is less noisy. In scenarios
where MMM would otherwise mis-allocate one channel by 10 percentage
points of share (seed=7's display channel), the reconciler corrects
most of that error by leaning on MTA and, for neighbouring channels,
on the geo anchor.

This matches the article's field claim that calibrated, reconciled
estimates materially improve agreement with causal truth -- on the
order of 20% to 30% -- relative to any single measurement source.

## Limitations

**Prior strength is a modelling choice.** The geo-precision floor makes
the geo prior dominate whenever a study exists. That is the intended
behaviour for the measurement hierarchy, but if your geo study was run
under atypical conditions (holiday season, competitor outage, creative
refresh), the reconciled estimate will inherit that bias. Inspect the
`disagreement` column of the report; large, persistent MMM-vs-geo
disagreement is a signal to re-examine the experiment, not to lower the
floor.

**Shared confounders are not automatically neutralised.** If the same
omitted variable (say, seasonal demand) biases MMM and MTA in the same
direction, precision-weighting them together will not recover the
truth. The reconciler cannot see what the models cannot see. This is
why the article insists on periodic experiments: they are the only
mechanism that introduces variation that neither model has access to.

**Timing mismatch between sources.** MMM is a long-horizon estimator,
MTA is near-real-time, and geo-experiments are point-in-time snapshots.
This package aligns them on channel shares rather than absolute rates,
which is the least-assumption reconciliation, but it cannot fix a
genuine timing mismatch (e.g. a geo prior from 2022 applied to a 2024
MMM). The `source_study` field preserves the provenance so stale
priors can be retired.

**The MMM is deliberately trimmed.** Fixed adstock and Hill
parameters, a single-pass ridge fit, no MCMC, no per-channel
identifiability diagnostics. This is the minimum an MMM needs to
expose to the reconciler. If you need the full Bayesian treatment, swap
in `bayesian-mmm` -- the reconciler only needs a `MMMResult`-shaped
object with `share_mean` and `share_se` vectors.

**The MTA's Markov estimator inherits the selection bias of the
journeys.** If high-intent users are oversampled into retargeting, the
Markov share for retargeting will be inflated, and the reconciler will
see it as ordinary MTA evidence. The companion `causal-attribution`
repository is the right tool when journey-level confounding matters;
this package's MTA is a lightweight baseline.

## References

1. Chan, D., & Perry, M. (2017). *Challenges and Opportunities in Media
   Mix Modeling*. Google Research Technical Report.
2. Jin, Y., Wang, Y., Sun, Y., Chan, D., & Koehler, J. (2017). *Bayesian
   Methods for Media Mix Modeling with Carryover and Shape Effects*.
   Google Research Technical Report.
3. Shao, X., & Li, L. (2011). Data-driven multi-touch attribution models.
   *Proceedings of the 17th ACM SIGKDD International Conference on
   Knowledge Discovery and Data Mining*, 258-264.
4. Vaver, J., & Koehler, J. (2011). *Measuring Ad Effectiveness Using
   Geo Experiments*. Google Technical Report.
5. Bollen, K., Gates, K., & Fisher, Z. (2017). Robustness conditions for
   MIIV-2SLS when the latent variable or measurement model is
   structurally misspecified. *Structural Equation Modeling*, 25(6),
   848-859.
6. Gordon, B. R., Zettelmeyer, F., Bhatt, N., & Larsen, B. (2019). A
   comparison of approaches to advertising measurement. *Marketing
   Science*, 38(2), 193-225.
7. Brodersen, K. H., Gallusser, F., Koehler, J., Remy, N., & Scott, S.
   L. (2015). Inferring causal impact using Bayesian structural time
   series models. *Annals of Applied Statistics*, 9(1), 247-274.

## Citation

```bibtex
@software{ova_unified_measurement_2026,
  author  = {Murat Ova},
  title   = {Unified Measurement Reconciler},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/benovamurat/unified-measurement},
  note    = {Companion to \url{https://productphilosophy.com/articles/unified-measurement-architecture-mmm-mta-experimentation}}
}

@misc{ova2023unifiedmeasurement,
  author       = {Ova, Murat},
  title        = {Unified Measurement Architecture: Connecting MMM, MTA, and Experimentation Into a Single Source of Truth},
  year         = {2023},
  howpublished = {\url{https://productphilosophy.com/articles/unified-measurement-architecture-mmm-mta-experimentation}}
}
```

## License

MIT. See [LICENSE](LICENSE).

Copyright 2026 Murat Ova.
