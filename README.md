# Intelligent Demand Forecasting & Supply Chain Planning Engine

A production-oriented historical sales forecasting reference implementation
using Python, LightGBM, PostgreSQL and the Walmart M5 dataset.

The system combines full-population forecasting, intermittent-demand
segmentation, model benchmarking, empirical uncertainty estimation,
reproducible training, transactional publication and restricted database access.

## Technology Stack

- Python 3.12.10
- PostgreSQL 18 and SQL
- pandas, NumPy, SciPy and scikit-learn
- LightGBM Poisson regression
- PyArrow and Apache Parquet
- psycopg and SQLAlchemy
- uv dependency management
- pytest and GitHub Actions

## Project Evolution

| Component | Original implementation | Hardened implementation |
|---|---|---|
| Forecast population | 100 products from CA_1 | 30,490 store-product combinations |
| Model selection | Development LightGBM baseline | Rolling-origin statistical and ML comparison |
| Demand segmentation | Limited pilot | History-based demand classification |
| Evaluation | Development windows | Separate development, calibration and final holdout |
| Uncertainty | Illustrative assumptions | Empirical cumulative-sales prediction intervals |
| Database publication | Historical forecast tables | Transactional, versioned and reconciled publication |
| Security | Local analytical access | Restricted analytical reader role |
| Reproducibility | Notebook and experimental scripts | Executable forecasting modules and hashed dependencies |
| Testing | Exploratory validation | 84 automated local regression tests |

## Dataset and Population

The M5 historical validation dataset contains:

- 3,049 unique products.
- 10 stores.
- 30,490 store-product combinations.
- 1,913 historical observation days.
- 58,327,370 daily sales observations.
- 39,777,094 zero-sales observations.
- 18,550,276 positive-sales observations.

The original 100-product selection was a computationally manageable
development pilot, not a statistically representative sample.

The hardened experiment covers the entire available store-product population,
including intermittent and low-evidence series.

### Sales versus demand

M5 records observed sales, not unconstrained customer demand.

The dataset does not establish actual stock availability, lost sales,
inventory balances or supplier lead times.

Of the zero-sales observations:

- 12,299,413 occurred before the first recorded valid price.
- 27,477,681 occurred with a recorded price.

These observations provide contextual evidence but cannot establish whether
a zero resulted from stockouts, zero demand or another operational cause.

## Forecasting Methodology

The forecasting engine evaluates seasonal and moving-average baselines,
Croston SBA, TSB and a global LightGBM Poisson model.

Demand profiles are classified using recent observed sales history,
inter-demand intervals, variability and evidence availability.

The frozen routing policy selects a global ML route only when development
evidence demonstrates sufficient improvement over statistical alternatives.

Low-evidence populations are explicitly flagged for manual review.

### Temporal Evaluation Design

- Development origins: d1773, d1801, d1829 and d1857.
- Calibration origin: d1885.
- Final forecast origin: d1913.
- Final evaluation: d1914 through d1941.
- Forecast dates: April 25 through May 22, 2016.

The final evaluation was performed on frozen forecasts without retraining
or changing the model-selection policy using final-period outcomes.

## Final Held-out Evaluation

Lower WAPE indicates lower aggregate absolute forecast error relative
to observed sales.

| Model | Daily WAPE | 28-day cumulative WAPE | Forecast bias |
|---|---:|---:|---:|
| Global LightGBM | 73.0356% | 25.9526% | -4.9320% |
| TSB | 73.3916% | 27.3934% | -2.9931% |
| Selective hybrid | 73.3933% | 27.4047% | -3.9942% |
| Mean-28 | 73.8643% | 28.0432% | -3.9081% |

Global LightGBM achieved the lowest held-out forecast error.

TSB slightly outperformed the hybrid on the final cumulative WAPE while
remaining computationally simpler.

The hybrid is retained as a frozen, evaluated model-routing experiment,
not presented as the universally best forecasting model.

The hybrid used LightGBM for 720 of 30,490 series (2.36%).

The original local inference benchmark measured approximately 0.447 seconds
for selective hybrid execution and 1.592 seconds for full-population ML
inference. This represents approximately 72% lower execution time for
that measured comparison, excluding training and publication costs.

These are historical machine-specific measurements, not guaranteed
production service-level performance or financial savings.

## Prediction Uncertainty

Empirical prediction intervals were calibrated using a separate historical
window and a nominal 90% coverage level.

| Horizon | Intervals available | Empirical coverage |
|---|---:|---:|
| 7 days | 30,240 | 94.7255% |
| 14 days | 30,240 | 90.8962% |
| 28 days | 30,240 | 90.7308% |

250 series were flagged for manual review and excluded from interval reporting.

These intervals describe historical observed-sales uncertainty, not
guaranteed future service levels or unconstrained demand.

Coverage differs across demand segments.

## PostgreSQL Publication

The hardened publication layer operates in the isolated
demand_forecasting_dev database.

| Table | Verified records |
|---|---:|
| forecast_v2.forecast_runs | 1 |
| forecast_v2.forecast_series | 30,490 |
| forecast_v2.daily_forecasts | 853,720 |
| forecast_v2.cumulative_intervals | 91,470 |

Publication uses bulk COPY operations, transaction rollback,
run-level advisory locks, artifact fingerprints and full-row reconciliation.

Repeat publication verifies the existing records instead of inserting
duplicates.

## Database Security

The sc_forecast_reader account is restricted to two approved analytical views:

- forecast_v2.v_daily_forecasts
- forecast_v2.v_cumulative_forecasts

Direct table reads, data modification, schema creation and temporary table
creation are denied.

Database privileges are tested automatically against an isolated environment.

## Reproducibility and Engineering Validation

- 84 automated tests verified in two local Python environments.
- Portable dependency lock with integrity hashes.
- Five regenerated forecasting artifacts matched their original SHA-256 hashes.
- Transaction rollback, duplicate prevention and corruption detection verified.
- GitHub Actions workflow for synthetic forecasting and PostgreSQL regression tests.

Verification evidence is available in docs/evidence.

See docs/reproducibility.md for the execution workflow.

## Legacy Inventory Planning

The earlier development implementation includes illustrative inventory
replenishment recommendations and agent-facing retrieval functions.

These historical outputs remain separate from the hardened forecast publication
schema.

Inventory balances, supplier lead times, inventory risk and replenishment
recommendations in the original implementation are simulated.

They must not be interpreted as actual Walmart operational records.

The hardened forecasting publication explicitly disables automatic inventory
actions.

## Limitations and Future Integration

This repository is a production-oriented reference implementation, not a
commercially deployed forecasting service.

- Historical sales may be censored by unavailable inventory.
- High daily SKU-level forecasting errors remain.
- One final temporal holdout does not establish future generalization.
- Prediction intervals are empirical, not guaranteed.
- No actual inventory savings or service-level improvements have been measured.
- Live ingestion, scheduled retraining, drift monitoring and deployment security
  require additional operational infrastructure.

Downstream inventory simulation and AI-assisted analytics should consume
versioned forecast evidence from the approved views.

Business calculations should remain deterministic wherever possible,
rather than delegating forecast generation or arithmetic to an LLM.

## Data Source

Walmart M5 Forecasting dataset.

Source datasets and generated forecast artifacts are not distributed with
this repository.
