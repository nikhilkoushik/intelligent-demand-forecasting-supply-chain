# Forecasting Reproducibility Guide

## 1. Environment

Verified local environment:

- Python 3.12.10
- PostgreSQL 18.6
- macOS ARM64
- uv
- LightGBM 4.7.0

The production dependency specification and lock are separate from the
original notebook environment.

Create an isolated environment:

    uv venv --python 3.12.10 .venv
    source .venv/bin/activate
    uv pip sync --require-hashes requirements-production.lock

LightGBM requires the appropriate native OpenMP runtime for the operating
system. Install libomp on macOS or libgomp1 on Ubuntu when required.

## 2. Source Data

Obtain the original M5 Forecasting dataset through its authorized distribution.

Place the following files in data/raw:

- sales_train_validation.csv
- sales_train_evaluation.csv
- calendar.csv
- sell_prices.csv

The forecasting experiment uses historical sales and calendar information.
The price dataset was used for exploratory availability-context analysis,
not as verified inventory evidence.

Compare source fingerprints against the committed evidence in:

    docs/evidence/reproduction_manifest.json
    docs/evidence/evaluation_receipt.json

Do not commit raw datasets or database credentials.

## 3. Reproduce Frozen Forecasts

From a fresh clone, generate the historical forecast bundle:

    python -m src.forecasting.freeze_forecasts --output artifacts/production/final_evaluation_v1

This trains the calibration model using history through d1885 and the
final model using history through d1913.

The final holdout sales file is not loaded during forecast generation.

The generation command refuses to overwrite an existing output directory.

For an existing verified local reference bundle, use a different output
directory and enable full-content comparison:

    python -m src.forecasting.freeze_forecasts --output artifacts/production/reproduction_v1 --compare-reference artifacts/production/final_evaluation_v1

The original local reproduction matched all five reference artifact
SHA-256 hashes exactly.

Different dependency builds, operating systems and hardware may produce
different numerical results or serialized file hashes.

For a fresh clone, compare generated artifact hashes against
docs/evidence/original_forecast_manifest.json.

Do not claim exact reproduction when any artifact differs.

The generated manifest itself may have a different hash because it records
execution timing and additional source provenance.

## 4. Final Historical Evaluation

After generating and freezing forecasts, execute:

    python -m src.forecasting.evaluate_holdout

This assesses observed sales from d1914 through d1941.

The evaluator verifies forecast artifacts and historical source-content
parity before reporting forecast metrics and empirical interval coverage.

It does not retrain models or modify model-selection rules.

Evaluation output is stored within the forecast bundle's evaluation directory.

Compare the resulting aggregate metrics with the committed evidence under
docs/evidence.

Never use final evaluation outcomes to tune the same frozen experiment.

## 5. PostgreSQL Provisioning

Create a fresh isolated database:

    createdb -T template0 demand_forecasting_dev

Apply the database schema and security migrations:

    psql -X -v ON_ERROR_STOP=1 -d demand_forecasting_dev -f sql/04_forecast_publication.sql

    psql -X -v ON_ERROR_STOP=1 -d demand_forecasting_dev -f sql/05_forecast_reader_permissions.sql

Set the restricted reader password interactively:

    psql -X -d demand_forecasting_dev -c '\password sc_forecast_reader'

These migrations deliberately target the development database.

Do not run them against the original forecasting or inventory database.

## 6. Publish Forecasts

Calculate the fingerprint of the newly generated manifest:

    MANIFEST_SHA=$(python -c 'import hashlib; from pathlib import Path; print(hashlib.sha256(Path("artifacts/production/final_evaluation_v1/manifest.json").read_bytes()).hexdigest())')

After independently verifying the artifacts and evaluation evidence, publish
the forecast bundle:

    python -m src.forecasting.publish_forecasts --expected-manifest "$MANIFEST_SHA"

The publication command validates policy and artifact fingerprints,
evaluation evidence, forecast populations and cumulative forecast consistency.

All forecast records are inserted within one PostgreSQL transaction.

Repeat the same command to verify idempotency:

    python -m src.forecasting.publish_forecasts --expected-manifest "$MANIFEST_SHA"

The second execution should report already_published and successful content
reconciliation.

## 7. Automated Tests

Database-independent execution:

    python -m pytest tests -q

Database publication and security tests will be skipped unless explicitly
enabled.

Complete suite against the isolated development database:

    FORECAST_PUBLICATION_TESTS=1 python -m pytest tests -q -ra

84 tests were verified locally in both the original environment and a newly
created locked-dependency environment.

GitHub Actions provisions a separate PostgreSQL test container and runs
all mandatory regression tests.

The full M5 training process is not executed in routine CI because it
requires the external dataset and additional computational resources.

## 8. Security and Downstream Consumers

Forecast-reading applications must use sc_forecast_reader and approved
forecast_v2 analytical views.

Applications must preserve the run identifier, assessment type,
forecast target, policy fingerprint and review flags.

Do not interpret missing intervals as zero demand.

Do not convert forecasts directly into real replenishment orders without
verified operational inventory, lead times, costs and approval controls.

The local role configuration is not a substitute for deployment-specific
network security, secrets management, authorization boundaries and monitoring.

## 9. Evidence

The docs/evidence directory contains compact historical evaluation results,
the original forecast manifest, reproduction manifest and evaluation receipt.

The original and reproduced forecasting artifact hashes matched on the
verified local machine.

The reported forecasting metrics describe a reserved historical period.
They do not establish guaranteed future performance or actual inventory savings.
