# SupplyChain — Delivery Delay Prediction & Logistics Intelligence

**Predict Delivery Delays, Identify Logistics Bottlenecks & Prioritize At-Risk Shipments**

> **Synthetic portfolio project.** All 100,000 shipments were generated locally with seed 42. No customer or company records. All intervention economics are hypothetical.

A regional dispatcher can estimate transit time, assess the chance of missing a promise, inspect warehouse and route performance and allocate a limited number of reviews. Six domestic markets cover Singapore, Malaysia, Indonesia, Thailand, Vietnam and the Philippines.

Dispatches span 2025-01-01 00:00 through 2025-12-31 23:56 UTC. Overall, 11,002 shipments were late (11.002%). The November–December holdout was harder, with 16.91% late. Ridge achieved **8.96 hours MAE** and logistic regression achieved **0.327 average precision**. A supervisor reviewing the top 100 scores in that entire period would encounter 58 late shipments.

## Run with Python 3.12

From the repository root, create and activate a Python 3.12 virtual environment. On Windows use `py -3.12 -m venv venv` followed by `.\venv\Scripts\Activate.ps1`. On Linux use `python3.12 -m venv venv` and `source venv/bin/activate`.

```sh
python -m pip install -r dev.txt
python model.py
python analytics.py
python publish_demo.py
python audit.py
python -m pytest -q test_supply.py
ruff check .
python -m streamlit run dashboard.py
```

Run `python -m uvicorn api:app` in a separate activated terminal. The included demo/ snapshot also supports dashboard-only startup with requirements.txt. The build regenerates artifacts/ and publish_demo.py copies a local snapshot without network publishing. Rebuild before opening the notebooks with the project kernel.

## Evidence and code

The [publication audit](docs/Audit.md) compares the saved predictions with independent calculations. The training run writes row-level candidate predictions to `artifacts/validation.parquet` for local verification.

- [Generator and dispatch histories](data.py) and [quality report](demo/quality.json) cover event order, labels, references, numeric validity and timezones.
- [SQLite analytics](analytics.py) builds five tables, a view and 12 parameterized analyses with independent Pandas checks. Rebuilding replaces the generated mart.
- [Training and evaluation](model.py) uses 57,559 training, 16,355 validation and 16,628 holdout dispatches. Gap and pending-label records contribute eligible history only.
- [Scorecard](demo/report.json), [segment errors](demo/segments.csv), [backtests](demo/rolling.csv), [permutation effects](demo/importance.csv) and [calibration](demo/calibration.csv) support the [model card](docs/ModelCard.md).
- [Decision and monitoring logic](operations.py) powers the [dashboard](dashboard.py). The default replay allocated 899 reviews under each active policy. Modeled net value was 7,292 units for value ranking versus 6,966 for risk ranking. The same policies scored 7,193 and 6,653 using realized late flags and assumed success. No savings were observed in a real operation.
- [FastAPI service](api.py), [example input](demo/request.json), [tests](test_supply.py) and [CI](.github/workflows/check.yml) cover inference and regeneration.

## Notebook walkthrough

| Notebook | Executed report |
|---|---|
| [Logistics EDA](01_logistics_eda.ipynb) | [Quality and operations](docs/01_logistics_eda.html) |
| [Prediction](02_delivery_prediction.ipynb) | [Temporal experiments and errors](docs/02_delivery_prediction.html) |
| [Decisions](03_operational_decisions.ipynb) | [Capacity and monitoring](docs/03_operational_decisions.html) |

## Guides

[Architecture and dictionary](docs/Architecture.md) · [Methodology](docs/Methodology.md) · [Business case](docs/Business.md) · [API and deployment](docs/API.md) · [40 interview questions](docs/Interview.md)
