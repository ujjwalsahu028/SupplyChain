# SupplyChain — Delivery Delay Prediction & Logistics Intelligence

**Predict transit time, spot bottlenecks and decide which shipments to review first.**

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.57.0-B42336?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.2-135E75?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.121.3-00796B?logo=fastapi&logoColor=white)
[![Verify on main](https://github.com/ujjwalsahu028/SupplyChain/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/ujjwalsahu028/SupplyChain/actions/workflows/check.yml)

[Results](#key-results) · [Architecture](#solution-architecture) · [Models](#machine-learning-methodology) · [Dashboard](#interactive-dashboard) · [Notebooks](#jupyter-notebooks) · [API](#fastapi) · [Run locally](#installation-and-reproduction) · [Audit](docs/Audit.md)

## Executive Summary

A dispatch supervisor has 20 review slots today. Which shipments should the team investigate, and how much does a missed promise matter for each customer? SupplyChain explores that decision using 100,000 synthetic domestic shipments across six Southeast Asian markets.

At dispatch, one model estimates remaining transit time and another estimates the probability of missing the promised deadline. Analysts can use SQL and the dashboard to compare warehouse processing times, examine carrier performance by route and identify where forecasts are least reliable. Operations managers can then compare queues ranked by delay probability or by the expected value of a review.

The evaluation follows shipments in chronological order and reserves November and December for a replay of peak-season operations. All shipments are simulated. The financial scenarios illustrate how assumptions influence priorities, and no intervention was tested on real customers.

## Key Results

**Synthetic test set · November–December 2025 · 16,628 dispatches · 2,811 late deliveries**

| Question | Model | Test result |
|---|---|---|
| How long will transit take? | Ridge Regression | **8.961 h MAE** · 12.575 h RMSE |
| How much does that improve on route history? | Ridge vs historical route mean | **15.5% lower MAE**, down from 10.609 h |
| Which shipments are likely to miss their promise? | Logistic Regression | **0.3273 average precision** · 0.7151 ROC-AUC |
| What happens at the validation-selected threshold of **0.13**? | Logistic Regression | **76.02% recall** · 25.77% precision |

**Precision@100 was 58%.** Of the 100 highest scores across the entire two-month test period, 58 shipments arrived late. The overall test late rate was 16.91%. The [daily intervention simulation](#operational-decision-intelligence) uses a separate capacity rule.

[Saved metrics](demo/report.json) · [Errors by segment](demo/segments.csv) · [Model card](docs/ModelCard.md)

## Business Problem

A parcel can move quickly and still arrive late. Warehouse congestion consumes part of the delivery window before dispatch. After dispatch, distance, weather and carrier performance affect the remaining journey.

A team managing limited review capacity needs to distinguish three decisions.

- **Estimate arrival.** Add predicted transit hours to the dispatch timestamp to estimate arrival time.
- **Investigate delays.** Separate order-to-dispatch processing time from transit time and compare carriers on similar routes.
- **Allocate reviews.** Decide whether the chance of avoiding a missed promise justifies the cost of a review.

## Solution Architecture

```mermaid
flowchart TD
    A["data.py · Simulate and validate shipments"] --> B["Dispatch features and time splits"]
    B --> C["model.py · Train and select pipelines"]
    B --> D["history.parquet"]
    D --> E["analytics.py · SQLite and Pandas checks"]
    C --> F["artifacts/ · Pipelines, predictions and reports"]
    D --> G["publish_demo.py · Backtests and local export"]
    F --> G
    F --> H["api.py · FastAPI"]
    G --> I["demo/ · Saved snapshot"]
    I --> J["dashboard.py · Streamlit"]
    K["operations.py · Ranking and drift"] --> J
    I --> L["audit.py · Independent checks"]
    F --> L
```

The dashboard reads a local snapshot and runs inference in Python. It can operate independently of FastAPI. The API loads the saved pipelines on first use and caches them. Neither interface retrains a model on request.

## Dataset

[The generator](data.py) uses seed 42 to create **100,000 synthetic shipments** across Singapore, Malaysia, Indonesia, Thailand, Vietnam and the Philippines. The network contains 12 warehouses, 60 domestic routes, four carriers and two service levels. No customer or proprietary logistics records are used.

Dispatches span 1 January to 31 December 2025 in UTC. **11,002 shipments arrived late (11.002%)**. A delivery exactly at its deadline counts as on time.

| Target | Definition |
|---|---|
| Transit duration | Hours from dispatch to delivery |
| Late delivery | Actual delivery timestamp strictly after the promised deadline |

Route distance and service level shape nominal transit time. The simulation adds workload, rain, parcel weight, carrier variation and random disruptions. November and December have higher simulated warehouse load and rain probability.

The build checks duplicate IDs, missing values, UTC timestamps, event order, distance and weight bounds, warehouse and carrier IDs, and target consistency. Any violation stops training. The [quality report](demo/quality.json) records zero violations for this snapshot.

## Exploratory Data Analysis

The [SQLite analysis](analytics.py) joins five normalized tables through a shipment-level view. Twelve parameterized queries use conditional aggregation, common table expressions, `DENSE_RANK` and `LAG` to compare groups and track changes over time. Pandas independently checks the results.

| Full-year finding | Operational question |
|---|---|
| Express averaged **34.14 h** in transit versus **46.43 h** for Standard, yet missed **11.49%** of promises versus **10.79%**. | Do Express deadlines leave enough time after processing? |
| Philippine warehouses W11 and W10 averaged **5.32 h** and **4.53 h** in processing, respectively. | Does the gap persist at comparable workload levels? |
| Carrier C3 missed **14.58%** of promises, compared with **7.91%** for C0. | How much of the gap remains within the same route and service level? |
| The late rate was **20.49%** on rainy dispatches and **8.32%** otherwise. | Should supervisors reserve more review slots on rainy days? |

These comparisons describe the simulator. Route mix and promise windows can affect rankings. [Explore the EDA notebook](01_logistics_eda.ipynb).

## Feature Engineering

**Prediction time is the instant of dispatch.** The model receives 18 features. The actual delivery time, realized transit duration and final late flag are excluded from inference.

| Feature group | Availability rule |
|---|---|
| Shipment and lane | Country, warehouse, carrier, service, route, distance and weight are known at dispatch. |
| Operating conditions | UTC hour, weekday, rain, load, elapsed processing hours and remaining promise hours use the current snapshot. |
| Delivery history | Carrier and route late rates plus mean route duration use only deliveries completed **strictly before** dispatch. |
| Warehouse history | Prior mean load excludes simultaneous dispatches. Volume counts the preceding 24 hours, including the left boundary. |

Ten prior observations smooth initial rates and means. For example, a new carrier starts with a 25% late-rate prior. Historical features update as outcomes become available, including during the test period. Model parameters stay fixed. The [audit](audit.py) independently reconstructs histories with as-of joins and rolling windows.

## Machine Learning Methodology

### Chronological evaluation

| Period | Rows | Eligibility and purpose |
|---|---:|---|
| Training | 57,559 | Delivered before 1 August 2025. Fit preprocessing and estimators. |
| Validation | 16,355 | Dispatched from 1 August and delivered before 1 October. Select models and the classification cutoff. |
| Test | 16,628 | Dispatched from 1 November. Evaluate the frozen selections through year-end. |

October separates validation from testing. Shipments still awaiting delivery at a training or validation cutoff are excluded from that supervised sample. Gap and excluded rows can contribute historical information once available. This is why the three row counts sum to less than 100,000.

Each pipeline fits numeric scaling and one-hot encoding on training data only. The build rejects missing inputs. Model selection minimizes validation MAE for duration and maximizes validation average precision (AP) for lateness.

### Duration models on validation data

| Model | MAE (h) | RMSE (h) |
|---|---:|---:|
| Mean dummy | 16.017 | 20.545 |
| Historical route mean | 9.921 | 13.666 |
| **Ridge Regression** | **8.407** | **11.841** |
| Random Forest | 8.561 | 12.017 |
| Histogram Gradient Boosting | 8.457 | 11.927 |

### Late-risk models on validation data

| Model | AP ↑ | ROC-AUC ↑ | Brier score ↓ |
|---|---:|---:|---:|
| Training prevalence dummy | 0.1012 | 0.5000 | 0.0910 |
| **Logistic Regression** | **0.2215** | **0.7096** | **0.0858** |
| Random Forest | 0.2084 | 0.7022 | 0.0864 |
| Histogram Gradient Boosting | 0.2065 | 0.7055 | 0.0863 |

After model selection, a validation search from 0.10 to 0.80 in steps of 0.01 chose **0.13** by maximum F1. The [audit report](docs/Audit.md) includes confusion matrices and comparisons at the common 0.50 cutoff.

### Holdout diagnostics

On test, logistic regression achieved AP of **0.3273** against **0.2066** for the historical carrier rate. Prevalence rose from 10.12% in validation to 16.91% in test, so the increase in AP across periods alone cannot establish improved ranking.

Ridge MAE ranged from **5.68 h in Singapore** to **10.97 h in Indonesia**. The [May–July backtests](demo/rolling.csv) show earlier performance of the selected model families. Those folds are retrospective diagnostics because family selection used later validation data.

[Permutation importance](demo/importance.csv) measures validation score changes after shuffling one feature. The dashboard also shows how each prediction changes when one feature resets to its training median or mode. Correlated inputs limit causal interpretation.

## Operational Decision Intelligence

The [queue simulator](operations.py) considers shipments with risk of at least **0.35** and allows **20 reviews per UTC day**. The risk floor controls eligibility for scarce reviews. It is independent of the 0.13 classification cutoff.

**Expected net benefit per review** = late probability × assumed success probability × avoidable loss − review cost.

The default scenario assumes a review costs 5 units and prevents the loss on 40% of otherwise late shipments. A missed Standard promise costs 60 units and an Express promise costs 90. At 50% risk, an Express review has an expected net benefit of 13 units.

| Daily ranking policy | Reviews | Expected net benefit |
|---|---:|---:|
| No intervention | 0 | 0.00 |
| Highest delay probability first | 899 | 6,965.80 |
| Highest positive expected net benefit first | 899 | **7,291.77** |

Value ranking improved modeled net benefit by **325.97 hypothetical units** over the same test period and review count. Both policies use shipment ID to break ties. The replay sees a complete day's dispatches. Live allocation would need a cutoff or a way to reserve capacity for later arrivals.

**No savings were observed in a real operation.** A randomized pilot would be needed to estimate intervention effectiveness.

## Model Monitoring

The [monitoring module](operations.py) compares an 8,000-row training sample with the test period. It tracks missingness, category frequencies, feature and prediction distributions, and monthly MAE and Brier score as labels arrive.

| Signal | Population stability index (PSI) | Empty test bins |
|---|---:|---:|
| Historical carrier late rate | 4.694 | 6 |
| Historical warehouse load | 3.625 | 2 |
| Current warehouse load | 1.268 | 0 |
| Predicted late risk | 0.495 | 0 |

**Why did carrier history show the largest shift?** Four cumulative carrier averages occupied only four of ten training bins in the holdout. Empty bins amplify the log ratios in PSI. Increasing the smoothing constant from 0.0001 to 0.001 lowered carrier PSI from 4.694 to 3.315. Carrier PSI was already high before peak season.

Current load behaved differently. Its PSI rose from 0.003 in October to 1.292 in November, when the generator increased workload. The [drift investigation](docs/Audit.md#drift-investigation) shows why a supervisor should inspect seasonality, bin counts, [calibration](demo/calibration.csv) and completed cohorts before recommending retraining.

## Interactive Dashboard

Run [dashboard.py](dashboard.py) locally with the bundled snapshot. Filter by market and service, export CSV tables, or replay a dispatch with a different warehouse load and rain flag.

![Local Streamlit overview showing 100,000 synthetic shipments, weekly volumes and higher late rates towards year-end](docs/dashboard.png)

| Workspace | Sections |
|---|---|
| Network overview | 1. Executive Logistics Overview · 2. Shipment Analytics · 3. Delivery Performance |
| Operational comparisons | 4. Regional Performance · 5. Warehouse Bottlenecks · 6. Carrier & Route Intelligence |
| Dispatch forecasts | 7. Delivery Time Prediction · 8. Late Delivery Risk |
| Intervention planning | 9. Shipment Intervention Queue · 10. Operational Cost Simulator |
| Model review | 11. Model Evaluation · 12. Monitoring & Limitations |

## Jupyter Notebooks

The notebooks live at the repository root. Each HTML report contains the complete executed analysis. Download the HTML file and open it in a browser to view the rendered tables.

| Notebook | Main analysis | Executed report |
|---|---|---|
| [01 · Logistics EDA](https://github.com/ujjwalsahu028/SupplyChain/blob/main/01_logistics_eda.ipynb) | SQLite checks, regional patterns, processing and transit distributions | [HTML](docs/01_logistics_eda.html) |
| [02 · Delivery prediction](https://github.com/ujjwalsahu028/SupplyChain/blob/main/02_delivery_prediction.ipynb) | Feature replay, chronological splits, model comparison and segment errors | [HTML](docs/02_delivery_prediction.html) |
| [03 · Operational decisions](https://github.com/ujjwalsahu028/SupplyChain/blob/main/03_operational_decisions.ipynb) | Break-even risk, review capacity, policy comparisons and drift | [HTML](docs/03_operational_decisions.html) |

## FastAPI

The [service](api.py) accepts a complete dispatch snapshot. The caller supplies historical features computed as of dispatch. The API validates the fields and lane geography but cannot verify when external data became available.

| Endpoint | JSON response fields |
|---|---|
| `GET /health` | `status` (string), `synthetic` (boolean) |
| `GET /model-info` | `models` and `features` (string arrays), `threshold` (number), `synthetic` (boolean) |
| `POST /predict-duration` | `hours` (number) |
| `POST /predict-late-risk` | `probability` (number), `flag` (boolean) |

After [starting the API](#installation-and-reproduction), send the [same example dispatch](demo/request.json) to both models from the repository root. Use `curl.exe` in Windows PowerShell.

```sh
curl -H "Content-Type: application/json" --data-binary @demo/request.json http://127.0.0.1:8000/predict-duration
curl -H "Content-Type: application/json" --data-binary @demo/request.json http://127.0.0.1:8000/predict-late-risk
```

**Duration response**

```json
{"hours": 33.29068963757292}
```

**Late-risk response**

```json
{"probability": 0.09273865817169513, "flag": false}
```

Invalid inputs return HTTP 422. Missing model files return 503. Explore the local OpenAPI schema at `/openapi.json` or the interactive documentation at `/docs`.

## Project Structure

```text
SupplyChain/
├── .github/workflows/check.yml    CI workflow
├── .streamlit/config.toml         Dashboard theme
├── 01_logistics_eda.ipynb
├── 02_delivery_prediction.ipynb
├── 03_operational_decisions.ipynb
├── data.py                        Simulation, checks and dispatch features
├── analytics.py                   SQLite tables, queries and reconciliation
├── model.py                       Training, scoring and explanations
├── operations.py                  Queues, economics and monitoring
├── publish_demo.py                Backtests and local snapshot export
├── audit.py                       Independent validation
├── dashboard.py                   Streamlit entrypoint
├── api.py                         FastAPI entrypoint
├── test_supply.py                 Automated tests and HTML report generation
├── demo/                          Committed synthetic data, pipelines and reports
├── docs/                          Guides, audit and executed reports
├── artifacts/                     Generated locally and ignored by Git
├── requirements.txt               Runtime dependencies
├── dev.txt                        Runtime plus testing and notebook tools
├── pyproject.toml                 Ruff configuration
├── .gitignore
└── README.md
```

## Installation and Reproduction

Clone the repository and run commands from its root. Use Python 3.12 and load only trusted model files.

```sh
git clone https://github.com/ujjwalsahu028/SupplyChain.git
cd SupplyChain
```

**Windows PowerShell**

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS or Linux**

```sh
python3.12 -m venv venv
source venv/bin/activate
```

### Run the dashboard from the saved snapshot

```sh
python -m pip install -r requirements.txt
python -m streamlit run dashboard.py
```

The bundled snapshot supplies the data and trained pipelines. Stop the server with Ctrl+C before continuing in the same terminal.

### Reproduce the analysis and verify the results

```sh
python -m pip install -r dev.txt
python model.py
python analytics.py
python publish_demo.py
python audit.py
python -m pytest -q test_supply.py
ruff check .
```

The build regenerates `artifacts/`, including row-level validation predictions and the SQLite database. `publish_demo.py` refreshes the local `demo/` directory without uploading files. The notebook test executes all three notebooks and refreshes the HTML reports in `docs/`.

### Start the API after building the artifacts

```sh
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

## Quality Assurance

| Check | Verified outcome |
|---|---|
| [Pytest suite](test_supply.py) | **13 passed**, including API inference, serialization and simulator checks |
| SQL reconciliation | **12/12** query results matched Pandas |
| Jupyter execution | **3/3** notebooks completed on Python 3.12 |
| Streamlit AppTest | **12/12** sections opened without exceptions |
| Temporal leakage | Independent history reconstruction for all 100,000 rows, plus tests for tied timestamps and the volume window |
| [GitHub Actions](.github/workflows/check.yml) | [Successful Verify run on main](https://github.com/ujjwalsahu028/SupplyChain/actions/runs/50106333192) covering installation, lint, compilation, rebuild, audit and tests |

## Limitations and Future Work

| Limitation | Next validation step |
|---|---|
| Synthetic operations have no external validation. | Replay licensed shipment logs with actual scan ingestion times, cancellations and local shift calendars. |
| Promises and transit times share a simulated travel-time component. | Test sensitivity to alternative promise policies and evaluate prediction intervals. |
| The 0.13 cutoff generated **6,154 false positives** on test. | Evaluate workload, missed cases and probability calibration under realistic review constraints. |
| Success rates and avoidable losses are assumptions. | Randomize eligible reviews and measure net cost and customer outcomes. |
| Peak-season shifts and incomplete recent labels may distort monitoring. | Compare mature cohorts with seasonally matched reference periods. |
| Local startup checks do not establish cloud readiness. | Measure hosted latency, memory and concurrency. Add authentication and request limits before exposing the API. |

## Documentation

| Guide | Contents |
|---|---|
| [Business case](docs/Business.md) | Decision assumptions and pilot design |
| [Architecture and data dictionary](docs/Architecture.md) | Module boundaries, data fields and units |
| [Methodology](docs/Methodology.md) | Historical features, temporal validation and interpretation |
| [Model card](docs/ModelCard.md) | Intended use, test performance and model risks |
| [Publication audit](docs/Audit.md) | Independent metric checks, PSI sensitivity and policy reconciliation |
| [API and deployment](docs/API.md) | Input contract, hosting and operational checks |
| [Interview guide](docs/Interview.md) | 40 technical questions and answers |

## Author and Portfolio

**Ujjwal Sahu** · [GitHub](https://github.com/ujjwalsahu028) · [Portfolio](https://ujjwalsahu028.github.io/)
