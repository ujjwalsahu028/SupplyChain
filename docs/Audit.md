# SupplyChain pre-publication audit

**Scope** — Synthetic dispatch predictions for portfolio review. No production validation or financial outcomes. The local main branch had no commits when reviewed. Selection can be reproduced from source, but past exploratory decisions cannot be reconstructed from version history.

## Evidence

Run the README commands in order from the project root. The original release stored aggregate candidate scores, model pipelines, reference predictions and holdout predictions. Row-level validation scores were missing. The audit replayed the eight training candidates against the existing dispatch history and retained their validation predictions locally. Future builds retain them by default. The frozen demo models and test predictions were preserved.

[Audit code](../audit.py) checks the saved data against seed 42, rebuilds the historical features independently with as-of joins and rolling windows, checks model inputs and predictions, compares candidate and holdout metrics using ranks and counts, and replays calibration, permutation importance, segment scores, earlier folds, drift and hypothetical queue decisions. The published data snapshot occupies about 10.8 MiB. Load joblib files only from a trusted build.

## Chronology and leakage

57,559 labels were available before August 1. The 16,355 validation rows were dispatched from August 1 and delivered before October 1. Test dispatches start November 1 and number 16,628. All dates refer to 2025 UTC. The October gap keeps October dispatches out of model fitting and selection. The retrospective May–July folds reuse later family selection and thresholds.

Carrier and route delay rates and route duration use deliveries strictly before each dispatch. Warehouse history uses preceding dispatch loads. Volume counts dispatches in the previous 24 hours including the left edge and excluding ties at the right. These checks cover all 100,000 rows. Test outcomes enter subsequent history only after completion. This assumes immediate event ingestion. Warehouse history measures load, not historical warehouse delivery success.

Scaling and one-hot encoding fit only on training rows. There is no imputation. Quality checks stop training on missing inputs. The duration baseline and the delivery promise both use dispatch-time information. Remaining promise time strongly predicts transit because the simulator derives both from nominal lane time. A real promise policy change could invalidate this relationship.

## Duration comparison

| Validation model | MAE h | RMSE h | Median absolute error h | Bias h |
|---|---:|---:|---:|---:|
| Mean dummy |16.017|20.545|13.993|−0.362|
| Historical route |9.921|13.666|7.450|−0.391|
| Ridge |8.407|11.841|6.161|−0.042|
| Random forest |8.561|12.017|6.297|0.251|
| Histogram boosting |8.457|11.927|6.223|−0.043|

Frozen Ridge reached 8.961 MAE and 12.575 RMSE against historical route 10.609 and 14.693 hours on test. The 15.5% MAE reduction is plausible for a largely additive generator with noisy transit and rare disruptions.

## Late-risk comparison

Confusion counts are TN / FP / FN / TP. A zero precision with no flags uses the configured zero-division convention.

| Cohort and model | Cutoff | AP | ROC AUC | Precision | Recall | F1 | Brier | Counts |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Validation dummy |.50|.1012|.5000|0|0|0|.0910|14700 / 0 / 1655 / 0|
| Validation logistic |.50|.2215|.7096|.4412|.0091|.0178|.0858|14681 / 19 / 1640 / 15|
| Validation forest |.50|.2084|.7022|0|0|0|.0864|14700 / 0 / 1655 / 0|
| Validation histogram boosting |.50|.2065|.7055|.4167|.0030|.0060|.0863|14693 / 7 / 1650 / 5|
| Validation logistic |.13|.2215|.7096|.2092|.4955|.2942|.0858|11600 / 3100 / 835 / 820|
| Test training prior |.13|.1691|.5000|0|0|0|.1458|13817 / 0 / 2811 / 0|
| Test carrier history |.13|.2066|.5737|.2246|.3116|.2611|.1436|10793 / 3024 / 1935 / 876|
| Test logistic |.13|.3273|.7151|.2577|.7602|.3850|.1290|7663 / 6154 / 674 / 2137|

Minimum validation MAE and maximum validation AP selected the two families. Maximizing validation F1 over 0.10–0.80 at 0.01 increments chose 0.13. The test results did not determine these choices in the reviewed code. Prevalence rose from 10.12% in validation to 16.91% on test. Higher AP across periods does not establish better discrimination. The top 100 test scores captured 58 of 2,811 late shipments.

## Drift investigation

The reference consists of 8,000 seeded training records scored in sample. Current means all 16,628 test records. Numeric bins are right-closed reference deciles with infinite tails and collapsed duplicate boundaries. PSI sums (p − q) × ln((p + ε)/(q + ε)). The implementation uses ε = 0.0001 inside the logarithm. An independent count using insertion positions reproduced all four figures. No missingness changed.

| Feature | Reference mean | Test mean | PSI | Empty test bins | PSI at ε = 0.001 |
|---|---:|---:|---:|---:|---:|
| Carrier rate |.0946|.1036|4.694|6|3.315|
| Prior warehouse load |.5806|.5971|3.625|2|3.106|
| Dispatch load |.5814|.7803|1.268|0|1.247|
| Predicted risk |.0969|.1597|.495|0|.491|

- Four carrier averages occupy only four bins in the holdout. Carrier PSI was already 4.023 in September and 3.199 in October. Historical warehouse load PSI was 2.640 in October. Cumulative averages concentrate as history grows. Sparse bins amplify PSI even with modest changes in the mean. Seasonality alone cannot explain these values.
- Current load PSI moved from 0.003 in October to 1.292 in November. The generator explicitly adds 0.20 to peak load and raises rain probability from 0.17 to 0.40. Observed rain exposure rose from 15.94% in the training sample to 44.14% in test.
- Risk shifted alongside these inputs. The analysis does not isolate each input's causal contribution. Inspect entity-level history, seasonal comparators and label maturity before taking action on alerts.

## Hypothetical decisions

The common eligibility floor is 0.35 and capacity is 20 per UTC day. A review costs 5 units. Expected net per action equals probability × 0.40 × avoidable loss − 5. Standard loss is 60 units and Express loss is 90. Value ranking excludes nonpositive net values. Both policies break ties by ascending ID. The independent replay matched every selected ID.

| Ranking | Reviews | Daily maximum | Expected net | Label replay net |
|---|---:|---:|---:|---:|
| Risk |899|20|6,965.80|6,653|
| Value |899|20|7,291.77|7,193|

The expected difference is 325.97 units. Replay still assumes 40% efficacy. Both policies see the complete daily batch. Live use requires a cutoff or sequential allocation and experimental evidence for intervention effects.

## Local release checks

The clean Python 3.12.10 environment passed dependency checks and all 13 tests, including FastAPI and all 12 dashboard pages. Ruff, compilation, all 12 SQL comparisons and the separate audit passed. Starlette emitted an AnyIO deprecation warning and Jupyter used a Windows event-loop fallback. Streamlit health returned HTTP 200.

All three notebooks executed. The EDA and decisions HTML reports matched their previous hashes. The prediction report gained one HTML block boundary between two printed dictionaries. Joining those blocks reproduced the original SHA-256 exactly.

Only publication candidates were reviewed for sensitive content. The source and documents consistently use SupplyChain. No obvious secrets, private paths, customer identifiers or virtual environments were found in those files. A fresh checkout still needs the README build for local API artifacts and SQLite.

## Deployment observations

The standalone dashboard uses dashboard.py and cached local demo artifacts. It requires no API host. The API reads separate artifacts and expects trusted dispatch features. A local Windows run under concurrent audit load took 37.7 seconds to reach Streamlit HTTP health. A separate AppTest process took 76.4 seconds including imports to render the overview, peaked at 285.4 MiB working set and reran in 3.1 seconds. These are single measurements of different processes. They are not additive and do not predict hosted latency or concurrent capacity.
