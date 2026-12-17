# Model card • Dispatch simulation v1

**Intended use** — compare synthetic domestic shipments for human review. No customer promises, automated penalties or carrier sanctions. The models have no external validation.

## Selection on 16,355 August–September records

| Family | Duration MAE (h) | Late AP | ROC AUC |
|---|---:|---:|---:|
| Dummy |16.017|0.1012|0.5000|
| Historical route mean |9.921| — | — |
| Ridge and logistic regression |8.407|0.2215|0.7096|
| Random forests |8.561|0.2084|0.7022|
| Histogram gradient boosting |8.457|0.2065|0.7055|

Ridge and logistic regression won on validation. Differences from boosted regression were small. Fixed candidate settings reduce search cost but leave room for tuning. The F1 threshold selected on validation was 0.13. Candidate precision, recall and F1 in the validation table use 0.50 before threshold selection.

## Frozen November–December test

16,628 dispatches, 2,811 late (16.91%). MAE was 8.961 hours versus 10.609 for route history, a 15.5% reduction. RMSE was 12.575 hours, median absolute error 6.545 hours and mean signed error −0.548 hours. Singapore MAE was 5.68 hours and Indonesia MAE 10.97. Inspect route lengths before drawing regional conclusions.

AP was 0.3273 and ROC AUC 0.7151. At 0.13, precision was 0.2577, recall 0.7602 and F1 0.3850. The top 100 contained 58 late shipments, covering 2.06% of late shipments. Brier score was 0.1290. The highest risk decile averaged 40.8% predicted and 38.7% observed.

| Actual | Predicted on time | Flagged |
|---|---:|---:|
| On time |7663|6154|
| Late |674|2137|

The high number of false positives makes the threshold alone unsuitable for a small review team. Use the capacity policy. November and December MAE were 8.95 and 8.97 hours. May–July replay MAE ranged from 8.13 to 8.31 and AP from 0.180 to 0.205. The prevalence shift affects AP. These descriptive ranges do not establish confidence intervals.

## Monitoring and explanations

Rain, processing hours and carrier had the largest positive classification permutation effects. Remaining promise time dominated duration prediction because the generator ties promises to nominal travel. Changing the promise policy could break that association.

Training-sample versus holdout PSI reached 4.694 for carrier delay history, 3.625 for prior hub load, 1.268 for current load and 0.495 for predicted risk. Missingness stayed unchanged. Cumulative histories evolve as the sample grows, and the holdout intentionally includes peak conditions. Investigate changes in raw rates and calibration before retraining. Review mature labels separately to avoid early-return bias.

## Further work

Validate on licensed event logs with ingestion times and cancellation handling. Test local shift calendars, rolling histories, route-aware explanations, prediction intervals and recalibration on a fresh validation period. Estimate intervention benefits experimentally.
