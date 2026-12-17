# Validation and interpretation

The seed is 42. At dispatch the feature builder searches ordered completion times within carrier and route using a strict left boundary. Numerators and counts include only previously delivered rows. Ten pseudo-observations contribute 25% lateness, 40 transit hours and 0.6 load. Prior load uses earlier dispatches and volume uses the preceding 24 hours. Outcomes are assumed visible immediately upon delivery.

Training ends before August 2025. Validation dispatches begin August 1 and must be delivered before October. October provides a gap. Test dispatches start November 1 and include all subsequent completions. Rows outside supervised splits still contribute history when available. The cutoffs can underrepresent long transits near training and validation boundaries. Model parameters remain frozen while features update as new labels arrive.

Each candidate fits scaling and one-hot encoding only to training records. The comparison uses fixed estimator settings, choosing by MAE and average precision. The validation F1 grid spans 0.10 through 0.80 by 0.01. The operational risk floor is independent. Rolling May–July replays refit the chosen families on earlier completed records. They are retrospective diagnostics because family and threshold selection use later validation data.

Bias means prediction minus actual. Top-100 metrics rank the full cohort or segment with chronological tie order. Calibration groups use test prediction deciles. Duration bands use actual outcomes for diagnosis only. Confusion counts are TN, FP, FN and TP. The duration baseline uses the smoothed historical route mean.

Permutation scores average three shuffles on 1,500 validation rows. Positive numbers indicate increased MAE or reduced average precision. Local sensitivity substitutes one training median or mode and reports original minus modified prediction. These changes need not sum to a prediction and may produce inconsistent geographic combinations. Neither method estimates causal effects.

Monitoring compares 8,000 seeded training rows with test records. Numeric bins use training deciles with duplicated edges collapsed and infinite tails. Category frequencies use the union of values. Missing entries have a dedicated bin. PSI sums frequency differences times log ratios with 0.0001 smoothing in the logarithm. Investigate drift alongside missingness, score shifts, completed-label MAE and Brier score. Recent cohorts may still be censored. Reference predictions are in-sample. No live telemetry is collected.
