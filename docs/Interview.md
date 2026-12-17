# Interview practice

## Business and data

1. **Who acts on the scores?** A dispatch supervisor allocates a daily review budget.
2. **Why simulate?** The exercise needs linked dispatch conditions and outcome timestamps with clear provenance. Simulation supplies both while limiting external validity.
3. **Why two targets?** A duration estimate supports planning. A probability captures uncertainty around a specific deadline.
4. **When is delivery late?** Only a delivery strictly after the deadline counts.
5. **Why separate processing?** The order can wait hours before dispatch, reducing the remaining promise window.
6. **Why UTC?** It makes comparisons across hubs unambiguous. Local shifts would require timezone mappings.
7. **What creates residual uncertainty?** Multiplicative transit noise and random disruptions remain hidden at dispatch.
8. **What would you collect next?** As-of scan availability, real schedules, costs and intervention outcomes.

## SQL and validation

9. **Why normalize?** A route determines hub and distance. Repeating them invites conflicting records.
10. **What is the event grain?** One event per shipment and event type. Repeat scans would require an event sequence.
11. **What does LAG compare?** The prior observed monthly rate for the same carrier.
12. **How are ties ranked?** Dense ranks share positions and skip no numbers.
13. **Why bind dates?** SQLite handles the value separately from the fixed SQL structure.
14. **How are joins tested?** Independent frame comparisons include keys, counts, averages and ranks or lags.
15. **Why reject duplicates?** They overweight lanes and can place copies on both sides of a split.
16. **What does a negative duration imply?** Clock or sequence errors require investigation before fitting.

## Modeling

17. **Why avoid random splits?** Later logistics regimes would inform earlier predictions.
18. **Why purge pending labels?** A trainer cannot observe their outcomes at the cutoff.
19. **How are simultaneous events handled?** Left insertion excludes all outcomes at the dispatch instant.
20. **How is cold start handled?** Ten equivalent prior observations stabilize initial rates and means.
21. **Can earlier test labels inform later dispatches?** Yes after delivery, under the immediate ingestion assumption. Model parameters remain frozen.
22. **Why Ridge?** Shrinkage stabilizes correlated route and hub indicators.
23. **Why scale?** Linear penalties otherwise depend on measurement units.
24. **Why try forests?** Averaging randomized trees can capture nonlinear interactions.
25. **Why histogram boosting?** Binned splits reduce search cost while successive trees correct residual errors.
26. **Why MAE?** It expresses typical absolute planning loss in hours.
27. **What does RMSE reveal?** Large misses receive disproportionate weight.
28. **What does positive bias mean?** Predicted hours exceed actual hours on average.
29. **Why average precision?** It summarizes precision over recall increments and reflects prevalence.
30. **Why inspect Brier score?** Squared probability error penalizes confident mistakes.
31. **Why can a good AUC disappoint?** Ranking can be useful while probabilities misstate expected costs.
32. **What is recall at 100?** The share of all late shipments among the 100 highest scores in the evaluation cohort.
33. **Why stratify errors?** Pooled averages can conceal persistent regional underestimation.
34. **What limits permutation importance?** Redundant predictors can mask each other and shuffled combinations can be unrealistic.

## Operations

35. **When is review profitable in expectation?** When probability times success times avoidable loss exceeds expense.
36. **Why might capacity go unused?** Additional reviews can have negative modeled value.
37. **How would you estimate intervention lift?** Randomize eligible reviews within comparable risk strata and compare late rates.
38. **What can PSI detect?** Changes in binned frequencies, including seasonal changes with stable model quality.
39. **Why wait for mature cohorts?** Faster deliveries report earlier and bias partial error estimates.
40. **How would you roll back?** Restore the previous validated model, preprocessing and feature contract together.
