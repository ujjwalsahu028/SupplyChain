# Business case and methodology

A daily supervisor has fewer investigation slots than shipments. Use the ETA to plan arrivals and the risk queue to select cases. Inspect processing time by hub before attributing late outcomes to a carrier. Compare similar lanes and service levels and check sample sizes.

Every simulated shipment is domestic. Hub, lane, season, weather and parcel weight shape the forecast problem. Peak months increase congestion and rain exposure. Random disruptions and right-skewed transit errors create overlap. The promise reflects nominal travel and processing pressure. No customer identifiers or proprietary records are involved.

## Decision assumptions

Default daily capacity is 20. Eligible scores reach 0.35. A review costs 5 illustrative currency units. Assume a 40% chance of avoiding loss on an otherwise late shipment. Standard loss is 60 and Express receives a 1.5 multiplier. At 50% risk an Express review has expected net benefit of 13 units (0.5 × 0.4 × 90 − 5).

Risk ranking fills eligible slots by probability. Value ranking orders by expected net benefit and skips nonpositive actions. Both use shipment ID to break ties. Replay substitutes the observed late flag for probability while retaining assumed efficacy. The no-action comparator has zero incremental value. The daily batch sees every dispatch that day, so live operations would need staged allocation or a cutoff. Use a randomized pilot before interpreting modeled savings as achievable. Track review time, customer complaints, actual costs and regional access alongside late rates.
