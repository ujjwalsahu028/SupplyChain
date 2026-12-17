# Architecture and data dictionary

```
data.generate → quality → features → history.parquet → analytics.verify → SQLite
                              ↓
                         model.train → pipelines + reports → api
                              ↓
                     publish_demo → demo → dashboard
```

The notebooks consume the local artifacts. The dashboard reads a snapshot and calls Python inference directly. The HTTP process loads cached pipelines separately. Both require trusted model files. The SQLite mart is rebuilt offline and can be deleted and regenerated.

| Field | Meaning |
|---|---|
| id | Sequential synthetic shipment key |
| ordered, dispatch, deadline, delivered | UTC instants at minute resolution |
| country, origin, destination | Domestic market, synthetic hub and delivery zone |
| warehouse, route, carrier | W0–W11, R0–R59 and C0–C3 |
| service | Standard or Express |
| km, kg | Simulated lane distance and parcel mass |
| rain, load | Country-day rain flag and dispatch workload relative to capacity |
| processing, budget | Hours elapsed since order and remaining until promise |
| hour, weekday | UTC dispatch hour and Monday-based day starting at zero |
| carrier_rate, route_rate | Smoothed fraction of known outcomes late |
| route_hours | Smoothed completed transit mean in hours |
| prior_load, volume | Smoothed historical warehouse load and prior 24-hour dispatch count |
| hours, late | Delivered minus dispatch in hours and strict missed-deadline indicator |
| eta, risk | Forecast transit hours and probability of lateness |

SQLite stores hub metadata in warehouses, lane attributes in routes, carrier identifiers in carriers, order and promise fields in shipments, and dispatch and delivery observations in events. The facts view derives durations and labels. Only dispatch events carry load and rain. Query specifications are internal constants. Bind start as an ISO date.
