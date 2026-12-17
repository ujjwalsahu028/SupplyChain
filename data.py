"""Synthetic domestic lanes. All timestamps UTC."""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "artifacts"
COUNTRIES = ["Singapore", "Malaysia", "Indonesia", "Thailand", "Vietnam", "Philippines"]
CAT = ["country", "warehouse", "carrier", "service", "route"]
NUM = [
    "km",
    "kg",
    "load",
    "rain",
    "hour",
    "weekday",
    "budget",
    "processing",
    "carrier_rate",
    "route_rate",
    "route_hours",
    "prior_load",
    "volume",
]
FEATURES = CAT + NUM


def generate(n=100000, seed=42):
    r = np.random.default_rng(seed)
    minute = np.sort(r.integers(0, 365 * 1440, n))
    t = pd.Timestamp("2025-01-01", tz="UTC") + pd.to_timedelta(minute, unit="m")
    c = r.choice(6, n, p=[0.1, 0.16, 0.27, 0.15, 0.17, 0.15])
    w = c * 2 + r.integers(2, size=n)
    lane = r.integers(5, size=n)
    route = w * 5 + lane
    km = np.array([45, 780, 1800, 1000, 1450, 1200])[c] * (0.09 + 0.21 * lane) + w % 2
    carrier = r.integers(4, size=n)
    express = r.random(n) < 0.3
    kg = r.lognormal(0.5, 0.85, n).clip(0.05, 45)
    peak = t.month >= 11
    rain = r.random((366, 6))[t.dayofyear, c] < (0.17 + 0.23 * peak)
    load = np.clip(0.53 + 0.2 * peak + 0.1 * (w % 2) + r.normal(0, 0.16, n), 0.15, 1.4)
    process = r.gamma(2, 2, n) + 24 * np.maximum(load - 0.7, 0)
    base = (19 + km / 32) * (1 - 0.32 * express)
    budget = base * 1.31 + 14 - process * 0.45
    island = np.isin(c, [2, 5]) & (lane >= 2)
    shock = r.random(n) < (0.04 + 0.06 * rain)
    hours = (
        base
        + island * 6
        + rain * 5
        + carrier * 1.6
        + kg * 0.36
        + 13 * np.maximum(load - 0.72, 0)
        + 3 * (t.weekday >= 5)
    ) * r.lognormal(-0.025, 0.23, n) + shock * r.gamma(2, 10, n)

    def delta(h):
        return pd.to_timedelta(np.round(h * 60), unit="m")

    d = pd.DataFrame(
        {
            "id": np.arange(n),
            "ordered": t - delta(process),
            "dispatch": t,
            "deadline": t + delta(budget.clip(5)),
            "delivered": t + delta(hours),
            "country": np.array(COUNTRIES)[c],
            "warehouse": np.char.add("W", w.astype(str)),
            "carrier": np.char.add("C", carrier.astype(str)),
            "route": np.char.add("R", route.astype(str)),
            "origin": np.char.add("Hub-", w.astype(str)),
            "destination": np.char.add("Zone-", (c * 5 + lane).astype(str)),
            "service": np.where(express, "Express", "Standard"),
            "km": km.round(1),
            "kg": kg.round(2),
            "load": load.round(3),
            "rain": rain.astype(int),
        }
    )
    d["late"] = (d.delivered > d.deadline).astype(int)
    d["hours"] = (d.delivered - d.dispatch).dt.total_seconds() / 3600
    return d


def quality(d):
    times = ["ordered", "dispatch", "deadline", "delivered"]
    invalid_zones = sum(str(getattr(d[k].dtype, "tz", None)) != "UTC" for k in times)
    if invalid_zones:
        d = d.assign(
            **{k: pd.to_datetime(d[k], utc=True, errors="coerce") for k in times}
        )
    checks = {
        "duplicates": d.id.duplicated(False),
        "missing": d.isna().any(axis=1),
        "timestamps": d[times].isna().any(axis=1),
        "targets": d[["hours", "late"]].isna().any(axis=1),
        "sequence": (d.ordered > d.dispatch)
        | (d.dispatch >= d.delivered)
        | (d.ordered >= d.deadline),
        "distance": ~d.km.between(0, 3000),
        "weight": ~d.kg.between(0.01, 50),
        "warehouse": ~d.warehouse.isin([f"W{i}" for i in range(12)]),
        "carrier": ~d.carrier.isin([f"C{i}" for i in range(4)]),
        "outcome": (d.late != (d.delivered > d.deadline))
        | ~np.isclose(d.hours, (d.delivered - d.dispatch).dt.total_seconds() / 3600),
    }
    return {
        **{k: int(v.sum()) for k, v in checks.items()},
        "timezone": invalid_zones,
    }


def features(d):
    x = d.sort_values("dispatch").copy()
    x["hour"] = x.dispatch.dt.hour
    x["weekday"] = x.dispatch.dt.weekday
    x["processing"] = (x.dispatch - x.ordered).dt.total_seconds() / 3600
    x["budget"] = (x.deadline - x.dispatch).dt.total_seconds() / 3600
    for key, time, cols in [
        ("carrier", "delivered", {"carrier_rate": ("late", 0.25)}),
        (
            "route",
            "delivered",
            {"route_rate": ("late", 0.25), "route_hours": ("hours", 40)},
        ),
        ("warehouse", "dispatch", {"prior_load": ("load", 0.6)}),
    ]:
        # Binary search per entity excludes every tie at dispatch.
        for _, g in x.groupby(key):
            h = g.dropna(subset=[time]).sort_values(time)
            idx = h[time].searchsorted(g.dispatch, side="left")
            for name, (col, prior) in cols.items():
                x.loc[g.index, name] = (
                    np.r_[0, h[col].to_numpy().cumsum()][idx] + 10 * prior
                ) / (idx + 10)
            if key == "warehouse":
                x.loc[g.index, "volume"] = idx - h.dispatch.searchsorted(
                    g.dispatch - pd.Timedelta(days=1)
                )
    return x


def split(x):
    a, b, c = [pd.Timestamp("2025-" + s, tz="UTC") for s in ["08-01", "10-01", "11-01"]]
    return (
        x[x.delivered < a],
        x[(x.dispatch >= a) & (x.delivered < b)],
        x[x.dispatch >= c],
    )
