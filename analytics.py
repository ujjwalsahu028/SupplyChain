"""Build the local SQLite mart and reconcile every analysis."""

import sqlite3

import pandas as pd

from data import OUT

DDL = """
DROP VIEW IF EXISTS facts;
DROP TABLE IF EXISTS events;
DROP TABLE IF EXISTS shipments;
DROP TABLE IF EXISTS routes;
DROP TABLE IF EXISTS warehouses;
DROP TABLE IF EXISTS carriers;
CREATE TABLE warehouses(warehouse TEXT PRIMARY KEY, country TEXT, origin TEXT);
CREATE TABLE carriers(carrier TEXT PRIMARY KEY);
CREATE TABLE routes(route TEXT PRIMARY KEY, warehouse TEXT REFERENCES warehouses, destination TEXT, km REAL);
CREATE TABLE shipments(id INTEGER PRIMARY KEY,route TEXT REFERENCES routes,carrier TEXT REFERENCES carriers,service TEXT,kg REAL,ordered TEXT,deadline TEXT);
CREATE TABLE events(id INTEGER REFERENCES shipments,kind TEXT,stamp TEXT,load REAL,rain INTEGER,PRIMARY KEY(id,kind));
CREATE INDEX timeline ON events(kind,stamp);
CREATE INDEX lanes ON shipments(route,carrier);
CREATE VIEW facts AS
SELECT s.*,country,warehouse,destination,km,d.stamp dispatch,d.load,d.rain,
 (unixepoch(e.stamp)-unixepoch(d.stamp))/3600.0 hours,
 (unixepoch(d.stamp)-unixepoch(ordered))/3600.0 processing,
 e.stamp>deadline late,substr(d.stamp,1,7) month
FROM shipments s JOIN routes USING(route) JOIN warehouses USING(warehouse)
JOIN carriers USING(carrier) JOIN events d USING(id) JOIN events e USING(id)
WHERE d.kind='dispatch' AND e.kind='delivery';
"""
# Each specification produces a separately executable query.
SPECS = {
    "regional_sla": ("country", "late"),
    "warehouse_wait": ("warehouse", "processing"),
    "carrier_transit": ("carrier", "hours"),
    "service_sla": ("service", "late"),
    "lane_time": ("route", "hours"),
    "weather_sla": ("rain", "late"),
    "monthly_trend": ("month", "late"),
    "carrier_history": ("carrier,month", "late"),
    "regional_speed": ("country,service", "hours"),
    "congestion": ("warehouse,month", "load"),
    "lane_reliability": ("route,carrier", "late"),
    "peak_wait": ("service,month", "processing"),
}


def query(keys, metric):
    expr = "CASE WHEN late=1 THEN 1.0 ELSE 0 END" if metric == "late" else metric
    window = (
        "PARTITION BY carrier ORDER BY month"
        if keys == "carrier,month"
        else "ORDER BY month"
    )
    extra = (
        f"lag(value) OVER ({window}) previous"
        if keys.endswith("month") and keys in ("month", "carrier,month")
        else "dense_rank() OVER (ORDER BY round(value,8) DESC) position"
    )
    return f"""WITH grouped AS (SELECT {keys},count(*) n,avg({expr}) value
 FROM facts WHERE dispatch>=:start GROUP BY {keys})
 SELECT *,{extra} FROM grouped ORDER BY {keys}"""


def verify(x, db, start="2025-01-01"):
    x = x.assign(processing=(x.dispatch - x.ordered).dt.total_seconds() / 3600)
    with sqlite3.connect(db) as con:
        con.executescript("PRAGMA foreign_keys=ON;" + DDL)
        for table, cols in [
            ("warehouses", "warehouse country origin"),
            ("carriers", "carrier"),
            ("routes", "route warehouse destination km"),
            ("shipments", "id route carrier service kg ordered deadline"),
        ]:
            x[cols.split()].drop_duplicates().to_sql(
                table, con, index=False, if_exists="append"
            )
        for kind, col in [("dispatch", "dispatch"), ("delivery", "delivered")]:
            x[["id", col] + (["load", "rain"] if kind == "dispatch" else [])].rename(
                columns={col: "stamp"}
            ).assign(kind=kind).to_sql("events", con, index=False, if_exists="append")
        d = x[x.dispatch >= pd.Timestamp(start, tz="UTC")].assign(
            month=lambda f: f.dispatch.dt.strftime("%Y-%m")
        )
        for name, (keys, metric) in SPECS.items():
            actual = pd.read_sql(query(keys, metric), con, params={"start": start})
            expected = (
                d.groupby(keys.split(","))[metric]
                .agg(n="size", value="mean")
                .reset_index()
            )
            if "previous" in actual:
                expected["previous"] = (
                    expected.groupby("carrier").value.shift()
                    if "," in keys
                    else expected.value.shift()
                )
            else:
                expected["position"] = expected.value.round(8).rank(
                    method="dense", ascending=False
                )
            pd.testing.assert_frame_equal(
                actual, expected, check_dtype=False, atol=1e-7
            )
            print(name, len(actual))
        assert not con.execute("PRAGMA foreign_key_check").fetchall()


if __name__ == "__main__":
    verify(pd.read_parquet(OUT / "history.parquet"), OUT / "supply.db")
