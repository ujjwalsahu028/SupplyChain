import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from data import FEATURES
from model import explain, score
from operations import compare, drift, observed, queue

st.set_page_config(page_title="SupplyChain | Dispatch intelligence", layout="wide")
ROOT = Path(__file__).parent / "demo"
PAGES = [
    "Executive Logistics Overview",
    "Shipment Analytics",
    "Delivery Performance",
    "Regional Performance",
    "Warehouse Bottlenecks",
    "Carrier & Route Intelligence",
    "Delivery Time Prediction",
    "Late Delivery Risk",
    "Shipment Intervention Queue",
    "Operational Cost Simulator",
    "Model Evaluation",
    "Monitoring & Limitations",
]


@st.cache_data
def read(name):
    return pd.read_parquet(ROOT / f"{name}.parquet")


@st.cache_resource
def models():
    return joblib.load(ROOT / "models.joblib")


def table(d):
    st.dataframe(d.head(500), hide_index=True, width="stretch")
    st.download_button(
        "Export full CSV",
        d.to_csv(index=False).encode(),
        f"supplychain-{i}.csv",
        "text/csv",
    )


st.sidebar.title("SupplyChain")
st.sidebar.caption("SOUTHEAST ASIA   /   2025")
i = PAGES.index(st.sidebar.radio("Workspace", PAGES))
st.caption("SYNTHETIC DATA   /   DISPATCH INTELLIGENCE   /   UTC")
st.title(PAGES[i])
if not (ROOT / "report.json").exists():
    st.error("Run model.py and publish_demo.py to build the local demo.")
    st.stop()
info = json.loads((ROOT / "report.json").read_text())
d = read("history" if i < 6 else "test")
if i >= 6:
    st.caption("November–December holdout • Historical replay")
if i < 10:
    country = st.sidebar.multiselect("Markets", sorted(d.country.unique()))
    service = st.sidebar.selectbox("Service", ["All", "Standard", "Express"])
    if country:
        d = d[d.country.isin(country)]
    if service != "All":
        d = d[d.service == service]
    if d.empty:
        st.info("No shipments match.")
        st.stop()
if i < 6:
    for card, label, value in zip(
        st.columns(4),
        ["Shipments", "Late deliveries", "Transit · hours", "Processing · hours"],
        [
            f"{len(d):,}",
            f"{d.late.mean():.1%}",
            f"{d.hours.mean():.1f}",
            f"{d.processing.mean():.1f}",
        ],
    ):
        card.metric(label, value, border=True)
    d["week"] = d.dispatch.dt.strftime("%Y-W%W")
    key = [
        "week",
        "service",
        "week",
        "country",
        "warehouse",
        st.selectbox("Compare", ["carrier", "route"]) if i == 5 else "carrier",
    ][i]
    g = d.groupby(key).agg(
        shipments=("id", "size"),
        late_pct=("late", "mean"),
        transit_h=("hours", "mean"),
        processing_h=("processing", "mean"),
        load=("load", "mean"),
        p90_h=("hours", lambda x: x.quantile(0.9)),
    )
    g.late_pct *= 100
    if i == 1:
        st.subheader("Dispatch volume by hour")
        st.bar_chart(d.groupby(["hour", "service"]).size().unstack(), height=240)
        table(d)
    else:
        metric = ["shipments", "", "late_pct", "late_pct", "processing_h", "late_pct"][
            i
        ]
        st.subheader(f"{metric.replace('_', ' ').title()} by {key}")
        if key == "week":
            st.line_chart(g[metric], height=260)
        else:
            st.bar_chart(g[metric], height=260)
        if i == 0:
            st.line_chart(g.late_pct, y_label="Late (%)", height=180)
        table(g.reset_index().round(3))
elif i in (6, 7):
    st.write(
        "Replay a dispatch and adjust its conditions. Historical features stay fixed."
    )
    sid = st.selectbox("Shipment ID", d.id.tolist())
    row = d[d.id == sid][FEATURES].copy()
    st.caption(
        " · ".join(row.iloc[0][["country", "warehouse", "route", "service", "carrier"]])
    )
    left, right = st.columns(2)
    row["load"] = left.slider(
        "Warehouse load", 0.1, 1.5, float(row.load.iloc[0]), 0.001
    )
    row["rain"] = int(right.toggle("Rain", bool(row.rain.iloc[0])))
    pred = score(models(), row).iloc[0]
    st.metric(
        "Predicted transit" if i == 6 else "Probability of missing deadline",
        f"{pred.eta:.1f} h" if i == 6 else f"{pred.risk:.1%}",
        border=True,
    )
    st.caption(
        "Risk is uncertain. Local sensitivity below shows prediction minus prediction with one field reset to its training median or mode. Associations may reflect correlated inputs."
    )
    field = "eta" if i == 6 else "risk"
    effects = explain(models(), row, info["reference"])[field].sort_values(
        key=abs, ascending=False
    )
    st.bar_chart(effects.head(6), horizontal=True)
    table(effects.rename_axis("feature").reset_index())
elif i in (8, 9):
    st.info("Hypothetical finances • Illustrative currency units • Daily batch replay")
    l, r = st.columns(2)
    params = {
        "threshold": l.slider("Risk floor", 0.0, 1.0, 0.35),
        "capacity": l.number_input("Slots per UTC day", 0, 500, 20),
        "priority": l.number_input("Express priority multiplier", 0.0, 10.0, 1.5),
        "expense": r.number_input("Review expense", 0.0, value=5.0),
        "success": r.slider("Assumed success", 0.0, 1.0, 0.4),
        "penalty": r.number_input("Avoidable loss", 0.0, value=60.0),
    }
    if i == 8:
        q = queue(d, **params)
        st.metric("Positive-value reviews", len(q))
        table(q[["day", "id", "country", "carrier", "service", "risk", "value"]])
    else:
        results = compare(d, **params)
        st.bar_chart(
            results.set_index("policy")[["expected_net", "replay_net"]], stack=False
        )
        st.caption(
            "Replay applies assumed success to observed late deliveries. No causal savings were measured."
        )
        table(results)
elif i == 10:
    st.subheader("Selected pipelines")
    st.write(" / ".join(info["selected"]))
    st.json(
        {k: info[k] for k in ["threshold", "regression", "classification", "baseline"]}
    )
    st.subheader("Validation experiments")
    st.dataframe(pd.DataFrame(info["validation"]).T)
    section = st.selectbox(
        "Diagnostics", ["segments", "rolling", "calibration", "importance"]
    )
    st.caption(
        "Permutation importance measures validation score loss under shuffling. It cannot establish causation."
    )
    table(pd.read_csv(ROOT / f"{section}.csv"))
else:
    st.warning(
        "Simulated monitoring. Seasonal shifts, delayed outcomes and synthetic assumptions limit generalization."
    )
    date = st.date_input(
        "Labels known by end of UTC day",
        pd.Timestamp("2026-01-07").date(),
        min_value=pd.Timestamp("2025-11-01").date(),
        max_value=pd.Timestamp("2026-01-15").date(),
    )
    cutoff = (
        pd.Timestamp(date, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    )
    recent = d[d.dispatch <= cutoff]
    st.write("Mature labels by dispatch month")
    st.dataframe(observed(recent, cutoff))
    st.subheader("Population stability index vs training sample")
    shifts = drift(read("reference"), recent)
    st.bar_chart(shifts.set_index("feature").psi)
    table(shifts)
