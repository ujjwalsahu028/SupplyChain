import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from analytics import verify
from api import app, assets
from data import FEATURES, OUT, features, generate, quality, split
from model import clf, reg, score
from operations import compare, drift, observed, queue


def test_data():
    d = generate(1000)
    pd.testing.assert_frame_equal(d, generate(1000))
    assert not any(quality(d).values())
    assert quality(d.assign(dispatch=d.dispatch.dt.tz_localize(None)))["timezone"] == 1
    d.loc[0, ["id", "warehouse", "carrier", "kg", "km", "late"]] = [
        1,
        "bad",
        "bad",
        0,
        -1,
        5,
    ]
    d.loc[1, "ordered"] = d.delivered[1]
    d.loc[2, "delivered"] = pd.NaT
    d.loc[3, "hours"] = np.nan
    assert all(v for k, v in quality(d).items() if k != "timezone")


def test_cutoffs():
    a, b, c = split(generate(2000))
    assert a.delivered.max() < b.dispatch.min() < b.delivered.max() < c.dispatch.min()


def test_leakage():
    d = generate(1500)
    d.loc[0, "delivered"] = d.dispatch[750]
    d.loc[0, "carrier"] = d.carrier[750]
    x = features(d)
    d.loc[d.delivered >= d.dispatch[750], ["hours", "late"]] = 999
    pd.testing.assert_frame_equal(
        x.loc[:750, FEATURES], features(d).loc[:750, FEATURES]
    )
    g = d[(d.carrier == d.carrier[750]) & (d.delivered < d.dispatch[750])]
    assert x.carrier_rate[750] == pytest.approx((g.late.sum() + 2.5) / (len(g) + 10))
    assert set(FEATURES).isdisjoint(["late", "hours", "delivered"])


def test_asof_ties_and_window():
    now = pd.Timestamp("2025-05-10", tz="UTC")
    d = generate(5).assign(warehouse="W0", route="R0", carrier="C0")
    d["dispatch"] = now - pd.to_timedelta([25, 24, 1, 0, 0], unit="h")
    d["delivered"] = now + pd.to_timedelta([-1, 0, 2, 3, 5], unit="h")
    d["late"] = [1, 0, 1, 0, 0]
    d["hours"] = [24, 24, 3, 3, 5]
    d["load"] = [0.2, 0.3, 0.4, 1.0, 1.0]
    rows = features(d).loc[[3, 4]]
    for row in rows.itertuples():
        assert row.volume == 2
        assert row.prior_load == pytest.approx(6.9 / 13)
        assert row.route_hours == pytest.approx(424 / 11)
        assert row.route_rate == row.carrier_rate == pytest.approx(3.5 / 11)


def test_reject_outcome_ranking():
    with pytest.raises(ValueError, match="ranking"):
        queue(generate(5).assign(risk=0.6), policy="late")


def test_metrics():
    assert reg(np.array([2, 4]), np.array([1, 5])) == {
        "mae": 1,
        "median": 1,
        "bias": 0,
        "rmse": 1,
    }
    s = clf([0, 1, 0, 1], np.array([0.1, 0.9, 0.6, 0.8]))
    assert s["ap"] == 1 and s["fp"] == 1 and s["f1"] == 0.8


def test_sql(tmp_path):
    verify(generate(2000), tmp_path / "demo.db")


def test_policy():
    d = generate(3).assign(
        risk=[0.5, 0.9, 0.8],
        service=["Standard", "Standard", "Express"],
        late=[1, 0, 1],
    )
    d.dispatch = d.dispatch.iloc[0]
    q = queue(d, capacity=1)
    assert list(q.id) == [2] and q.value.iloc[0] == pytest.approx(0.8 * 90 * 0.4 - 5)
    assert compare(d, capacity=1).replay_net.tolist() == [-5, 31, 0]
    assert queue(d, expense=500).empty


def test_monitor():
    d = features(generate(500)).assign(eta=20, risk=0.3)
    assert drift(d, d).psi.max() == 0
    assert drift(d, d.assign(kg=np.nan)).missing_change.max() == 1
    assert observed(d, d.dispatch.min()).empty


def test_api():
    client = TestClient(app)
    d = pd.read_parquet(OUT / "test.parquet").iloc[:1]
    payload = json.loads(d[FEATURES].to_json(orient="records"))[0]
    for path in ["/health", "/model-info", "/docs", "/openapi.json"]:
        assert client.get(path).status_code == 200
    assert client.post("/predict-duration", json=payload).json()[
        "hours"
    ] == pytest.approx(d.eta.iloc[0])
    assert client.post("/predict-late-risk", json=payload).json()[
        "probability"
    ] == pytest.approx(d.risk.iloc[0])
    assert (
        client.post("/predict-duration", json=dict(payload, kg=-1)).status_code == 422
    )
    assert score(assets()[0], d).eta.iloc[0] == pytest.approx(d.eta.iloc[0])


def test_saved_metrics():
    d = pd.read_parquet(OUT / "test.parquet")
    report = json.loads((OUT / "report.json").read_text())
    assert (d.late == (d.delivered > d.deadline)).all()
    np.testing.assert_allclose(
        d.hours, (d.delivered - d.dispatch).dt.total_seconds() / 3600
    )
    assert reg(d.hours, d.eta) == pytest.approx(report["regression"])
    assert clf(d.late, d.risk, report["threshold"]) == pytest.approx(
        report["classification"]
    )


def test_app():
    at = AppTest.from_file("dashboard.py", default_timeout=120).run()
    assert not at.exception
    for page in at.radio[0].options[1:]:
        at.radio[0].set_value(page).run()
        assert not at.exception


def test_notebooks():
    from html import escape

    import nbformat
    from nbclient import NotebookClient

    files = list(Path(".").glob("0*.ipynb"))
    assert len(files) == 3
    for file in files:
        doc = nbformat.read(file, as_version=4)
        NotebookClient(doc, timeout=180, kernel_name="python3").execute()
        assert any(c.get("outputs") for c in doc.cells)
        # Portable execution records for readers without a running kernel.
        body = [
            "<!doctype html><meta charset=utf-8><title>" + file.stem + "</title>",
            "<style>body{font:16px system-ui;margin:4%;color:#123345}pre{padding:1em;background:#eff6f6;overflow:auto}td,th{padding:5px}h2{color:#00675c}</style>",
        ]
        for cell in doc.cells:
            if cell.cell_type == "markdown":
                title, _, description = cell.source.partition("\n")
                body.append(
                    f"<h2>{escape(title.lstrip('# '))}</h2>{escape(description)}"
                )
                continue
            body.append(f"<pre>{escape(cell.source)}</pre>")
            for result in cell.outputs:
                data = result.get("data", {})
                value = result.get("text", data.get("text/plain", ""))
                body.append(data.get("text/html", f"<pre>{escape(value)}</pre>"))
        (Path("docs") / (file.stem + ".html")).write_text(
            "\n".join(body), encoding="utf8"
        )
