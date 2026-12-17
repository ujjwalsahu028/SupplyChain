"""Verify release artifacts offline. Never update the published models."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import f1_score

from data import FEATURES, NUM, OUT, generate, split
from model import clf, reg, score
from operations import drift, queue

DEMO = Path(__file__).parent / "demo"


def check(expected, actual):
    assert expected.keys() == actual.keys()
    for k in expected:
        np.testing.assert_allclose(expected[k], actual[k], atol=1e-10, err_msg=k)


def check_history(x):
    # Independent event ledger. Dispatch reads precede all updates at equal times.
    for key, time, col, field, prior in [
        ("warehouse", "dispatch", "load", "prior_load", 0.6),
        ("carrier", "delivered", "late", "carrier_rate", 0.25),
        ("route", "delivered", "hours", "route_hours", 40),
        ("route", "delivered", "late", "route_rate", 0.25),
    ]:
        events = x[[key, time, col]].copy().sort_values(time)
        events["total"] = events.groupby(key)[col].cumsum()
        events["n"] = events.groupby(key).cumcount() + 1
        merged = pd.merge_asof(
            x[["dispatch", key]],
            events,
            by=key,
            left_on="dispatch",
            right_on=time,
            allow_exact_matches=False,
        )
        np.testing.assert_allclose(
            x[field], (merged.total.fillna(0) + 10 * prior) / (merged.n.fillna(0) + 10)
        )
    for _, g in x.groupby("warehouse"):
        counts = (
            g.groupby("dispatch").size().rolling("24h", closed="left").sum().fillna(0)
        )
        np.testing.assert_array_equal(g.volume, g.dispatch.map(counts))


def monitor(ref, test, x):
    recorded = drift(ref, test).set_index("feature")
    assert not recorded.missing_change.any()
    for k in ["carrier_rate", "prior_load", "load", "risk"]:
        edges = np.unique(np.quantile(ref[k], np.arange(0.1, 1, 0.1)))

        def proportions(d, k=k, edges=edges):
            return np.bincount(
                np.searchsorted(edges, d[k], side="left"), minlength=len(edges) + 1
            ) / len(d)

        p, q = proportions(ref), proportions(test)

        def psi(q, eps=0.0001, p=p):
            return ((p - q) * np.log((p + eps) / (q + eps))).sum()

        np.testing.assert_allclose(psi(q), recorded.loc[k, "psi"])
        print(
            k,
            "means",
            ref[k].mean(),
            test[k].mean(),
            "PSI",
            psi(q),
            "eps=.001",
            psi(q, 0.001),
            "empty",
            sum(q == 0),
            "current shares",
            np.round(q, 3),
        )
        if k != "risk":
            print(
                "September, October, November, December PSI",
                [
                    round(psi(proportions(x[x.dispatch.dt.month == i])), 3)
                    for i in range(9, 13)
                ],
            )
    print("rain", ref.rain.mean(), test.rain.mean())


def economics(d):
    for policy in ["risk", "value"]:
        chosen = queue(d, policy=policy)
        ids = []
        net = replay = 0
        for _, day in d[d.risk >= 0.35].groupby(d.dispatch.dt.date):
            actions = []
            for row in day.itertuples():
                loss = 90 if row.service == "Express" else 60
                value = 0.4 * row.risk * loss - 5
                if policy == "risk" or value > 0:
                    actions.append(
                        (
                            -(row.risk if policy == "risk" else value),
                            row.id,
                            value,
                            0.4 * row.late * loss - 5,
                        )
                    )
            for _, sid, v, r in sorted(actions)[:20]:
                ids.append(sid)
                net += v
                replay += r
        assert sorted(ids) == sorted(chosen.id)
        np.testing.assert_allclose(net, chosen.value.sum())
        print(policy, len(ids), net, replay, chosen.groupby("day").size().max())


def independent_metrics(expected, y, p, threshold=0.5):
    """Use ranks with ties and cumulative counts to cross-check sklearn."""
    if "ap" not in expected:
        error = p - y
        check(
            expected,
            {
                "mae": error.abs().mean(),
                "rmse": np.sqrt((error**2).mean()),
                "median": error.abs().median(),
                "bias": error.mean(),
            },
        )
        return
    pos = y.eq(1)
    flag = p.ge(threshold)
    tp, fp, fn, tn = [
        int(mask.sum()) for mask in (pos & flag, ~pos & flag, pos & ~flag, ~pos & ~flag)
    ]
    n = int(pos.sum())
    bins = y.groupby(p).agg(["size", "sum"]).sort_index(ascending=False)
    top = y.loc[p.nlargest(100, keep="first").index].sum()
    check(
        expected,
        {
            "ap": (bins["sum"].cumsum() / bins["size"].cumsum() * bins["sum"]).sum()
            / n,
            "auc": (p.rank()[pos].sum() - n * (n + 1) / 2) / (n * (len(y) - n)),
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "precision": tp / max(tp + fp, 1),
            "recall": tp / n,
            "f1": 2 * tp / (2 * tp + fp + fn),
            "brier": ((p - y) ** 2).mean(),
            "p100": top / 100,
            "r100": top / n,
        },
    )


def main():
    for path in DEMO.iterdir():
        if path.name != "request.json":
            assert path.read_bytes() == (OUT / path.name).read_bytes(), path
    x = pd.read_parquet(DEMO / "history.parquet")
    source = generate()
    pd.testing.assert_frame_equal(x[source.columns].sort_index(), source)
    check_history(x)
    a, b, c = split(x)
    print("split", len(a), len(b), len(c), x.late.mean(), c.late.mean())
    test = pd.read_parquet(DEMO / "test.parquet")
    ref = pd.read_parquet(DEMO / "reference.parquet")
    models = joblib.load(DEMO / "models.joblib")
    for model in models:
        np.testing.assert_allclose(
            model[0].named_transformers_["num"].mean_, a[NUM].mean()
        )
    pd.testing.assert_frame_equal(score(models, c), test)
    pd.testing.assert_frame_equal(score(models, a.sample(8000, random_state=42)), ref)
    info = json.loads((DEMO / "report.json").read_text())
    v = pd.read_parquet(OUT / "validation.parquet")
    pd.testing.assert_frame_equal(
        v[["id", "hours", "late", "route_hours"]],
        b[["id", "hours", "late", "route_hours"]].reset_index(drop=True),
    )
    for name, expected in info["validation"].items():
        pred = v["route_hours" if name == "route_history" else name]
        independent_metrics(expected, v.late if "ap" in expected else v.hours, pred)
    for model, k in zip(models, ["eta", "risk"]):
        np.testing.assert_allclose(score(models, b)[k], v[type(model[-1]).__name__])
    t = (
        max(
            range(10, 81),
            key=lambda i: f1_score(v.late, v.LogisticRegression >= i / 100),
        )
        / 100
    )
    assert t == info["threshold"] == 0.13
    print("validation at chosen cutoff", clf(v.late, v.LogisticRegression, t))
    independent_metrics(info["regression"], test.hours, test.eta)
    independent_metrics(info["baseline"], test.hours, test.route_hours)
    independent_metrics(info["classification"], test.late, test.risk, t)
    from sklearn.inspection import permutation_importance

    importance = pd.read_csv(DEMO / "importance.csv", index_col=0)
    sample = b.sample(1500, random_state=42)
    for pipe, target, metric in zip(
        models, ["hours", "late"], ["neg_mean_absolute_error", "average_precision"]
    ):
        result = permutation_importance(
            pipe,
            sample[FEATURES],
            sample[target],
            scoring=metric,
            n_repeats=3,
            random_state=42,
        )
        np.testing.assert_allclose(
            importance.loc[FEATURES, target], result.importances_mean, atol=1e-10
        )
    print("test training prior", clf(test.late, np.full(len(test), a.late.mean()), t))
    print("test carrier history", clf(test.late, test.carrier_rate, t))
    obs, pred = calibration_curve(test.late, test.risk, n_bins=10, strategy="quantile")
    np.testing.assert_allclose(
        pd.read_csv(DEMO / "calibration.csv"), np.column_stack([pred, obs])
    )
    groups = test.assign(
        month=test.dispatch.dt.month,
        duration=pd.cut(test.hours, [0, 24, 48, 72, np.inf]),
    )
    for row in pd.read_csv(DEMO / "segments.csv").to_dict("records"):
        key, value = row.pop("segment"), row.pop("value")
        g = groups[groups[key].astype(str) == value]
        check(row, {"n": len(g), **reg(g.hours, g.eta), **clf(g.late, g.risk, t)})
    for row in pd.read_csv(DEMO / "rolling.csv").to_dict("records"):
        month = row.pop("month")
        train = x[x.delivered < pd.Timestamp(2025, month, 1, tz="UTC")]
        fold = a[a.dispatch.dt.month == month]
        fitted = [
            clone(m).fit(train[FEATURES], train[y])
            for m, y in zip(models, ["hours", "late"])
        ]
        g = score(fitted, fold)
        check(row, {"n": len(g), **reg(g.hours, g.eta), **clf(g.late, g.risk, t)})
    monitor(ref, test, x)
    economics(test)
    print("Audit checks passed")


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(2):
        main()
