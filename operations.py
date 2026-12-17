import numpy as np
import pandas as pd

from data import FEATURES


def queue(
    x,
    threshold=0.35,
    capacity=20,
    priority=1.5,
    expense=5,
    success=0.4,
    penalty=60,
    policy="value",
):
    if policy not in ("risk", "value"):
        raise ValueError("Choose risk or value ranking")
    if not (
        0 <= threshold <= 1
        and 0 <= success <= 1
        and capacity >= 0
        and min(priority, expense, penalty) >= 0
    ):
        raise ValueError("Invalid scenario")
    d = x[x.risk >= threshold].copy()
    d["day"] = d.dispatch.dt.date
    d["loss"] = np.where(d.service == "Express", priority, 1) * penalty
    d["value"] = d.loss * d.risk * success - expense
    if policy == "value":
        d = d[d.value > 0]
    return (
        d.sort_values([policy, "id"], ascending=[False, True])
        .groupby("day")
        .head(capacity)
    )


def compare(x, **params):
    rows = []
    for policy in ["risk", "value"]:
        d = queue(x, policy=policy, **params)
        rows.append(
            {
                "policy": policy,
                "actions": len(d),
                "expected_net": d.value.sum(),
                "replay_net": (
                    d.loss * d.late * params.get("success", 0.4)
                    - params.get("expense", 5)
                ).sum(),
            }
        )
    return pd.DataFrame(
        rows + [{"policy": "none", "actions": 0, "expected_net": 0, "replay_net": 0}]
    )


def drift(a, b):
    rows = []
    for k in FEATURES + ["risk", "eta"]:
        u, v = a[k], b[k]
        if pd.api.types.is_numeric_dtype(u):
            edges = np.unique(
                np.r_[-np.inf, u.quantile(np.arange(0.1, 1, 0.1)), np.inf]
            )
            u, v = pd.cut(u, edges), pd.cut(v, edges)
        p, q = [
            s.astype("string").fillna("NA").value_counts(normalize=True) for s in (u, v)
        ]
        p, q = p.align(q, fill_value=0)
        rows.append(
            {
                "feature": k,
                "psi": ((p - q) * np.log((p + 0.0001) / (q + 0.0001))).sum(),
                "missing_change": b[k].isna().mean() - a[k].isna().mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("psi", ascending=False)


def observed(x, asof):
    d = x[x.delivered <= asof]
    return (
        d.assign(error=(d.hours - d.eta).abs(), brier=(d.late - d.risk) ** 2)
        .groupby(d.dispatch.dt.strftime("%Y-%m"))[["error", "brier"]]
        .agg(["mean", "size"])
    )
