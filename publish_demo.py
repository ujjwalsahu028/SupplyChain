"""Prepare a compact, synthetic-only dashboard bundle locally."""

import json
import shutil

import joblib
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from data import FEATURES, OUT
from model import clf, reg, score
from operations import compare, drift


def package():
    demo = OUT.parent / "demo"
    demo.mkdir(exist_ok=True)
    x = pd.read_parquet(OUT / "history.parquet")
    test = pd.read_parquet(OUT / "test.parquet")
    ref = pd.read_parquet(OUT / "reference.parquet")
    info = json.loads((OUT / "report.json").read_text())
    print(x.dispatch.min(), x.dispatch.max(), x.late.mean(), test.late.mean())
    print(compare(test))
    print(drift(ref, test).head())
    folds = []
    models = joblib.load(OUT / "models.joblib")
    for month in [5, 6, 7]:
        cutoff = pd.Timestamp(year=2025, month=month, day=1, tz="UTC")
        a = x[x.delivered < cutoff]
        v = x[
            (x.dispatch >= cutoff)
            & (x.dispatch < cutoff + pd.DateOffset(months=1))
            & (x.delivered < pd.Timestamp("2025-08-01", tz="UTC"))
        ]
        fitted = [
            clone(pipe).fit(a[FEATURES], a[y])
            for pipe, y in zip(models, ["hours", "late"])
        ]
        g = score(fitted, v)
        folds.append(
            dict(
                month=month,
                n=len(g),
                **reg(g.hours, g.eta),
                **clf(g.late, g.risk, info["threshold"]),
            )
        )
    pd.DataFrame(folds).to_csv(OUT / "rolling.csv", index=False)
    for f in [
        "rolling.csv",
        "importance.csv",
        "segments.csv",
        "calibration.csv",
        "quality.json",
        "report.json",
        "models.joblib",
        "reference.parquet",
        "test.parquet",
        "history.parquet",
    ]:
        shutil.copyfile(OUT / f, demo / f)
    (demo / "request.json").write_text(test[FEATURES].iloc[0].to_json(indent=2))


if __name__ == "__main__":
    with threadpool_limits(2):
        package()
