import json

import joblib
import numpy as np
import pandas as pd
from sklearn import metrics as m
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import CAT, FEATURES, NUM, OUT, features, generate, quality, split


def reg(y, p):
    return {
        "mae": m.mean_absolute_error(y, p),
        "rmse": m.root_mean_squared_error(y, p),
        "median": m.median_absolute_error(y, p),
        "bias": float(np.mean(p - y)),
    }


def clf(y, p, t=0.5):
    z = p >= t
    top = np.asarray(y)[np.argsort(-np.asarray(p), kind="stable")[:100]]
    tn, fp, fn, tp = m.confusion_matrix(y, z, labels=[0, 1]).ravel()
    return {
        "ap": m.average_precision_score(y, p),
        "auc": m.roc_auc_score(y, p),
        "precision": m.precision_score(y, z, zero_division=0),
        "recall": m.recall_score(y, z),
        "f1": m.f1_score(y, z),
        "p100": top.mean(),
        "r100": top.sum() / sum(y),
        "brier": m.brier_score_loss(y, p),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def train(a, b, *, validation_path=None):
    predictions = b[["id", "hours", "late", "route_hours"]].copy()
    forest = {
        "n_estimators": 36,
        "min_samples_leaf": 25,
        "random_state": 42,
        "n_jobs": 2,
    }
    boost = {"max_iter": 85, "early_stopping": False, "random_state": 42}
    results = {}
    winners = []
    for classification, models in enumerate(
        [
            [
                DummyRegressor(),
                Ridge(),
                RandomForestRegressor(**forest),
                HistGradientBoostingRegressor(**boost),
            ],
            [
                DummyClassifier(),
                LogisticRegression(max_iter=400),
                RandomForestClassifier(**forest),
                HistGradientBoostingClassifier(**boost),
            ],
        ]
    ):
        best = -np.inf
        for estimator in models:
            pre = ColumnTransformer(
                [
                    ("num", StandardScaler(), NUM),
                    (
                        "cat",
                        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        CAT,
                    ),
                ]
            )
            pipe = make_pipeline(pre, estimator)
            pipe.fit(a[FEATURES], a.late if classification else a.hours)
            if classification:
                p = pipe.predict_proba(b[FEATURES])[:, 1]
                stats = clf(b.late, p)
                score = stats["ap"]
            else:
                p = pipe.predict(b[FEATURES])
                stats = reg(b.hours, p)
                score = -stats["mae"]
            predictions[type(estimator).__name__] = p
            results[type(estimator).__name__] = stats
            if score > best:
                best = score
                winner = pipe
        winners.append(winner)
    results["route_history"] = reg(b.hours, b.route_hours)
    if validation_path is not None:
        predictions.to_parquet(validation_path, index=False)
    probs = winners[1].predict_proba(b[FEATURES])[:, 1]
    threshold = max(
        np.arange(0.1, 0.81, 0.01), key=lambda t: m.f1_score(b.late, probs >= t)
    )
    return winners, results, round(float(threshold), 2)


def score(models, x):
    return x.assign(
        eta=models[0].predict(x[FEATURES]),
        risk=models[1].predict_proba(x[FEATURES])[:, 1],
    )


def explain(models, row, reference):
    variants = pd.concat([row] * len(FEATURES), ignore_index=True)
    for i, k in enumerate(FEATURES):
        variants.loc[i, k] = reference[k]
    base = score(models, row).iloc[0]
    return (
        base[["eta", "risk"]].astype(float) - score(models, variants)[["eta", "risk"]]
    ).set_axis(FEATURES)


def build():
    OUT.mkdir(exist_ok=True)
    d = generate()
    q = quality(d)
    (OUT / "quality.json").write_text(json.dumps(q))
    if any(q.values()):
        raise ValueError(q)
    x = features(d)
    x.to_parquet(OUT / "history.parquet")
    a, b, c = split(x)
    print(len(a), len(b), len(c), flush=True)
    models, validation, t = train(a, b, validation_path=OUT / "validation.parquet")
    test = score(models, c)
    test.to_parquet(OUT / "test.parquet")
    reference = {
        k: a[k].mode()[0] if k in CAT else float(a[k].median()) for k in FEATURES
    }
    info = {
        "selected": [type(p[-1]).__name__ for p in models],
        "threshold": t,
        "validation": validation,
        "regression": reg(c.hours, test.eta),
        "classification": clf(c.late, test.risk, t),
        "baseline": reg(c.hours, c.route_hours),
        "reference": reference,
    }
    (OUT / "report.json").write_text(json.dumps(info, indent=2))
    joblib.dump(models, OUT / "models.joblib", compress=3)
    score(models, a.sample(8000, random_state=42)).to_parquet(OUT / "reference.parquet")
    print(info, flush=True)
    obs, pred = calibration_curve(c.late, test.risk, n_bins=10, strategy="quantile")
    pd.DataFrame({"predicted": pred, "observed": obs}).to_csv(
        OUT / "calibration.csv", index=False
    )
    rows = []
    for key in [
        "country",
        "carrier",
        "service",
        pd.cut(test.hours, [0, 24, 48, 72, np.inf]).rename("duration"),
        test.dispatch.dt.month.rename("month"),
    ]:
        for label, g in test.groupby(key, observed=True):
            rows.append(
                dict(
                    segment=key if isinstance(key, str) else key.name,
                    value=str(label),
                    n=len(g),
                    **reg(g.hours, g.eta),
                    **clf(g.late, g.risk, t),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "segments.csv", index=False)
    imp = {}
    for pipe, target, metric in zip(
        models, ["hours", "late"], ["neg_mean_absolute_error", "average_precision"]
    ):
        sample = b.sample(1500, random_state=42)
        result = permutation_importance(
            pipe,
            sample[FEATURES],
            sample[target],
            scoring=metric,
            n_repeats=3,
            random_state=42,
        )
        imp[target] = result.importances_mean
    pd.DataFrame(imp, index=FEATURES).to_csv(OUT / "importance.csv")


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(2):
        build()
