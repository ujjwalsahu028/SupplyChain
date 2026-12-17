import json
from functools import lru_cache
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from data import COUNTRIES, FEATURES, OUT
from model import score

app = FastAPI(title="SupplyChain • Synthetic dispatch forecasts", version="1.0")


class Dispatch(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    country: str
    warehouse: str
    route: str = Field(pattern=r"^R([0-9]|[1-5][0-9])$")
    carrier: str = Field(pattern="^C[0-3]$")
    service: Literal["Express", "Standard"]
    km: float = Field(gt=0, le=3000)
    kg: float = Field(gt=0, le=50)
    load: float = Field(ge=0, le=2)
    rain: Literal[0, 1]
    hour: int = Field(ge=0, le=23)
    weekday: int = Field(ge=0, le=6)
    budget: float = Field(gt=0)
    processing: float = Field(ge=0)
    carrier_rate: float = Field(ge=0, le=1)
    route_rate: float = Field(ge=0, le=1)
    route_hours: float = Field(gt=0)
    prior_load: float = Field(ge=0, le=2)
    volume: int = Field(ge=0)

    @model_validator(mode="after")
    def geography(self):
        warehouse = int(self.route[1:]) // 5
        if (
            self.warehouse != f"W{warehouse}"
            or self.country != COUNTRIES[warehouse // 2]
        ):
            raise ValueError("Inconsistent lane")
        return self


@lru_cache
def assets():
    try:
        return joblib.load(OUT / "models.joblib"), json.loads(
            (OUT / "report.json").read_text()
        )
    except (OSError, ValueError, EOFError) as exc:
        raise HTTPException(503, "Model artifacts unavailable") from exc


@app.get("/health")
def health():
    assets()
    return {"status": "ready", "synthetic": True}


@app.get("/model-info")
def info():
    report = assets()[1]
    return {
        "models": report["selected"],
        "threshold": report["threshold"],
        "features": FEATURES,
        "synthetic": True,
    }


def forecast(d):
    return score(assets()[0], pd.DataFrame([d.model_dump()])).iloc[0]


@app.post("/predict-duration")
def duration(d: Dispatch):
    return {"hours": float(forecast(d).eta)}


@app.post("/predict-late-risk")
def risk(d: Dispatch):
    p = float(forecast(d).risk)
    return {"probability": p, "flag": p >= assets()[1]["threshold"]}
