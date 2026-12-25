"""YACHTKEEP prototype: charter client retention for a Monaco yacht charter operator.

Dataset: Kaggle Telco Customer Churn (IBM sample), 7,043 rows, 21 columns.
The dataset is a public subscription churn benchmark, used here as a proxy for
charter-client retention and win-back priority.
Model: smoothed naive-Bayes scorecard.
The output is a ranking signal, not a calibrated production probability.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field

DATASET_NAME = "Kaggle Telco Customer Churn (IBM sample), 7,043 rows, 21 columns"
CURRENCY = "EUR"

CATEGORICAL_ALLOWED = {
    "Contract": {"Month-to-month", "One year", "Two year"},
    "InternetService": {"DSL", "Fiber optic", "No"},
    "PaymentMethod": {
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    },
    "TechSupport": {"Yes", "No", "No internet service"},
    "OnlineSecurity": {"Yes", "No", "No internet service"},
    "PaperlessBilling": {"Yes", "No"},
}
TENURE_BANDS = ((6, "0-6"), (12, "7-12"), (24, "13-24"), (48, "25-48"), (10**9, "49+"))
HIGH_BAND = 0.35
WATCH_BAND = 0.15


def tenure_band(tenure: float) -> str:
    for upper, label in TENURE_BANDS:
        if tenure <= upper:
            return label
    return "49+"


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1 / (1 + z)
    z = math.exp(x)
    return z / (1 + z)


def validate_client(client: dict) -> dict:
    if not isinstance(client, dict):
        raise ValueError("client must be a JSON object")
    required = list(CATEGORICAL_ALLOWED) + ["tenure", "MonthlyCharges"]
    missing = [k for k in required if k not in client]
    if missing:
        raise ValueError("missing required field(s): " + ", ".join(sorted(missing)))
    clean: dict = {}
    for name, allowed in CATEGORICAL_ALLOWED.items():
        if client[name] not in allowed:
            raise ValueError(f"invalid {name}={client[name]!r}; allowed: {', '.join(sorted(allowed))}")
        clean[name] = client[name]
    try:
        tenure = float(client["tenure"])
    except (TypeError, ValueError):
        raise ValueError("tenure must be a number")
    if tenure < 0 or tenure > 120:
        raise ValueError("tenure must be between 0 and 120 months")
    clean["tenure"] = tenure
    try:
        charges = float(client["MonthlyCharges"])
    except (TypeError, ValueError):
        raise ValueError("MonthlyCharges must be a number")
    if charges < 0 or charges > 500:
        raise ValueError("MonthlyCharges must be between 0 and 500 EUR")
    clean["MonthlyCharges"] = charges
    return clean


@dataclass
class YachtKeepModel:
    alpha: float = 1.0
    n_rows: int = 0
    churn_rows: int = 0
    base_rate: float = 0.0
    tables: dict = field(default_factory=dict)

    def train(self, rows: list[dict]) -> "YachtKeepModel":
        if not rows:
            raise ValueError("cannot train on zero rows")
        required = list(CATEGORICAL_ALLOWED) + ["tenure", "Churn"]
        missing = [c for c in required if c not in rows[0]]
        if missing:
            raise ValueError("dataset missing column(s): " + ", ".join(missing))
        tables: dict = {name: {} for name in list(CATEGORICAL_ALLOWED) + ["tenure_band"]}
        churned = 0
        for row in rows:
            label = str(row["Churn"]).strip().lower() == "yes"
            churned += int(label)
            buckets = {name: str(row[name]) for name in CATEGORICAL_ALLOWED}
            buckets["tenure_band"] = tenure_band(float(row["tenure"]))
            for name, bucket in buckets.items():
                cell = tables[name].setdefault(bucket, [0, 0])
                cell[0] += 1
                cell[1] += int(label)
        self.n_rows = len(rows)
        self.churn_rows = churned
        self.base_rate = (churned + self.alpha) / (len(rows) + 2 * self.alpha)
        self.tables = tables
        return self

    @classmethod
    def from_csv(cls, path: str, limit: int | None = None) -> "YachtKeepModel":
        with open(path, newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if limit is not None:
            rows = rows[:limit]
        return cls().train(rows)

    def predict(self, client: dict) -> dict:
        if self.n_rows == 0:
            raise ValueError("model is not trained")
        clean = validate_client(client)
        base_logit = _logit(self.base_rate)
        score = base_logit
        drivers = []
        buckets = {name: clean[name] for name in CATEGORICAL_ALLOWED}
        buckets["tenure_band"] = tenure_band(clean["tenure"])
        for name, bucket in buckets.items():
            cell = self.tables.get(name, {}).get(bucket)
            if cell is None:
                continue
            rate = (cell[1] + self.alpha) / (cell[0] + 2 * self.alpha)
            contribution = _logit(rate) - base_logit
            score += contribution
            drivers.append({"field": name, "bucket": bucket, "log_odds_contribution": round(contribution, 4)})
        probability = round(min(max(_sigmoid(score), 0.001), 0.999), 4)
        if probability >= HIGH_BAND:
            band = "HIGH"
            action = "WINBACK_CALL_WITH_PERSONAL_OFFER"
        elif probability >= WATCH_BAND:
            band = "WATCH"
            action = "WINBACK_EMAIL_WITH_INCENTIVE"
        else:
            band = "LOW"
            action = "NO_OUTREACH"
        annual_value = round(clean["MonthlyCharges"] * 12, 2)
        drivers.sort(key=lambda d: d["log_odds_contribution"], reverse=True)
        return {
            "model": "YACHTKEEP",
            "currency": CURRENCY,
            "churn_probability": probability,
            "band": band,
            "annual_value_eur": annual_value,
            "annual_value_at_risk_eur": round(probability * annual_value, 2),
            "action": action,
            "top_drivers": drivers[:3],
            "dataset": DATASET_NAME,
            "rows_used": self.n_rows,
            "base_churn_rate": round(self.churn_rows / self.n_rows, 4),
        }
