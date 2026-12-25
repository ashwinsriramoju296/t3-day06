"""BERTHKEEP prototype: berth-slot no-show risk for a Bahrain port operations team.

Dataset: Kaggle Hotel Booking Demand, Antonio, Almeida, Nunes, Data in Brief 2019,
119,390 rows, 32 columns. The dataset is a public booking-cancellation benchmark,
used here as a proxy for berth-slot no-shows and repositioning risk.
Model: smoothed naive-Bayes additive log-odds scorecard.
The output is a ranking signal, not a calibrated production probability.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field

DATASET_NAME = "Kaggle Hotel Booking Demand, Antonio, Almeida, Nunes, Data in Brief 2019, 119,390 rows, 32 columns"
CURRENCY = "BHD"

CATEGORICAL_ALLOWED = {
    "market_segment": {
        "Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate",
        "Complementary", "Aviation", "Undefined",
    },
    "deposit_type": {"No Deposit", "Non Refund", "Refundable"},
    "customer_type": {"Transient", "Transient-Party", "Contract", "Group"},
}
NUMERIC_RANGES = {
    "lead_time": (0, 1000),
    "total_of_special_requests": (0, 10),
    "previous_cancellations": (0, 50),
}
LEAD_BANDS = ((7, "0-7"), (30, "8-30"), (90, "31-90"), (180, "91-180"), (10**9, "181+"))
HIGH_BAND = 0.35
WATCH_BAND = 0.20


def lead_band(days: float) -> str:
    for upper, label in LEAD_BANDS:
        if days <= upper:
            return label
    return "181+"


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1 / (1 + z)
    z = math.exp(x)
    return z / (1 + z)


def validate_berth(berth: dict) -> dict:
    if not isinstance(berth, dict):
        raise ValueError("berth must be a JSON object")
    required = list(CATEGORICAL_ALLOWED) + list(NUMERIC_RANGES) + [
        "berth_ref", "adr_bhd", "stays_in_weekend_nights", "stays_in_week_nights",
    ]
    missing = [k for k in required if k not in berth]
    if missing:
        raise ValueError("missing required field(s): " + ", ".join(sorted(missing)))
    ref = berth["berth_ref"]
    if not isinstance(ref, str) or not ref.strip():
        raise ValueError("berth_ref must be a non-empty string")
    clean = {"berth_ref": ref.strip()}
    for name, allowed in CATEGORICAL_ALLOWED.items():
        if berth[name] not in allowed:
            raise ValueError(f"invalid {name}={berth[name]!r}; allowed: {', '.join(sorted(allowed))}")
        clean[name] = berth[name]
    for name, (low, high) in NUMERIC_RANGES.items():
        value = berth[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
            raise ValueError(f"{name} must be a number")
        if value < low or value > high:
            raise ValueError(f"{name} must be between {low} and {high}")
        clean[name] = float(value)
    adr = berth["adr_bhd"]
    if isinstance(adr, bool) or not isinstance(adr, (int, float)) or adr != adr or adr < 0 or adr > 5000:
        raise ValueError("adr_bhd must be a number between 0 and 5000")
    clean["adr_bhd"] = float(adr)
    for name in ("stays_in_weekend_nights", "stays_in_week_nights"):
        value = berth[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > 60:
            raise ValueError(f"{name} must be an integer between 0 and 60")
        clean[name] = value
    return clean


def _buckets(clean: dict) -> dict:
    out = {name: clean[name] for name in CATEGORICAL_ALLOWED}
    out["lead_band"] = lead_band(clean["lead_time"])
    out["special_requests_band"] = "0" if clean["total_of_special_requests"] == 0 else "1+"
    out["previous_cancellations_band"] = "0" if clean["previous_cancellations"] == 0 else "1+"
    return out


@dataclass
class BerthKeepModel:
    alpha: float = 1.0
    n_rows: int = 0
    cancelled_rows: int = 0
    base_rate: float = 0.0
    tables: dict = field(default_factory=dict)

    def train(self, rows: list[dict]) -> "BerthKeepModel":
        if not rows:
            raise ValueError("cannot train on zero rows")
        required = list(CATEGORICAL_ALLOWED) + list(NUMERIC_RANGES) + ["is_canceled"]
        missing = [c for c in required if c not in rows[0]]
        if missing:
            raise ValueError("dataset missing column(s): " + ", ".join(missing))
        tables: dict = {}
        cancelled = 0
        for row in rows:
            label = str(row["is_canceled"]).strip() == "1"
            cancelled += int(label)
            clean = {name: row[name] for name in CATEGORICAL_ALLOWED}
            for name in NUMERIC_RANGES:
                clean[name] = float(row[name])
            for name, bucket in _buckets(clean).items():
                cell = tables.setdefault(name, {}).setdefault(bucket, [0, 0])
                cell[0] += 1
                cell[1] += int(label)
        self.n_rows = len(rows)
        self.cancelled_rows = cancelled
        self.base_rate = (cancelled + self.alpha) / (len(rows) + 2 * self.alpha)
        self.tables = tables
        return self

    @classmethod
    def from_csv(cls, path: str, limit: int | None = None) -> "BerthKeepModel":
        with open(path, newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if limit is not None:
            rows = rows[:limit]
        return cls().train(rows)

    def predict(self, berth: dict) -> dict:
        if self.n_rows == 0:
            raise ValueError("model is not trained")
        clean = validate_berth(berth)
        base_logit = _logit(self.base_rate)
        score = base_logit
        drivers = []
        for name, bucket in _buckets(clean).items():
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
            action = "REPOSITION_BACKUP_VESSEL_AND_RECONFIRM"
        elif probability >= WATCH_BAND:
            band = "WATCH"
            action = "SEND_RECONFIRMATION_WITH_DEADLINE"
        else:
            band = "LOW"
            action = "CONFIRM_AS_BOOKED"
        nights = clean["stays_in_weekend_nights"] + clean["stays_in_week_nights"]
        berth_value = round(clean["adr_bhd"] * nights, 2)
        drivers.sort(key=lambda d: d["log_odds_contribution"], reverse=True)
        return {
            "model": "BERTHKEEP",
            "currency": CURRENCY,
            "berth_ref": clean["berth_ref"],
            "no_show_probability": probability,
            "band": band,
            "berth_value_bhd": berth_value,
            "value_at_risk_bhd": round(probability * berth_value, 2),
            "action": action,
            "top_drivers": drivers[:3],
            "dataset": DATASET_NAME,
            "rows_used": self.n_rows,
            "base_no_show_rate": round(self.cancelled_rows / self.n_rows, 4),
        }
