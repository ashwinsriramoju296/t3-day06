import contextlib
import csv
import io
import json
import os

import pytest

from t3d6 import cli, yachtkeep

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TELCO = os.path.join(ROOT, "data", "telco_slice.csv")


@pytest.fixture(scope="module")
def model():
    return yachtkeep.YachtKeepModel.from_csv(TELCO)


def make_client():
    return {
        "Contract": "Month-to-month",
        "InternetService": "Fiber optic",
        "PaymentMethod": "Electronic check",
        "TechSupport": "No",
        "OnlineSecurity": "No",
        "PaperlessBilling": "Yes",
        "tenure": 2,
        "MonthlyCharges": 49.0,
    }


def test_trains_on_real_slice(model):
    assert model.n_rows == 30


def test_predict_returns_expected_keys(model):
    r = model.predict(make_client())
    assert r["model"] == "YACHTKEEP"
    assert r["currency"] == "EUR"
    assert "churn_probability" in r
    assert "annual_value_at_risk_eur" in r


def test_value_at_risk(model):
    r = model.predict(make_client())
    assert r["annual_value_eur"] == 49.0 * 12
    assert r["annual_value_at_risk_eur"] == round(r["churn_probability"] * r["annual_value_eur"], 2)


def test_invalid_input_is_rejected(model):
    good = make_client()
    with pytest.raises(ValueError):
        model.predict(dict(good, Contract="Hourly"))
    with pytest.raises(ValueError):
        model.predict(dict(good, tenure=-1))
    with pytest.raises(ValueError):
        model.predict(dict(good, MonthlyCharges=9999))
    missing = dict(good)
    missing.pop("TechSupport")
    with pytest.raises(ValueError):
        model.predict(missing)


def test_cli_returns_json():
    c = make_client()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = cli.main(["yachtkeep", "--data", TELCO, "--client", json.dumps(c)])
    assert code == 0
    assert json.loads(buf.getvalue())["model"] == "YACHTKEEP"
