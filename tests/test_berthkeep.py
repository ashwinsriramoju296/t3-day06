import contextlib
import csv
import io
import json
import os

import pytest

from t3d6 import berthkeep, cli

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOTEL = os.path.join(ROOT, "data", "hotel_slice.csv")


@pytest.fixture(scope="module")
def model():
    return berthkeep.BerthKeepModel.from_csv(HOTEL)


def make_berth(ref="B-1"):
    return {
        "berth_ref": ref,
        "market_segment": "Online TA",
        "deposit_type": "No Deposit",
        "customer_type": "Transient",
        "lead_time": 200,
        "total_of_special_requests": 0,
        "previous_cancellations": 0,
        "adr_bhd": 180.0,
        "stays_in_weekend_nights": 2,
        "stays_in_week_nights": 3,
    }


def test_trains_on_real_slice(model):
    assert model.n_rows == 30


def test_predict_returns_expected_keys(model):
    r = model.predict(make_berth("B-X"))
    assert r["model"] == "BERTHKEEP"
    assert r["currency"] == "BHD"
    assert "no_show_probability" in r
    assert "top_drivers" in r


def test_value_at_risk(model):
    r = model.predict(make_berth("B-VAL"))
    assert r["berth_value_bhd"] == 180.0 * 5
    assert r["value_at_risk_bhd"] == round(r["no_show_probability"] * r["berth_value_bhd"], 2)


def test_invalid_input_is_rejected(model):
    good = make_berth()
    with pytest.raises(ValueError):
        model.predict(dict(good, berth_ref=""))
    with pytest.raises(ValueError):
        model.predict(dict(good, lead_time=-1))
    with pytest.raises(ValueError):
        model.predict(dict(good, deposit_type="Cash"))
    missing = dict(good)
    missing.pop("market_segment")
    with pytest.raises(ValueError):
        model.predict(missing)


def test_cli_returns_json():
    b = make_berth()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = cli.main(["berthkeep", "--data", HOTEL, "--berth", json.dumps(b)])
    assert code == 0
    assert json.loads(buf.getvalue())["model"] == "BERTHKEEP"
