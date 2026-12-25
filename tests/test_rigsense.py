import contextlib
import csv
import io
import json
import os

import pytest

from t3d6 import cli, rigsense

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CMAPSS = os.path.join(ROOT, "data", "cmapss_slice.csv")


@pytest.fixture(scope="module")
def model():
    return rigsense.RigSenseModel.from_csv(CMAPSS)


@pytest.fixture(scope="module")
def rows():
    with open(CMAPSS, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def row_to_record(row):
    rec = {"asset": int(row["unit"]), "cycle": int(row["cycle"])}
    for s in rigsense.SENSORS:
        rec[s] = float(row[s])
    return rec


def test_trains_on_real_slice(model):
    assert model.n_rows == 30
    assert len(model.medians) == 7


def test_early_and_late_life_bands(model):
    early_rec = {"asset": 1, "cycle": 1, **{s: round(model.medians[s], 3) for s in rigsense.SENSORS}}
    early = model.predict(early_rec)
    late = model.predict(dict(early_rec, s2=665.0, s3=1650.0, s4=1520.0, s7=600.0, s11=57.0, s12=580.0, s14=8350.0))
    assert early["band"] == "HEALTHY"
    assert early["action"] == "CONTINUE_OPERATIONS"
    assert late["band"] == "CRITICAL"
    assert late["action"] == "SHUT_DOWN_AND_INSPECT"
    assert early["currency"] == "KWD"


def test_rank_fleet_orders_worst_first(model):
    early = {"asset": 1, "cycle": 1, **{s: round(model.medians[s], 3) for s in rigsense.SENSORS}}
    late = dict(early, s2=665.0, s3=1650.0, s4=1520.0, s7=600.0, s11=57.0, s12=580.0, s14=8350.0)
    ranked = model.rank_fleet([early, late])
    assert len(ranked) == 2
    assert ranked[0]["priority_rank"] == 1
    assert ranked[1]["priority_rank"] == 2


def test_invalid_input_is_rejected(model, rows):
    good = row_to_record(rows[0])
    with pytest.raises(ValueError):
        model.predict(dict(good, asset=0))
    with pytest.raises(ValueError):
        model.predict(dict(good, s14=10.0))
    with pytest.raises(ValueError):
        model.predict(dict(good, s2="warm"))
    missing = dict(good)
    missing.pop("s11")
    with pytest.raises(ValueError):
        model.predict(missing)
    with pytest.raises(ValueError):
        model.rank_fleet([])


def test_cli_returns_json(model, rows):
    rec = row_to_record(rows[0])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = cli.main(["rigsense", "--data", CMAPSS, "--record", json.dumps(rec)])
    assert code == 0
    assert json.loads(buf.getvalue())["model"] == "RIGSENSE"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = cli.main(["rigsense", "--data", CMAPSS, "--record", json.dumps([rec]), "--rank"])
    assert code == 0
    assert json.loads(buf.getvalue())[0]["priority_rank"] == 1
