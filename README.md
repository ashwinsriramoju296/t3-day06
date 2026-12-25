# t3-day06: Track 3, Day 6 (2026-12-25) (AI-First Product Manager)

Three product proofs for three industries and three countries:
Oil (Kuwait), Shipping / Ports (Bahrain), Yachts (Monaco).
No industry plus country combination repeats an earlier piece.

| Piece | Product | Industry | Country | Dataset | Prototype |
|---|---|---|---|---|---|
| 10 | RIGSENSE | Oil | Kuwait | NASA C-MAPSS Turbofan Engine Degradation Simulation Data Set, NASA Ames PCoE, Saxena & Goebel 2008 | `t3d6/rigsense.py` |
| 11 | BERTHKEEP | Shipping / Ports | Bahrain | Kaggle Hotel Booking Demand, Antonio, Almeida, Nunes, Data in Brief 2019, 119,390 rows, 32 columns | `t3d6/berthkeep.py` |
| 12 | YACHTKEEP | Yachts | Monaco | Kaggle Telco Customer Churn (IBM sample), 7,043 rows, 21 columns | `t3d6/yachtkeep.py` |

PRDs: `day06/piece10_rigsense_prd.md`, `day06/piece11_berthkeep_prd.md`,
`day06/piece12_yachtkeep_prd.md`.

## What is real and what is not
- All files in `data/` are real rows from the named public datasets (see `data/MANIFEST.md`). No simulated rows are committed.
- RIGSENSE uses C-MAPSS as a proxy for rotating oil equipment. It reports a sensor-deviation condition band, not a remaining-useful-life prediction.
- BERTHKEEP and YACHTKEEP models are smoothed naive-Bayes scorecards. Their probabilities are ranking signals, not calibrated production probabilities.
- BERTHKEEP uses a hotel booking cancellation dataset as a berth no-show proxy. YACHTKEEP uses a telecom churn dataset as a charter retention proxy. Both PRDs require retraining on the operator's own data before live use.
- All prices are proposed list prices for these product proofs, not observed market prices.
- No client names, no client data, no invented links.

## Layout
```
t3d6/          Python package: rigsense, berthkeep, yachtkeep, cli
tests/         pytest suite
data/          real dataset slices + MANIFEST.md
scripts/       fetch_datasets.py
day06/         one PRD per piece
skills/        named skill files (one per piece)
```

## Run
```
cd t3-day06
python3 -m pytest -q
python3 -m t3d6.cli rigsense --data data/cmapss_slice.csv --record '{"asset":1,"cycle":1,"s2":641.82,"s3":1589.70,"s4":1400.60,"s7":554.36,"s11":47.47,"s12":521.66,"s14":8138.62}'
python3 -m t3d6.cli berthkeep --data data/hotel_slice.csv --berth '{"berth_ref":"B-1","market_segment":"Online TA","deposit_type":"No Deposit","customer_type":"Transient","lead_time":200,"total_of_special_requests":0,"previous_cancellations":0,"adr_bhd":180.0,"stays_in_weekend_nights":2,"stays_in_week_nights":3}'
python3 -m t3d6.cli yachtkeep --data data/telco_slice.csv --client '{"Contract":"Month-to-month","InternetService":"Fiber optic","PaymentMethod":"Electronic check","TechSupport":"No","OnlineSecurity":"No","PaperlessBilling":"Yes","tenure":2,"MonthlyCharges":49.0}'
```

Python 3.12, standard library only. pytest needed to run tests.

## Test result (real output, run 2026-12-25)
```
$ python3 -m pytest -q
15 passed in 0.08s
```

## Licence
Code is original, MIT. Data sources: NASA C-MAPSS (public domain), Kaggle Hotel
Booking Demand (CC BY 4.0), Kaggle Telco Customer Churn (IBM sample, public).
No third-party code reused. MIT/Apache/BSD only. No GPL/LGPL/AGPL code.
