# Data manifest for t3-day06

All committed slices are real rows from public datasets. No simulated rows.

| File | Source | Rows | SHA256 |
|---|---|---|---|
| data/cmapss_slice.csv | NASA C-MAPSS Turbofan Engine Degradation Simulation Data Set, NASA Ames PCoE, Saxena & Goebel 2008 (train_FD001.txt) | 30 | 8cbc308ce937a6c50f8fc2d8a29ac93cad7048ab67215151ed094970870fc61f |
| data/hotel_slice.csv | Kaggle Hotel Booking Demand, Antonio, Almeida, Nunes, Data in Brief 2019 | 30 | 3822ddfe4c66a29c46d36d0436afebf9b184f8909f003e1c86c3b6160613de21 |
| data/telco_slice.csv | Kaggle Telco Customer Churn (IBM sample) | 30 | 5cccfb7a97b0b1521265b41c900c67f743a2049b2b44a2bd5f6c1394675ab418 |

Proxy notes:
- RIGSENSE uses C-MAPSS as a proxy for rotating oil equipment (pumps and compressors). Retrain on the asset's own telemetry before live use.
- BERTHKEEP uses Hotel Booking Demand as a proxy for berth-slot no-shows.
- YACHTKEEP uses Telco Customer Churn as a proxy for charter-client retention.
