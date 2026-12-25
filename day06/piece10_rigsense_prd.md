# Piece 10 - RIGSENSE (Kuwait, Oil)

## Product
RIGSENSE: rotating-equipment condition band for a Kuwait oil operations team.

## Problem
Rotating equipment (pumps and compressors) fails without warning. Operators have
sensor streams but no single triage number per asset per cycle. A fault becomes
an outage before anyone acts.

## User
Operations engineer at a Kuwait oil facility. Needs one screen, one number, one
threshold, one action per asset.

## Workflow
1. Train RIGSENSE on a reference set of healthy cycles (NASA C-MAPSS slice here).
2. Feed a new sensor record (asset, cycle, s2..s14).
3. Get health score, band (HEALTHY/WATCH/CRITICAL), action, top deviating sensors.
4. Rank a fleet snapshot to set inspection priority.

## Success metric
Mean time to detect a degrading asset drops. Measured by share of CRITICAL bands
caught before unplanned downtime. Target: 80 percent of degrading assets flagged
at WATCH or above.

## Dataset
NASA C-MAPSS Turbofan Engine Degradation Simulation Data Set, NASA Ames PCoE,
Saxena & Goebel 2008 (train_FD001.txt). Used as a proxy for rotating oil
equipment sensor deviation. Retrain on the asset's own telemetry before live use.

## Pricing
KWD 1,200 per asset per year, billed annually. Minimum 10 assets.

## GTM 3-step
1. Buyer: operations director at a Kuwait oil facility.
2. First channel: LinkedIn outreach to Kuwait oil and gas operations leaders.
3. First proof asset: a one-page condition-band report on a sample asset.

## FDC creative framing
A poster showing one pump, three sensor lines, and one red threshold band. The
headline reads "One number before the outage."

## Skill used
Sensor-deviation condition banding. Link:
https://github.com/ashwinsriramoju296/t3-day06/blob/main/skills/rigsense_condition_banding.md

## Thinking skills
Observation, Systems, Constraint, Decision, Probabilistic.

## Key insight
A condition band is more useful than a prediction when the data cannot support
a calibrated failure probability.

## Decision taken
Report a condition band, not a remaining-useful-life number. C-MAPSS is
simulation data and the output must not be presented as a forecast.

## Risk killed
Risk: presenting a simulation-based score as a real failure forecast.
How killed: PRD and code state "condition index from sensor deviation only, not
a remaining-useful-life claim." Tests check the note is present in output.

## MCPs and tools used
GitHub (repo create, commit), pytest, Python 3.12, Google Sheets, Notion,
Linear, Jira, terminal.

## Licence
Code is original (MIT). Data source NASA C-MAPSS is public domain (NASA).
No third-party code reused.
