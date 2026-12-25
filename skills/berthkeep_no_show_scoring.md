# Skill: Smoothed naive-Bayes no-show scoring

Source: local skill file in this repository.
Link: https://github.com/ashwinsriramoju296/t3-day06/blob/main/skills/berthkeep_no_show_scoring.md

## What it does
Scores a berth (or booking) slot for no-show risk using a smoothed naive-Bayes
additive log-odds scorecard. Inputs are categorical fields (segment, deposit type,
customer type) plus lead time and simple counts. Output is a probability band
(HIGH, WATCH, LOW) and a value-at-risk number.

## When to use
- Port berth slot allocation and repositioning decisions.
- Hotel or reservation no-show triage.
- Any binary outcome with mixed categorical and numeric drivers.

## Steps
1. Train on historical rows with a binary label (cancelled or not).
2. Compute base rate with Laplace smoothing (alpha = 1).
3. For each feature, bucket the value and store counts of total and positive.
4. For a new record, start from base logit and add per-feature log-odds contributions.
5. Convert to probability with sigmoid and clamp to [0.001, 0.999].
6. Band: 0.35 and above HIGH, 0.20 to 0.35 WATCH, below 0.20 LOW.
7. Multiply probability by booking value for value at risk.

## Limits
- Ranking signal, not a calibrated production probability.
- Retrain on the operator's own booking history before live use.
- Proxy datasets need validation on real port data.
