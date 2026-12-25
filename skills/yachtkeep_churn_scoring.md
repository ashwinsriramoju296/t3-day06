# Skill: Smoothed naive-Bayes churn scoring

Source: local skill file in this repository.
Link: https://github.com/ashwinsriramoju296/t3-day06/blob/main/skills/yachtkeep_churn_scoring.md

## What it does
Scores a charter or subscription client for churn risk using a smoothed
naive-Bayes scorecard. Inputs are contract type, service type, payment method,
support and security flags, paperless billing, tenure and monthly charges.
Output is a probability band (HIGH, WATCH, LOW) and an annual value at risk.

## When to use
- Charter client retention and win-back prioritisation.
- Subscription churn triage in small and medium businesses.
- Any binary churn outcome with mixed categorical and numeric drivers.

## Steps
1. Train on historical rows with a binary churn label.
2. Compute base rate with Laplace smoothing (alpha = 1).
3. Bucket tenure into bands (0-6, 7-12, 13-24, 25-48, 49+ months).
4. For each feature, store counts of total and churned per bucket.
5. For a new client, start from base logit and add per-feature log-odds contributions.
6. Convert to probability with sigmoid and clamp to [0.001, 0.999].
7. Band: 0.35 and above HIGH, 0.15 to 0.35 WATCH, below 0.15 LOW.
8. Multiply probability by annual value for value at risk.

## Limits
- Ranking signal, not a calibrated production probability.
- Retrain on the operator's own client history before live use.
- Proxy datasets need validation on real charter data.
