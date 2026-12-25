# Piece 12 - YACHTKEEP (Monaco, Yachts)

## Product
YACHTKEEP: charter client retention for a Monaco yacht charter operator.

## Problem
Charter clients leave after one season. The operator does not know which clients
are at risk until they do not book again. Win-back spend is wasted on the wrong
clients.

## User
Charter sales manager in Monaco. Needs a churn score and a win-back action per
client.

## Workflow
1. Train YACHTKEEP on historical client records (Telco Customer Churn slice here).
2. Feed a client record (contract, service, payment, support, security, billing,
   tenure, monthly fee).
3. Get churn probability, band (HIGH/WATCH/LOW), annual value at risk, action.
4. Sort clients by risk to focus win-back effort.

## Success metric
Retained charter revenue rises. Target: 20 percent fewer high-risk clients lost
in the next season.

## Dataset
Kaggle Telco Customer Churn (IBM sample), 7,043 rows, 21 columns. Used as a
proxy for charter-client retention. Retrain on the operator's own client history
before live use.

## Pricing
EUR 1,500 per operator per year, billed annually.

## GTM 3-step
1. Buyer: charter sales director at a Monaco yacht charter company.
2. First channel: direct outreach at Monaco yacht shows and LinkedIn.
3. First proof asset: a churn risk report on one season of client data.

## FDC creative framing
A video concept: a charter client walking away from a dock, with the line
"Who is about to not book again?"

## Skill used
Smoothed naive-Bayes churn scoring. Link:
https://github.com/ashwinsriramoju296/t3-day06/blob/main/skills/yachtkeep_churn_scoring.md

## Thinking skills
Observation, Systems, Constraint, Decision, Probabilistic.

## Key insight
A churn probability times annual value gives a clear win-back priority.

## Decision taken
Use the telco churn benchmark as a proxy and state it. Do not claim charter
accuracy until retrained on charter data.

## Risk killed
Risk: spending win-back budget on low-value clients.
How killed: output includes annual value at risk, so effort ranks by value, not
by count.

## MCPs and tools used
GitHub (repo create, commit), pytest, Python 3.12, Google Sheets, Notion,
Linear, Jira, terminal.

## Licence
Code is original (MIT). Data source Kaggle Telco Customer Churn (IBM sample)
is public domain (IBM sample). No third-party code reused.
