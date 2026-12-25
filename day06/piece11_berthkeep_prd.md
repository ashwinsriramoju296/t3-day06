# Piece 11 - BERTHKEEP (Bahrain, Shipping / Ports)

## Product
BERTHKEEP: berth-slot no-show risk for a Bahrain port operations team.

## Problem
Berth slots go unused when a vessel does not arrive as booked. The port loses
revenue and repositioning time. Planners have booking data but no risk score per
slot.

## User
Berth planner at a Bahrain port. Needs a no-show probability and a repositioning
action per booked slot.

## Workflow
1. Train BERTHKEEP on historical berth bookings (Hotel Booking Demand slice here).
2. Feed a new berth booking (berth_ref, segment, deposit, customer type, lead time,
   special requests, previous no-shows, adr, nights).
3. Get no-show probability, band (HIGH/WATCH/LOW), value at risk, action.
4. Sort the day's slots by risk to set backup plans.

## Success metric
Unused berth hours fall. Target: 30 percent fewer unused berth hours in the
first quarter.

## Dataset
Kaggle Hotel Booking Demand, Antonio, Almeida, Nunes, Data in Brief 2019,
119,390 rows, 32 columns. Used as a proxy for berth-slot no-shows. Retrain on
the port's own booking history before live use.

## Pricing
BHD 900 per port per year, billed annually.

## GTM 3-step
1. Buyer: port operations manager at a Bahrain port authority.
2. First channel: direct email and LinkedIn to Bahrain port and logistics leaders.
3. First proof asset: a no-show risk report on one week of real berth bookings.

## FDC creative framing
A poster of a port with empty berths highlighted in red and a single line:
"Which slot will not show up?"

## Skill used
Smoothed naive-Bayes no-show scoring. Link:
https://github.com/ashwinsriramoju296/t3-day06/blob/main/skills/berthkeep_no_show_scoring.md

## Thinking skills
Observation, Systems, Constraint, Decision, Probabilistic.

## Key insight
A no-show probability times booking value gives a clear repositioning priority.

## Decision taken
Use the hotel cancellation benchmark as a proxy and state it. Do not claim port
accuracy until retrained on port data.

## Risk killed
Risk: acting on a proxy model in a live port.
How killed: PRD and code label the dataset as a proxy and require retraining.
Tests check the dataset name appears in output.

## MCPs and tools used
GitHub (repo create, commit), pytest, Python 3.12, Google Sheets, Notion,
Linear, Jira, terminal.

## Licence
Code is original (MIT). Data source Kaggle Hotel Booking Demand is CC BY 4.0.
No third-party code reused.
