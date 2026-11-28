# pantryload

[![CI](https://github.com/SlateGitOrg/pantryload/actions/workflows/ci.yml/badge.svg)](https://github.com/SlateGitOrg/pantryload/actions/workflows/ci.yml)

![pantryload](assets/hero.png)

pantryload is a post-event analysis for trade promotions. It turns weekly retailer scan data into
promotion events, fits a log-linear model per retailer-SKU series, and splits every event into a
baseline, a gross lift, the pantry-loading dip in the weeks after it, and the units it took from
same-flavour sibling packs. The net lift feeds an event ROI that is shown next to the usual naive
number (promoted units minus the mean of the four weeks before). All data is synthetic: a seeded
simulator writes the scan data and the true per-event components, so the analysis is scored against
a known answer.

## The problem

A mid-size snack manufacturer spends about a fifth of gross sales on trade promotions at three
grocery retailers and judges each event by promoted-week units minus the average of the four weeks
before. That ignores the weeks after the event, when shoppers eat from their pantry instead of
buying, and the sibling pack sizes the promoted pack steals from. Worse, the four-week average is
itself depressed whenever the previous event's dip falls inside it. Deep-discount events look
profitable, and next year's promotion calendar repeats them.

## How it works

```mermaid
flowchart LR
    A["Weekly scan data<br/>units, TPR depth, feature, display"] --> B["Promotion events<br/>runs of promoted weeks,<br/>overlap flag"]
    A --> C["Per-series log-linear model<br/>seasonality, own, lag 1-2,<br/>sibling terms, HC1 errors"]
    C --> D["Smeared counterfactuals<br/>baseline, gross lift,<br/>dip, cannibalisation"]
    B --> D
    D --> E["Closure check<br/>baseline + components<br/>= fitted units"]
    D --> F["Event ROI<br/>net lift x margin<br/>less allowance and fees"]
    A --> G["Naive ROI<br/>units minus pre-4-week mean"]
    F --> H["Ranking and depth-band report"]
    G --> H
```

- `pantryload.events` groups consecutive promoted weeks of a series into events. The post window is
  the two weeks after the last promoted week. An event is marked `overlap` when a same-flavour
  sibling at the same retailer is promoted anywhere from its first promoted week to the end of its
  post window; such events stay out of the ROI ranking.
- `pantryload.model` fits one OLS per retailer-SKU series (statsmodels, HC1 standard errors) of log
  units on trend, three Fourier pairs with period 52.18 weeks, four holiday-week dummies,
  `log(1 - depth)` now and lagged one and two weeks, feature, display, and the `log(1 - depth)` of
  each same-flavour sibling in the same week. Retransforming from logs uses a Duan smearing factor
  per series. Dip and cannibalisation coefficients are pooled by inverse variance with confidence
  intervals. `--no-seasonality` drops the Fourier and holiday terms.
- `pantryload.decompose` applies the model terms one at a time in a fixed order (own promotion,
  lag 1, lag 2, then each sibling). Each term's units are the change it makes on top of the terms
  before it, and each is credited to exactly one event: gross lift to the event it belongs to, dip
  to the event whose lag it is, cannibalisation to the sibling's event that caused it. Net lift is
  gross minus dip minus cannibalisation, and a per-series check confirms that baseline plus all
  credited components equals fitted units in every week.
- `pantryload.roi` computes incremental gross profit as net lift times (list price minus unit cost),
  less the funded TPR allowance (70% of depth times retail price times all units sold in promoted
  weeks) and the fixed feature and display fees. ROI is profit over allowance plus fees.
- `pantryload.simulate` is the seeded generator and `pantryload.score` compares an analysis with the
  true components.

## Quick start

Python 3.12 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pantryload generate --seed 13 --out data/   # scan data and truth.json
pantryload events --data data/              # promotion events and overlaps
pantryload fit --data data/                 # elasticities and pooled coefficients
pantryload fit --data data/ --no-seasonality
pantryload roi --data data/ --truth         # ranking, naive ROI, depth bands
pantryload report --data data/ --out out/   # report.md and dip_profile.png

pytest -q
```

## Example output

All of this comes from `pantryload generate --seed 13 --out data/` followed by the commands above.
`roi --truth` adds the simulator's true net lift and ROI; the first ten ranked events:

```text
166 ranked events (4 overlap events excluded)
event  ret  sku     depth  baseline  gross    dip  cannib    net    ROI  naive ROI  true net  true ROI
-----  ---  ------  -----  --------  -----  -----  ------  -----  -----  ---------  --------  --------
E116   R3   SALT-S    10%     2,386  2,851    315     138  2,398  +2.18      +2.89     2,388     +2.09
E019   R3   SALT-S    15%     2,192  3,446    418     215  2,813  +1.34      +2.09     2,723     +1.35
E159   R2   BBQ-S     10%     2,102  1,975    340     121  1,514  +1.09      +2.11     1,321     +0.91
E111   R2   SALT-S    10%     1,077    926    151      90    685  +0.92      +1.64       676     +0.86
E082   R3   BBQ-S     15%     3,255  4,079  1,043     295  2,740  +0.90      +1.58     2,728     +0.91
E016   R2   SALT-S    15%     1,199  2,007    238     113  1,657  +0.81      +1.38     1,682     +0.82
E107   R2   SALT-S    10%     1,011  1,261    126      89  1,045  +0.79      +0.83     1,049     +0.77
E042   R3   BBQ-S     10%     1,562  1,085    263      94    729  +0.75      +2.29       667     +0.71
E108   R2   BBQ-S     20%       819  1,442    209     140  1,094  +0.72      +0.92       932     +0.46
E162   R3   BBQ-S     15%     1,611  1,580    391     153  1,036  +0.64      +1.54     1,232     +0.85
```

Naive against model by depth band (events that do not overlap a sibling's promotion). The naive
method rates the three shallower bands as profitable on balance; the model does not rate any band
as profitable:

```text
band    events  naive lift  net lift  naive ROI  model ROI  naive +  model +
------  ------  ----------  --------  ---------  ---------  -------  -------
10-19%      53      72,764    45,166      +0.47      -0.12       46       26
20-29%      53     112,172    70,743      +0.28      -0.22       40       20
30-39%      27      97,350    67,709      +0.12      -0.24       19       11
40%+        33     171,308   131,377      -0.10      -0.32       16       10
```

Recovered dip, cannibalisation, feature and display coefficients with 95% intervals next to the
true values (`pantryload fit`):

```text
pooled   estimate  ci low  ci high  true
-------  --------  ------  -------  ----
lag1        0.892   0.872    0.913  0.90
lag2        0.423   0.403    0.443  0.40
cross       0.484   0.470    0.499  0.50
feature     0.199   0.188    0.211  0.20
display     0.298   0.285    0.310  0.30
```

Scored against the simulator (the last section of `report.md`): correlation 0.998 between
estimated and true net lift, estimated total 100.3% of the true total, naive total lift 1.44 times
the true total net lift, ROI sign wrong on 2 of 166 events for the model and on 56 for the naive
method, 39% of events profitable in truth.

Own elasticities for retailer R3, which puts 70% of its promotions into its eight highest-seasonal
weeks, with and without seasonality terms (true values -2.00, -2.30, -2.65, -2.00, -2.35, -2.70 in
the order below):

```text
sku      full model   --no-seasonality
BBQ-F        -2.158             -2.532
BBQ-M        -2.069             -2.465
BBQ-S        -2.665             -3.132
SALT-F       -2.149             -2.586
SALT-M       -2.350             -2.848
SALT-S       -2.775             -3.221
```

![dip profile](assets/dip_profile.png)

## Design decisions

- **Separate OLS per series, pooled afterwards.** Elasticities differ by SKU and retailer, so each
  of the 18 series gets its own fit. The dip and cannibalisation coefficients are shared across the
  business in the simulator, so they are pooled by inverse variance to report one number with an
  interval. The cost is about 20 parameters per series fitted on 156 weeks.
- **Smearing instead of a plain exp().** `exp(prediction)` of a log model understates mean units
  by about `sigma^2 / 2`. Every counterfactual is multiplied by the series' Duan factor, and a test
  on a fixture with N(0, 0.3) noise shows plain exp() low by about 4.6% and the smeared mean
  within 2%.
- **Sequential term credit.** In a multiplicative model the effects of simultaneous terms
  interact, so there is no unique split. Applying terms in a fixed order gives each unit to exactly
  one event and keeps the closure check exact, at the price of an order dependence: a different
  order would move a few units between components of the same week.
- **The simulator's truth uses the same crediting convention.** `pantryload.simulate` builds the
  true per-event components with the same `decompose`, `derive_events` and `economics` code the
  analysis uses, so the true net lift also follows the sequential term order. The 0.998
  correlation shows that the model recovers the simulator's parameters, not that the credit order
  is neutral: against another convention the same data would give somewhat different per-event
  splits.
- **Every unit is valued at the promoted SKU's margin.** Net lift, including the units taken from
  sibling packs, is multiplied by the promoted SKU's list price less unit cost. A sibling with a
  different margin would change the cannibalisation cost, and the model does not price it
  separately.
- **Pooled intervals are optimistic.** Inverse-variance pooling treats the 18 series estimates as
  independent and estimating one common coefficient, so the 95% intervals (about +/-0.02) reflect
  sampling error only. Correlated errors across series, or coefficients that really differ by
  series, would widen them.
- **Overlap events are excluded, not adjusted.** When a sibling is promoted inside an event's post
  window the dip and the cannibalisation of the two events cannot be told apart from the data
  alone, so these events are flagged and left out of ranking and band totals rather than ranked
  with a guess.
- **Naive method kept in the output.** The pre-period comparison is computed with the same fees and
  allowance so the only difference between the two ROI columns is the lift estimate.
- **Seasonality is not optional in the model.** Retailer R3 promotes in its peak weeks, so without
  Fourier and holiday terms seasonal demand is credited to the discount and elasticity is inflated;
  `--no-seasonality` exists to show that.

## Testing

86 tests, `pytest -q`, offline and deterministic. They cover the event rules, the model design and
smearing, a hand-computed decomposition and its closure, the ROI arithmetic, the simulator's
documented properties, the CLI, and the acceptance checks against the true model: elasticity
recovery for all 18 series, pooled dip and cannibalisation coefficients, net-lift correlation,
naive overstatement, ROI sign errors, the R2 family-size deep-discount events, the seasonality
confound and the planted overlaps.

## Project layout

```text
src/pantryload/
  config.py     calendar, holiday weeks and shared constants
  simulate.py   seeded simulator with the true model
  data.py       panel arrays and CSV loading
  events.py     event derivation and overlap flag
  model.py      per-series OLS, smearing, pooling
  decompose.py  baseline, gross, dip, cannibalisation, closure
  roi.py        economics, naive method, ranking, depth bands
  score.py      comparison with the true components
  report.py     report.md and the dip profile chart
  render.py     text and markdown tables
  cli.py        generate, fit, events, roi, report
tests/          unit, CLI and acceptance tests
```

## License

MIT
