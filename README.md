# Do reported cases still forecast COVID-19 hospital occupancy after testing was restricted?

Triumphant Babalola, December 2026

![Figure](outputs/figure.png)

Between 23 December 2021 and 25 January 2022, Canada's four largest provinces restricted publicly funded PCR testing to people at high risk or in high-risk settings, and positive rapid tests were mostly left out of the official counts. Reported cases stopped tracking infections the way they had. I wanted to know whether a forecaster who kept using cases to predict hospital occupancy would have been misled. The answer depends on how cases enter the model. A model built on the level of reported cases under-forecast occupancy by more than half. A model built on week-to-week case growth kept working in every province, with about half the error of simply assuming occupancy stays where it is.

## Why this question

Most forecasting models that use reported cases were built and validated on data from before testing was restricted, so it is fair to ask whether they survived the change. I also wanted to know which form of the case signal was affected, because "cases" can mean the raw count or the rate at which the count is changing, and those behave differently when a smaller share of infections gets reported.

## When each province changed the rules

The provinces did not move together, and two of them tightened in stages. The table gives the first restriction and the last tightening for each, with the news report the dates come from.

| Province | First restriction | Last tightening in the period | Notes |
|---|---|---|---|
| Ontario | 31 Dec 2021 | 31 Dec 2021 | PCR limited to high-risk symptomatic people and high-risk settings ([CBC](https://www.cbc.ca/1.6300831)) |
| Quebec | 4 Jan 2022 | 4 Jan 2022 | PCR reserved for high-risk groups; school staff added back from 15 Jan ([CBC](https://www.cbc.ca/1.6304313)) |
| Alberta | 23 Dec 2021 | 10 Jan 2022 | Shift to rapid tests on 23 Dec; formal eligibility limits on 10 Jan ([CBC](https://www.cbc.ca/1.6309706)) |
| British Columbia | 28 Dec 2021 | 25 Jan 2022 | PCR triaged to higher-risk people from late Dec; most residents ineligible from 25 Jan ([Global News](https://globalnews.ca/news/8538386/covd-19-b-c-new-testing-criteria)) |

For each province, the "before" period is the weeks that ended before its first restriction, and the "after" period is the weeks that started on or after its last tightening. The weeks in between are a transition, when some rationing was already happening but the rules had not settled, and I leave them out of both periods rather than guess which side they belong on. That removes one week each for Ontario and Quebec, three for Alberta and five for British Columbia.

## Data

I used provincial cumulative cases and COVID-19 hospital occupancy from the COVID-19 Canada Open Data Working Group's CovidTimelineCanada repository (github.com/ccodwg/CovidTimelineCanada), downloaded on 1 December 2026. The four provinces cover the weeks of 6 July 2020 to 26 June 2023, which is 156 weeks each.

Everything is weekly. New cases are summed over the week and occupancy is averaged. Weekly aggregation also smooths over the provinces that moved to weekly reporting partway through.

## What I fitted

The targets are hospital occupancy 1, 2 and 3 weeks ahead. In the equations below, y is log weekly occupancy, c is log weekly cases, h is the horizon, and g marks a one-week change.

I ran two kinds of experiment.

**Frozen models** are fitted once by least squares on each province's pre-restriction weeks, then applied unchanged to its post-restriction weeks. This mimics a model that was built in 2021 and never retrained. There are three:

- The case-growth model predicts the change in occupancy from recent occupancy growth and recent case growth: y(t+h) − y(t) = a + b·g_y(t) + d·g_c(t). This is roughly what a careful forecaster would use.
- The case-level model predicts occupancy from the current case count: y(t+h) = a + b·c(t). This is the naive version, and the one that under-reporting should hurt most.
- Persistence assumes occupancy stays at its current value. It is the floor any useful model has to beat.

**Rolling models** are refitted every week on the previous 12 weeks, using only data that would have been available at the forecast origin. This mimics a forecaster who keeps retraining. I compared persistence, a model with occupancy growth alone, and the same model with case growth added. The gap between the last two is the value of the case signal.

Error is absolute percentage error throughout. For the rolling comparison, the 95% intervals come from a moving-block bootstrap over weeks, with block length 6, 2,000 replicates and seed 20261201.

## What broke and what held

The first thing to notice is how much the relationship between cases and beds shifted. Before the restrictions, a thousand weekly reported cases in Ontario went with about 74 occupied beds the following week. Afterwards it was 172. The other provinces moved further.

| Median occupancy per 1,000 weekly cases (cases lagged one week) | Before | After | Ratio |
|---|---|---|---|
| Ontario | 74 | 172 | 2.3× |
| Quebec | 79 | 310 | 3.9× |
| Alberta | 92 | 348 | 3.8× |
| British Columbia | 74 | 514 | 6.9× |

**The case-level model fell apart immediately.** Trained on pre-restriction data, it kept expecting the old relationship, so afterwards it forecast roughly a third of the occupancy that actually occurred. Two weeks ahead, the median ratio of forecast to actual was 0.44 in Ontario, 0.25 in Quebec and 0.32 in Alberta. British Columbia was worst at 0.15. The model's median error went from 20.3% before the restrictions, where it was fitted, to 69.7% after.

**The case-growth model did not.** Its median two-week error after the restrictions was 7.3%, against 13.4% for persistence, and it beat persistence in all four provinces. The pattern holds at every horizon.

| Median absolute % error after restriction | 1 week | 2 weeks | 3 weeks |
|---|---|---|---|
| Case-growth model (frozen) | 3.5 | 7.3 | 12.2 |
| Persistence | 7.6 | 13.4 | 19.4 |
| Case-level model (frozen) | 71.3 | 69.7 | 68.7 |

So the frozen comparison says the growth form of the case signal survived the testing change and the level form did not. The rolling experiment asks a slightly different question: if you were retraining every week anyway, did cases still add anything?

They did, in both periods. Adding case growth to the rolling occupancy-growth model lowered the median two-week error from 22.1% to 12.5% before the restrictions and from 13.1% to 8.3% after. In mean terms the improvement was 11.2 percentage points before (95% CI 6.0 to 17.1) and 9.0 after (95% CI 1.9 to 14.4). The point estimate is a little smaller after the restrictions, but the two intervals overlap almost entirely, so the data do not clearly say the case signal lost value.

What did change is how closely case growth tracked what came next, and here the provinces part ways. The correlation between case growth in a given week and occupancy growth over the following two weeks fell in Ontario, Quebec and Alberta, with Alberta falling furthest. In British Columbia it rose.

| Correlation of case growth with occupancy growth over the next 2 weeks | Before | After |
|---|---|---|
| Ontario | 0.91 | 0.78 |
| Quebec | 0.82 | 0.74 |
| Alberta | 0.76 | 0.59 |
| British Columbia | 0.55 | 0.75 |

## One possible explanation

Suppose restricted testing cut the share of infections that got reported by a roughly constant factor. On a log scale that is a one-off drop in the level of cases, while the week-on-week changes stay largely the same. That is exactly the pattern here: the model that depends on the level failed, and the model that depends on the changes held. The weaker correlations in Ontario, Quebec and Alberta suggest the factor was not constant there, which is no surprise given that eligibility rules and rapid-test supply kept moving. The rise in British Columbia does not fit this story, and I do not have an explanation for it.

## Limitations

- The rise in occupancy per case mixes under-reporting with other changes, including lower severity under Omicron, higher vaccination coverage, and patients admitted with COVID-19 rather than for it. This study cannot separate these.
- Only simple linear models and four provinces were tested. No compartmental, agent-based or hybrid model was evaluated.
- Pre-restriction errors for the frozen models are in-sample.
- The post-restriction period was less volatile, and persistence error also fell. Error levels are therefore only compared within each period.
- Policy dates come from news reports of provincial announcements. Testing rules kept changing after the dates listed, and rapid-test supply varied.

## Reproduce

Requires Python 3.11 or later.

```
pip install -e ".[dev]"
python -m hosp_forecast
pytest
```

The first command installs the package and its dependencies. The exact versions behind the published numbers are in `requirements-lock.txt`. The second runs the rolling experiment, the frozen experiment and the figure in that order and writes everything to `outputs/`: `results.json` and `forecasts.csv` from the rolling experiment, `frozen_results.json` and `frozen_forecasts.csv` from the frozen one, and `figure.png`. A single stage can be run with `python -m hosp_forecast rolling`, `frozen` or `figure`. The tests include a regression check that the pipeline still reproduces the published results.

The province dates and every other setting are in `hosp_forecast/config.py`. The data used are in `data/`.
