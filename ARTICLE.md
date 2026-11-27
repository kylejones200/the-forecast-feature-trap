# The Forecast Feature Trap: Why Your Forecast Breaks When You Add Time Series Data

**Hint: you need a better baseline, not a fancier model**

*Corrected draft for Medium (May 2026 post). Companion: https://github.com/kylejones200/the-forecast-feature-trap*

---

Most forecasting work jumps straight to deep learning or complex ensembles. That move skips the part that matters. A clean baseline tells you what the data can support. It shows you what signal exists before you add complexity.

I ran experiments with Gaussian Processes (and Greykite on the fast-moving series) on two energy datasets. The first setup failed. The second worked. The difference sat in the feature layer — and, importantly, more than one thing changed at once. The companion repo ablates each change separately so you can see which one actually moved the needle.

## Two Datasets, Two Regimes

The first dataset tracks U.S. monthly electricity generation from 2001 through 2025 (EIA `ELEC.GEN.ALL-US-99.M`). The series moves slowly. It shows clear seasonality and long-term structure.

The second dataset tracks daily electricity load in Morocco. The series reacts quickly. It shows sharp drops and fast rebounds.

Same pipeline idea. Same failure modes. Very different dynamics.

## When More Data Breaks the Model

I added exogenous variables. Weather. External signals. Derived features.

The models collapsed. On the Morocco design matrix, the condition number blew up to ~10¹⁶ (the published text printed “1⁰¹⁴” — a Medium superscript glitch for ~10¹⁴-scale instability). On the U.S. data, a broken time index alone drove Gaussian Process holdout R² to **−1.4652**. The code ran. The plots looked fine. The forecasts were wrong.

## Why This Happens

We assume more features improve a model. That assumption fails in time series. Two problems show up.

The first is temporal discontinuity. Train and test features used different time origins. The model saw two timelines. It tried to fit both. It failed. womp womp.

The second is multicollinearity. The enriched features moved together. The design matrix became unstable. The model fit noise instead of signal.

The failure looked like a modeling issue. It was a feature issue.

## The Fix (And What We Can Actually Claim)

In the original write-up I changed three things in one step:

1. Dropped the exogenous weather/holiday variables
2. Aligned every feature to one reference start date
3. Added sine/cosine seasonal terms

That bundle recovered a usable U.S. baseline (R² **0.6802**). It does **not** by itself prove that “removing features improved the forecast,” because the timeline fix and the seasonal terms changed at the same time.

So I re-ran the U.S. Gaussian Process one change at a time:

| Scenario | Holdout R² |
| --- | ---: |
| Broken timeline (trend only, separate origins) | −1.4652 |
| Aligned timeline (trend only) | ≈ −0.06 |
| Aligned + yearly cycle (day-of-year sin/cos) | ≈ 0.57 |
| Aligned + yearly + calendar-month sin/cos | **0.6802** |
| Aligned seasonal **plus** exogenous weather | ≈ 0.65 |

Two takeaways:

- Aligning the timeline was necessary and not sufficient. Trend-only on a corrected index was still a bad baseline.
- Seasonal structure did most of the recovery. Re-adding exogenous features on the *corrected* timeline slightly *hurt* R² (0.68 → 0.65). Feature removal helps here — but only after the timeline is fixed.

### Which seasonal terms belong to which dataset

- **U.S. monthly generation:** day-of-year and calendar-month sine/cosine both encode *annual* seasonality. On a monthly series, “monthly cycle” does not mean a within-month pattern — there is only one sample per month. Month sin/cos is still useful; it is an annual Fourier term indexed by calendar month.
- **Morocco daily load:** weekly (day-of-week) and yearly (day-of-year) terms are the meaningful cycles. Calendar-month sin/cos is only a coarse annual shape.

## What Changed in Practice

The Gaussian Process on the U.S. data moved from R² = −1.4652 to R² = 0.6802 (RMSE 21,792; MAE 16,964) once the timeline was shared and annual seasonality was in the feature set.

The Morocco data told a different story. A trend-and-seasonality model stayed better behaved than an exogenous-heavy fit whose design matrix was effectively singular. Greykite’s strength here was staying close to trend and seasonality instead of chasing unstable regressors. The companion reports condition numbers alongside error so you can see the collinearity directly.

## What the Model Still Misses

This approach explains the normal world. It does not explain shocks.

When the Morocco series drops sharply, a seasonal baseline stays near its mean pattern. It does not detect the break. That is expected. The model learned structure from history. The shock sits outside that structure.

## The Test That Matters

Before you add complexity, test your baseline. Check that the timeline is consistent across train and test. Check that seasonality uses terms that match the sampling frequency. Check that the forecast remains stable across splits. Add one feature family at a time and measure the change. If a multivariate model cannot beat this baseline, the issue is not the algorithm. It is the feature set.

## What to Do Next

Treat features as an experiment. Start with the target and time index. Add one feature at a time. Measure the change. If error increases, remove the feature. Do not assume that more data helps. In many cases, it makes the model worse.

## The Takeaway

Most teams add features too early. They add noise. They add instability. They lose the signal. A simple baseline does more than produce a forecast. It tells you what the system can support.

That is the step that saves time. And it is the step most people skip.

---

**Code and figures:** https://github.com/kylejones200/the-forecast-feature-trap
