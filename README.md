# The Forecast Feature Trap

Public companion for:

https://medium.com/@kyle-t-jones/the-forecast-feature-trap-why-your-forecast-breaks-when-you-add-time-series-data-5df7df085ccf

Corrected article draft: [`ARTICLE.md`](ARTICLE.md)

## What this reproduces

U.S. monthly net generation (EIA) with a Gaussian Process, ablating **one change at a time**:

| Scenario | Holdout R² |
| --- | ---: |
| Broken timeline (trend only, separate origins) | **−1.4652** |
| Aligned timeline (trend only) | ≈ −0.06 |
| Aligned + yearly cycle | ≈ 0.57 |
| Aligned + yearly + month cycle | **0.6802** |
| Aligned seasonal + exogenous weather | ≈ 0.65 |

That table is the fix for the article’s original claim. The published post changed three things at once (drop exogenous features, align the timeline, add seasonality). Only the ablation shows that seasonality — not “fewer features” alone — recovered most of the baseline, and that re-adding exogenous features on the *corrected* timeline slightly hurts.

Morocco daily load is included to show collinear exogenous features (condition numbers ~10¹⁶) and which seasonal terms belong on a daily series (weekly + yearly).

## Quick start

```bash
pip install -e ".[dev]"
feature-trap --output-dir outputs
pytest
```

Outputs:

- `outputs/us_gp_ablation.csv` / `.png`
- `outputs/morocco_ablation.csv`

## Data

Bundled under `data/` (also in [`kylejones200/time_series`](https://github.com/kylejones200/time_series)):

- `us_all_sectors_generation_monthly.csv` — EIA U.S. all-sectors monthly net generation
- `us_all_sectors_generation_monthly_enriched.csv` — same + weather/holiday lags
- `morocco_daily_total_load.csv` / `_enriched.csv` — Morocco daily load

## Figures

- `figures/feature-trap.png` — article infographic
- `outputs/us_gp_ablation.png` — regenerated from the ablation CLI

## Seasonal terms (by dataset)

- **Monthly U.S. series:** day-of-year and calendar-month sin/cos both encode *annual* seasonality. There is no within-month cycle when you have one sample per month.
- **Daily Morocco series:** day-of-week and day-of-year sin/cos are the meaningful cycles.
