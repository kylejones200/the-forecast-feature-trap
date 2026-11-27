# Medium edit checklist

Paste from [`ARTICLE.md`](ARTICLE.md). Browser session here was signed out, so the live post was not edited.

## Must-fix

1. Replace `1⁰¹⁴` / `1e¹⁴` with something like `~10^16` (design-matrix condition number) or `~1e16`. Do not leave the broken superscript.
2. Replace “R² dropped below zero” with **R² = −1.4652** (broken timeline, trend only).
3. Soften “Removing features improved the forecast.” Use the ablation table: timeline alone ≈ −0.06; + yearly ≈ 0.57; + month = **0.6802**; + exogenous on the fixed timeline ≈ **0.65**.
4. Say which seasonal terms go with which dataset (monthly US = annual Fourier; daily Morocco = weekly + yearly).
5. Link the companion: https://github.com/kylejones200/the-forecast-feature-trap
6. Swap the hero/infographic for `figures/feature-trap.png` (now shows −1.4652 and the ablation note).

## Tone

`womp womp` is optional — keep or cut.

## Figures to upload

- `figures/feature-trap.png` — summary infographic
- `figures/us_gp_ablation.png` — one-change-at-a-time R² bars
