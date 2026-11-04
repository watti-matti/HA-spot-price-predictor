# v2.19.0 — weather-independent seasonality, capacity-aware wind and solar

## Summary

The L1 seasonal baseline no longer carries weather, and the wind and solar
terms now scale with installed capacity. The live forecast carries the
whole weather-dependent impact instead of part of it being frozen into
calendar bins.

Measured against v2.17.1 on identical rows: **5–8.5 % lower MAE**,
Diebold–Mariano t +4.51. The largest verified model improvement in this
project; the previous best candidate was +1.70 %.

This is a **model release**. It changes the artifacts and therefore the
model fingerprint, so the per-hour bias corrector and the DtACI fan chart
reset — see Upgrade notes.

## The defect

The FI price annual cycle was estimated as 53 week-of-year bin **means**,
unsmoothed, on data from 2023-01. Two measurements showed that is the
weakest part of the model:

| | |
|---|---|
| Annual curve replication across disjoint year-halves | **corr 0.544** |
| Shift in one week bin from excising a single nuclear outage | up to **14.28 EUR/MWh** |

Roughly half of what the model encoded as weekly seasonality did not
reproduce on different years — and that fitted noise was then applied to
every future year.

The cause is weather. The L2 weather features are deviations from their
own climatologies, so pooled over many years they average to zero inside
a week bin. But there are only 3–4 years (45 bins have 4 distinct years,
7 have 3). With the wind coefficient at −98.82:

```
weather contribution W = Σ coef × Y_weather   sd 29.93 EUR/MWh
  per (bin, YEAR) mean of W                   sd 17.66
  => contamination of a 4-year bin mean        8.83 EUR/MWh
P_week signal sd                              22.66
  => ~39 % of the apparent weekly amplitude was weather noise
```

Whatever the wind happened to do in week 37 of 2024 was being applied to
every future week 37.

A second, independent defect made the first unfixable on its own. The
physics features were **capacity-blind** — `_sigmoid_turbine_rho` is a
0–1 power-curve fraction and `_solar_effective` is W/m², and installed
capacity appeared nowhere in the inference closure — while the fleet grew:

```
wind  2023-H1  5551 MW -> 2026-H2  9471 MW   +70.6 %
solar 2023-H1   664 MW -> 2026-H2  1956 MW  +194.6 %
```

The same feature value meant **1.71×** the megawatts by the end of the
window, so one coefficient had to average over that. Subtracting a
capacity-blind weather contribution from history would be mis-scaled by
up to 71 % at the window edges, leaving a trending residual that the
per-year bins would simply re-absorb.

## The fix

**Capacity-aware physics features.** Wind and solar are now GW of
potential generation: the power-curve fraction times installed wind
capacity, and irradiance normalised to standard test conditions times
installed PV capacity. The coefficients become physically readable —
wind **−11.77 EUR/MWh per GW** (was −98.82 per dimensionless fraction),
solar **−4.81 per GW** (was −0.0248 per W/m²).

**Weather-independent L1.** The FI seasonal components are fitted on
`price − W`, where W is the capacity-aware wind/solar/temperature
contribution, iterated with L2 until the seasonal curve settles —
5 iterations, final `max|Δseas|` 0.0311 EUR/MWh against a 0.1 tolerance.

Effect on the artifact itself:

| | before | after |
|---|--:|--:|
| FI `P_week` sd | 22.66 | **18.48** |
| FI `P_week` range | −39.2 … +64.9 | **−35.1 … +36.2** |
| Annual-curve replication | 0.544 | **0.767** |

**Only `components["fi"]` changed.** The se1/se3/ee, wind, solar, temp,
cloud and ghi_cs components are byte-identical to v2.17.1. Neighbour
prices keep their full weather-dependent seasonality by design: there is
no weather model for SE/EE, and the cross-border features consume their
total level.

## Measured improvement

Frozen artifacts, identical rows, 112,880 scored hours, origin 06:00 UTC,
170 h horizon, eval 2025-01 … 2026-11.

| config | MAE | bias | p90+ | RMSE | vs v2.17.1 |
|---|--:|--:|--:|--:|--:|
| v2.17.1 (previous) | 24.94 | +0.75 | 61.89 | 36.39 | — |
| refit, old estimator | 24.68 | +0.73 | 61.84 | +1.05 % |
| **v2.19.0** | **23.42** | −1.24 | 61.96 | 34.88 | **+6.10 %** |

Diebold–Mariano paired by origin, Bartlett HAC(7), T = 664 origins:
**t +4.51** on MAE, +2.92 on MSE.

**Honest range: 5–8.5 %.** The +6.10 % figure carries a training-window
asymmetry — v2.17.1 trained to 2026-06-26 while v2.19.0 trained to
2026-11-02, so the new model saw more of the eval window in-sample. The
two fair framings are the same-window comparison (**+5.10 %**, against
the refit-with-old-estimator control) and the monthly-refit study, which
is out-of-sample by construction (**+8.54 %**, DM t +7.08).

### By season

| season | hours | mean price | v2.17.1 | v2.19.0 | gain |
|---|--:|--:|--:|--:|--:|
| winter Dec–Feb | 24,749 | 77.9 | 29.81 | 27.12 | **+9.01 %** |
| autumn Sep–Nov | 25,585 | 46.6 | 25.64 | 23.47 | +8.45 % |
| spring Mar–May | 31,266 | 40.6 | 24.90 | 23.92 | +3.91 % |
| summer Jun–Aug | 31,280 | 33.4 | 20.56 | 19.95 | +2.99 % |

The gain tracks the heating season, which is where the weather
contamination of the calendar bins was largest.

### By predicted price band

| band EUR/MWh | hours | v2.17.1 | v2.19.0 | gain |
|---|--:|--:|--:|--:|
| < 0 | 15,798 | 11.83 | 10.95 | +7.49 % |
| 0–20 | 18,456 | 9.63 | 10.34 | **−7.38 %** |
| 20–50 | 29,464 | 21.01 | 19.35 | +7.91 % |
| 50–100 | 34,985 | 34.38 | 32.19 | +6.35 % |
| 100–200 | 13,288 | 41.20 | 37.71 | +8.48 % |
| > 200 | 889 | 91.49 | 92.63 | **−1.24 %** |

### By lead day

| | D+1 | D+2 | D+3 | D+4 | D+5 | D+6 | D+7 | D+8 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| v2.17.1 | 23.43 | 24.44 | 24.76 | 24.98 | 25.27 | 25.49 | 25.75 | 30.43 |
| v2.19.0 | 22.29 | 23.16 | 23.43 | 23.56 | 23.65 | 23.61 | 23.80 | 28.57 |

Better at every lead, and the gain widens with horizon. Better in 20 of
23 months.

## What this does NOT improve

Stated plainly, because the breakdown above invites the opposite reading:

- **The extreme tail is unchanged.** p90+ MAE 61.89 → 61.96, and the
  > 200 EUR/MWh band is 1.2 % worse. The gain is broad-based across the
  bulk of the distribution, not concentrated in spikes.
- **Monthly bias is unchanged** (6.66 → 6.64). This is an accuracy gain,
  not a level-tracking fix.
- **The 0–20 band is 7.4 % worse.** The model now carries a −1.24 bias
  against +0.75, so it predicts low more readily and the cheap band pays
  for it. Small absolutely (9.63 → 10.34 EUR/MWh) but it is the band that
  decides battery charge windows.

An asinh variance-stabilising transform was evaluated on this baseline
specifically to attack the tail, on two eval windows, and **rejected**:
it makes the 90–95th percentile band 14–16 % worse to make the top 5 %
2–5 % better, so the top decile is net worse. See
`studies/exp_asinh_on_v219.py`.

## Runtime changes

- Fingrid datasets **267** (installed PV capacity) and **268** (wind
  capacity used in the forecast) are now fetched.
- A **failed capacity fetch omits the value** rather than writing 0.0,
  and the pipeline falls back to the artifact's `capacity_reference`
  (wind 9552.57 MW, solar 2073.8 MW), reproducing the trained scaling.
  A zero would null the renewable terms and read as "no renewables
  installed".
- Capacity scaling is **gated on `capacity_scaled` in the spike
  artifact**. Absent, the exact previous code path runs — an installation
  on an older artifact is unaffected.
- `backtest_harness` honours the same gate. It had built capacity-blind
  features against capacity-scaled coefficients and disagreed with
  `Pipeline.compute_forecast` by 113.9 EUR/MWh;
  `test_harness_production_matches_pipeline` caught it, and the two now
  agree to < 1e-6.

## Upgrade notes

- **Calibrators reset.** The model fingerprint changes, so the per-hour
  bias corrector discards its state (~14 days to rewarm) and the DtACI
  fan chart cold-starts (1–3 weeks). Expect wider intervals and larger
  bias for the first fortnight.
- **Expect a larger raw bias initially.** Without the corrector this
  model's structural bias is −5.46 EUR/MWh against −1.24 corrected. The
  3-day-half-life corrector absorbs it, but the first days will look
  worse than the numbers above.
- **A Fingrid API key is recommended but not required.** Without one, the
  capacity values fall back to the artifact reference and the forecast is
  still correct — it just stops tracking the build-out.
- No configuration changes. No entity or service changes.

## Verification

735 tests pass, 5 skipped. `studies/verify_baseline.py` reports all eight
fingerprint components MATCH with the harness result hash reproduced
identically. Baseline re-recorded in `studies/results/BASELINE.json` and
documented in `docs/TRAINING_BASELINE.md`.
