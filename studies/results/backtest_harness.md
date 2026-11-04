# Backtest harness — frozen day-ahead walk-forward

Data snapshot: `3237778eff51392c` | eval 2025-07-01 → 2026-11-02 (11,720 h)

Regime: day-ahead (no one-step AR). PRODUCTION is the frozen shipped artifact evaluated exactly as `Pipeline.compute_forecast` does — frozen L1, frozen coefficients, neighbours lagged 168 h, physics deseasonalised with the artifact's `physics_seasonal` block, local-calendar workday and holiday flags, `Y_fi_lag168` zeroed, softplus floor. Parity is pinned by tests/test_harness_production_parity.py. FRESH configs refit L1 and the ridge monthly and are for model experiments only — do NOT read them as production behaviour (backlog D6). Weather inputs are identical across configs, so the deltas are the honest signal.

| segment | n | mean € | PRODUCTION MAE (bias) | FRESH MAE (bias) | FRESH_CONS MAE (bias) |
|---|---:|---:|---:|---:|---:|
| ALL | 11,720 | 52 | 23.29 (-5.5) | 41.54 (+15.4) | 35.10 (+17.0) |
| WINTER Dec-Feb | 2,160 | 95 | 29.60 (-9.9) | 41.35 (+4.4) | 37.11 (+20.5) |
| SUMMER May-Jul | 2,934 | 34 | 20.12 (-7.8) | 34.37 (+14.8) | 30.06 (+14.8) |
| midday 8-12 UTC | 1,960 | 54 | 23.09 (-3.7) | 45.26 (+27.0) | 35.67 (+19.8) |
| evening 15-19 UTC | 1,954 | 71 | 31.40 (-10.0) | 52.03 (+13.9) | 42.98 (+16.5) |
| tail p95 price | 586 | 224 | 97.35 (-97.3) | 86.66 (-82.2) | 65.92 (-50.9) |

## Weekday bias by month (PRODUCTION)

| month | n | mean € | bias | MAE |
|---|---:|---:|---:|---:|
| 2025-07 | 549 | 27 | -4.2 | 13.7 |
| 2025-08 | 504 | 65 | -9.3 | 31.1 |
| 2025-09 | 528 | 48 | +2.0 | 21.5 |
| 2025-10 | 552 | 63 | -12.8 | 27.2 |
| 2025-11 | 480 | 58 | +5.0 | 21.0 |
| 2025-12 | 552 | 41 | +12.8 | 21.9 |
| 2026-01 | 528 | 126 | -9.8 | 33.5 |
| 2026-02 | 480 | 155 | -38.5 | 47.9 |
| 2026-03 | 528 | 29 | +2.9 | 16.3 |
| 2026-04 | 528 | 55 | -7.8 | 25.7 |
| 2026-05 | 504 | 60 | -23.4 | 29.0 |
| 2026-06 | 528 | 53 | -12.1 | 21.7 |
| 2026-07 | 546 | 17 | +15.7 | 19.5 |
| 2026-08 | 498 | 53 | +6.1 | 22.7 |
| 2026-09 | 528 | 69 | -5.4 | 35.4 |
| 2026-10 | 522 | 39 | -10.0 | 19.8 |

Isolated deltas: FRESH − DEPLOYED = value of retraining on fresh data; FRESH_CONS − FRESH = value of the physics-deseasonalisation consistency fix.
