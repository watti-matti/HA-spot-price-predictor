"""Is the 53-bin weekly price seasonality signal, or fitted noise?

THE CONCERN (user, 2026-11-04): with only a few years of history, a
week-of-year bin rests on ~4 independent realisations, so one incidental
disturbance — a nuclear service break, a cold snap — lands almost
undiluted in that bin and is then applied to every future year. Monthly
alignment would pool ~4.4x more data per bin, and an outside-temperature
alignment might capture the physical driver directly.

WHAT MAKES THIS POINTED. The shipped artifact smooths P_week for the
WEATHER inputs (wind 7, solar 7, temp 9, cloud 7) but leaves the PRICE
inputs raw at 53 free bins — and prices are fitted on 2023-01 onward
(~3.5 years) while weather gets 2018 onward (~8.5 years). The series
with the fewest effective observations and the most regime noise is the
one left unsmoothed.

THE TEST. Nothing here is a forecast comparison yet; this asks the prior
question, which is whether each parameterisation REPLICATES.

  * split-half: fit on {2023, 2025}, fit on {2024, 2026}, correlate the
    two fitted annual profiles. A profile that does not reproduce on
    disjoint years is noise, whatever it does in-sample.
  * out-of-sample residual variance: fit the seasonal on half A, apply
    it to half B's prices, measure what is left. This is the criterion
    the forecast actually cares about, and it penalises both overfitting
    and underfitting.
  * disturbance sensitivity: refit with one known nuclear-outage episode
    excised and report how far each week bin moves. That is the user's
    mechanism, measured directly.

Both halves are DEMEANED before fitting so the comparison is about
seasonal SHAPE, not level. Level inheritance is a separate, already
measured problem (bias = 0.748 x train-minus-eval mean price).

VARIANTS
  WEEK53        production: P_hour + P_day + P_week[53], bin means, raw
  WEEK53_S5/S7/S9   same with circular smoothing, the treatment the
                weather inputs already get
  MONTH12       P_hour + P_day + P_month[12]
  FOURIER2/3    P_hour + P_day + annual harmonics (sin/cos), 4 or 6
                parameters instead of 53
  TEMP_BINS     P_hour + P_day + a component indexed by OUTSIDE
                TEMPERATURE decile rather than by calendar position

Run:  SPP_PRICE_WINDOW_START=2021-11-01 python studies/exp_seasonal_parameterisation.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
for p in (REPO, REPO / "studies", REPO / "custom_components" / "spot_price_predictor"):
    sys.path.insert(0, str(p))

from seasonal_decomposition import (circular_smooth, _hour_index,  # noqa: E402
                                    _weekday_index, _week_of_year_index)
from exp_extra_features import build_dataframe        # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

RESULTS = REPO / "studies" / "results"
FIT_FROM = pd.Timestamp("2023-01-01", tz="UTC")
HALF_A = (2023, 2025)
HALF_B = (2024, 2026)
# The longest nuclear episode inside the fit window, from
# exp_outage_response: 2025-02-28 .. 2025-05-03, 1540 h, mean deficit
# 1759 MW.
EXCISE = (pd.Timestamp("2025-02-28", tz="UTC"),
          pd.Timestamp("2025-05-04", tz="UTC"))


def _month_index(ts) -> np.ndarray:
    return pd.DatetimeIndex(ts).month.values - 1


def fit_annual(y: np.ndarray, ts, kind: str, temp: np.ndarray | None = None):
    """Sequential backfitting: P_hour, then P_day, then the annual term.

    Mirrors the shipped `fit_components` ordering exactly, so the only
    thing that varies across variants is how the ANNUAL component is
    parameterised.
    """
    resid = np.asarray(y, dtype=float).copy()
    ih = _hour_index(ts)
    p_hour = np.array([np.nanmean(resid[ih == k]) if (ih == k).any() else 0.0
                       for k in range(24)])
    resid = resid - p_hour[ih]

    iw = _weekday_index(ts)
    p_day = np.array([np.nanmean(resid[iw == k]) if (iw == k).any() else 0.0
                      for k in range(7)])
    resid = resid - p_day[iw]

    if kind.startswith("WEEK53"):
        idx = _week_of_year_index(ts)
        p = np.array([np.nanmean(resid[idx == k]) if (idx == k).any() else 0.0
                      for k in range(53)])
        width = {"WEEK53": 1, "WEEK53_S5": 5, "WEEK53_S7": 7,
                 "WEEK53_S9": 9}[kind]
        if width > 1:
            p = circular_smooth(p, width)
        annual = p[idx]
        npar = 53
    elif kind == "MONTH12":
        idx = _month_index(ts)
        p = np.array([np.nanmean(resid[idx == k]) if (idx == k).any() else 0.0
                      for k in range(12)])
        annual = p[idx]
        npar = 12
    elif kind.startswith("FOURIER"):
        k = int(kind[-1])
        doy = pd.DatetimeIndex(ts).dayofyear.values.astype(float)
        cols = [np.ones(len(doy))]
        for h in range(1, k + 1):
            cols.append(np.sin(2 * np.pi * h * doy / 365.25))
            cols.append(np.cos(2 * np.pi * h * doy / 365.25))
        X = np.column_stack(cols)
        ok = np.isfinite(resid)
        beta = np.linalg.lstsq(X[ok], resid[ok], rcond=None)[0]
        annual = X @ beta
        p = beta
        npar = 1 + 2 * k
    elif kind == "TEMP_BINS":
        if temp is None:
            raise ValueError("TEMP_BINS needs temperature")
        edges = np.nanpercentile(temp, np.linspace(0, 100, 11))
        edges[0] -= 1e-6
        idx = np.clip(np.digitize(temp, edges[1:-1]), 0, 9)
        p = np.array([np.nanmean(resid[idx == k]) if (idx == k).any() else 0.0
                      for k in range(10)])
        annual = p[idx]
        npar = 10
    else:
        raise ValueError(kind)

    return dict(p_hour=p_hour, p_day=p_day, annual_par=p, kind=kind,
                npar=npar + 31), annual


def apply_fit(comp, ts, temp=None) -> np.ndarray:
    """Project a fitted component set onto arbitrary timestamps."""
    kind = comp["kind"]
    out = comp["p_hour"][_hour_index(ts)] + comp["p_day"][_weekday_index(ts)]
    p = comp["annual_par"]
    if kind.startswith("WEEK53"):
        out = out + p[_week_of_year_index(ts)]
    elif kind == "MONTH12":
        out = out + p[_month_index(ts)]
    elif kind.startswith("FOURIER"):
        k = int(kind[-1])
        doy = pd.DatetimeIndex(ts).dayofyear.values.astype(float)
        cols = [np.ones(len(doy))]
        for h in range(1, k + 1):
            cols.append(np.sin(2 * np.pi * h * doy / 365.25))
            cols.append(np.cos(2 * np.pi * h * doy / 365.25))
        out = out + np.column_stack(cols) @ p
    elif kind == "TEMP_BINS":
        out = out + p[np.clip(np.digitize(temp, comp["temp_edges"][1:-1]),
                              0, 9)]
    return out


VARIANTS = ("WEEK53", "WEEK53_S5", "WEEK53_S7", "WEEK53_S9",
            "MONTH12", "FOURIER2", "FOURIER3", "TEMP_BINS")


def main() -> None:
    want = "2021-11-01"
    if os.environ.get("SPP_PRICE_WINDOW_START") != want:
        print(f"ERROR: set SPP_PRICE_WINDOW_START={want}.")
        raise SystemExit(2)

    df = build_dataframe()
    df = df[df.index >= FIT_FROM]
    idx = df.index
    ts = pd.DatetimeIndex(idx, tz="UTC").values
    fi = df["fi"].values
    temp = df["temp"].values
    yr = pd.DatetimeIndex(idx).year.values
    print(f"  fit window {idx[0].date()} .. {idx[-1].date()}  "
          f"({len(idx):,} rows)")

    # --- how thin IS a week bin? ---
    iw = _week_of_year_index(ts)
    per_bin_years = pd.Series(yr).groupby(iw).nunique()
    per_bin_hours = pd.Series(iw).value_counts().sort_index()
    print(f"\n  P_week[53] support: {per_bin_hours.min()}-"
          f"{per_bin_hours.max()} hours per bin, but only "
          f"{per_bin_years.min()}-{per_bin_years.max()} DISTINCT YEARS "
          f"(median {int(per_bin_years.median())})")
    im = _month_index(ts)
    pm_years = pd.Series(yr).groupby(im).nunique()
    pm_hours = pd.Series(im).value_counts().sort_index()
    print(f"  P_month[12] support: {pm_hours.min()}-{pm_hours.max()} hours "
          f"per bin, {pm_years.min()}-{pm_years.max()} distinct years")
    print(f"  -> monthly pools {pm_hours.median() / per_bin_hours.median():.1f}x "
          "the hours per bin")

    out: dict = {"week_bin_years_median": int(per_bin_years.median()),
                 "variants": {}}

    mA = np.isin(yr, HALF_A)
    mB = np.isin(yr, HALF_B)
    # Demean each half: this asks about SHAPE, not level.
    yA = fi[mA] - np.nanmean(fi[mA])
    yB = fi[mB] - np.nanmean(fi[mB])
    print(f"\n  half A {HALF_A} n={mA.sum():,}  "
          f"half B {HALF_B} n={mB.sum():,}")

    print("\n" + "=" * 86)
    print("A. DOES THE PROFILE REPLICATE ON DISJOINT YEARS?")
    print("=" * 86)
    print(f"\n  {'variant':12s} {'par':>4s} {'corr(A,B) profile':>18s} "
          f"{'OOS resid sd':>13s} {'in-sample sd':>13s} {'overfit gap':>12s}")
    for v in VARIANTS:
        cA, annA = fit_annual(yA, ts[mA], v, temp[mA])
        cB, annB = fit_annual(yB, ts[mB], v, temp[mB])
        if v == "TEMP_BINS":
            for c, m in ((cA, mA), (cB, mB)):
                e = np.nanpercentile(temp[m], np.linspace(0, 100, 11))
                e[0] -= 1e-6
                c["temp_edges"] = e
        # profile correlation on a common hourly grid (one full year)
        grid = pd.date_range("2025-01-01", "2025-12-31 23:00", freq="h",
                             tz="UTC")
        gts = pd.DatetimeIndex(grid, tz="UTC").values
        gtemp = pd.Series(temp, index=idx).reindex(grid).ffill().bfill().values
        sA = apply_fit(cA, gts, gtemp)
        sB = apply_fit(cB, gts, gtemp)
        rep = float(np.corrcoef(sA, sB)[0, 1])
        # out-of-sample: fit on A, apply to B
        predB = apply_fit(cA, ts[mB], temp[mB])
        oos = float(np.nanstd(yB - predB))
        ins = float(np.nanstd(yB - apply_fit(cB, ts[mB], temp[mB])))
        out["variants"][v] = {"npar": cA["npar"], "replication": rep,
                              "oos_resid_sd": oos, "insample_resid_sd": ins}
        print(f"  {v:12s} {cA['npar']:4d} {rep:+18.3f} {oos:13.2f} "
              f"{ins:13.2f} {oos - ins:+12.2f}")

    print("\n  (replication is corr of the two fitted hourly seasonal "
          "curves;\n   OOS resid sd is what the A-fit leaves on half B — "
          "lower is better)")

    print("\n" + "=" * 86)
    print("B. DISTURBANCE SENSITIVITY — excise one nuclear episode")
    print(f"   ({EXCISE[0].date()} .. {EXCISE[1].date()}, the longest in "
          "the window)")
    print("=" * 86)
    keep = ~((idx >= EXCISE[0]) & (idx < EXCISE[1]))
    y_all = fi - np.nanmean(fi)
    y_cut = fi[keep] - np.nanmean(fi[keep])
    print(f"\n  {'variant':12s} {'max bin shift':>14s} {'mean |shift|':>13s} "
          f"{'curve rmse':>11s}")
    grid = pd.date_range("2025-01-01", "2025-12-31 23:00", freq="h", tz="UTC")
    gts = pd.DatetimeIndex(grid, tz="UTC").values
    gtemp = pd.Series(temp, index=idx).reindex(grid).ffill().bfill().values
    for v in VARIANTS:
        c1, _ = fit_annual(y_all, ts, v, temp)
        c2, _ = fit_annual(y_cut, ts[keep], v, temp[keep])
        if v == "TEMP_BINS":
            for c, t in ((c1, temp), (c2, temp[keep])):
                e = np.nanpercentile(t, np.linspace(0, 100, 11))
                e[0] -= 1e-6
                c["temp_edges"] = e
        s1 = apply_fit(c1, gts, gtemp)
        s2 = apply_fit(c2, gts, gtemp)
        d = s1 - s2
        shift = np.abs(np.asarray(c1["annual_par"], dtype=float)
                       - np.asarray(c2["annual_par"], dtype=float))
        print(f"  {v:12s} {shift.max():14.2f} {shift.mean():13.2f} "
              f"{float(np.sqrt(np.mean(d ** 2))):11.2f}")
        out["variants"][v]["excise_max_bin_shift"] = float(shift.max())
        out["variants"][v]["excise_curve_rmse"] = float(
            np.sqrt(np.mean(d ** 2)))

    print("\n  (how far the fitted seasonality moves when ONE outage "
          "episode is removed;\n   a parameterisation that barely moves is "
          "robust to incidental disturbance)")

    RESULTS.mkdir(parents=True, exist_ok=True)
    f = RESULTS / "exp_seasonal_parameterisation.json"
    f.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"\n  -> {f.relative_to(REPO)}")


if __name__ == "__main__":
    main()
