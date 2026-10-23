"""Is the bias trend regime DRIFT, or a sample-coverage artifact?

The observation (user, 2026-10-23): in the expanding-window ladder the
bias is monotone and crosses zero at the shipped cutoff —

    2022-01 +17.48   2022-04 +17.11   2022-07 +15.86   2022-10  +8.22
    2023-01  -1.80   2023-04  -3.30   2023-07  -3.77   2024-01  -4.08
    2024-07  -6.52   2025-01 -10.23

A clean monotone trend is not what two unrelated mechanisms usually
produce, and it suggests the price-generating process is drifting:
capacity, consumption patterns, or the production/consumption
relationship the model cannot scale with.

THE CONFOUND IN THAT LADDER. Every variant shared one evaluation period
but had a DIFFERENT TRAINING SIZE (35,965 h down to 9,829 h). So two
effects are superimposed and cannot be separated:

  * early starts carry 2022's crisis level (FI mean 154.0 EUR/MWh vs
    40-58 later), inflating the additive climatology -> OVER-predict
  * late starts cannot fill 53 P_week bins from 6-24 months, leaving
    autumn/winter bins unobserved and therefore zero -> UNDER-predict

Superimposed, those produce exactly a monotone crossing.

THIS TEST removes the confound: FIXED-WIDTH sliding windows, so every
variant trains on the SAME number of hours and only RECENCY varies.

  * if bias still trends -> the process is genuinely drifting, and the
    model needs a scaling/level mechanism rather than a longer window
  * if bias flattens -> the ladder's trend was sample coverage plus the
    2022 regime, and there is no secular drift to chase

Run:  SPP_PRICE_WINDOW_START=2021-11-01 python studies/exp_regime_drift.py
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

import seasonal_decomposition as sd                     # noqa: E402
from holidays import build_holiday_set                  # noqa: E402
from exp_extra_features import build_dataframe, SEASONAL_ARTIFACT  # noqa: E402
from honest_horizon_study import sfit                   # noqa: E402
from lag_utils import lag_by_hours                      # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

RESULTS = REPO / "studies" / "results"
EVAL_START = pd.Timestamp("2025-07-01", tz="UTC")
HORIZON = 170
ORIGIN_HOUR = 6
WIDTH_DAYS = 730            # 24 months: enough to fill all 53 P_week bins
# Sliding window ENDS; each trains on the preceding WIDTH_DAYS.
SLIDE_ENDS = ["2023-01-01", "2023-07-01", "2024-01-01",
              "2024-07-01", "2025-01-01", "2025-07-01"]


def main() -> None:
    want = "2021-11-01"
    if os.environ.get("SPP_PRICE_WINDOW_START") != want:
        print(f"ERROR: set SPP_PRICE_WINDOW_START={want}, or the frame is "
              "pre-truncated at 2023-01 and the early windows are a lie.")
        raise SystemExit(2)

    df = build_dataframe()
    idx = df.index
    n = len(df)
    ts = pd.DatetimeIndex(idx, tz="UTC").values
    pos = {t: i for i, t in enumerate(idx)}
    print(f"  frame {idx[0].date()} .. {idx[-1].date()}  ({n:,} rows)")

    loc = pd.DatetimeIndex(idx).tz_convert("Europe/Helsinki")
    hol = build_holiday_set(2021, 2028)
    is_hol = np.array([1.0 if d.strftime("%Y-%m-%d") in hol else 0.0
                       for d in loc])
    is_wd = (loc.weekday < 5).astype(float) * (1.0 - is_hol)
    fi = df["fi"].values
    wr = df["sigmoid_wind_rho"].values
    se = df["solar_effective"].values

    rows: list[pd.DataFrame] = []
    info: dict[str, dict] = {}

    for end_s in SLIDE_ENDS:
        t1 = pd.Timestamp(end_s, tz="UTC")
        t0 = t1 - pd.Timedelta(days=WIDTH_DAYS)
        tr = np.asarray((idx >= t0) & (idx < t1))
        if tr.sum() < 10000:
            print(f"  {end_s}: only {tr.sum()} h, skipped")
            continue
        wk = len(set(pd.DatetimeIndex(idx[tr]).isocalendar().week))
        info[end_s] = {"train_hours": int(tr.sum()),
                       "train_from": str(t0.date()), "train_to": str(t1.date()),
                       "weeks_covered": int(wk),
                       "train_price_mean": float(np.nanmean(fi[tr]))}

        # L1 on the fixed window; L2 likewise. Frozen thereafter — the
        # point is to hold the TRAINING SET fixed while the eval period
        # recedes, so no monthly refit here.
        comp = sd.fit_components(fi[tr], ts[tr],
                                 depth=("P_hour", "P_day", "P_week"))
        seas = sd.compute_seasonal_part(ts, comp)
        Yfi = fi - seas
        lag = np.nan_to_num(lag_by_hours(Yfi, idx, 168))

        Yz, Zl = {}, {}
        for z in ("temp", "se1", "se3", "ee"):
            c = sd.fit_components(df[z].values[tr], ts[tr],
                                  depth=("P_hour", "P_day", "P_week"))
            Yz[z] = df[z].values - sd.compute_seasonal_part(ts, c)
        for z in ("se1", "se3", "ee"):
            Zl[z] = np.nan_to_num(lag_by_hours(Yz[z], idx, 168))

        pw = sd.fit_components(wr[tr], ts[tr], depth=("P_hour", "P_week"),
                               smooth={"P_week": 7})
        ps = sd.fit_components(se[tr], ts[tr], depth=("P_hour", "P_week"),
                               smooth={"P_week": 7})
        Yw = wr - sd.compute_seasonal_part(ts, pw)
        Ys = se - sd.compute_seasonal_part(ts, ps)

        X = np.column_stack([np.ones(n), lag, is_wd, Yw, Ys, Yz["temp"],
                             Zl["se1"], Zl["se3"], Zl["ee"], is_hol])
        ok = tr & np.isfinite(X).all(1) & np.isfinite(Yfi)
        coef = sfit(X[ok], Yfi[ok], 1.0, {3: 0.0, 4: 0.0})

        for o in pd.date_range(EVAL_START, idx[-1], freq="D", tz="UTC"):
            o = o.replace(hour=ORIGIN_HOUR)
            if o not in pos:
                continue
            i0 = pos[o]
            sl = np.arange(i0 + 1, i0 + 1 + HORIZON)
            if sl[-1] >= n:
                continue
            pr = np.maximum(seas[sl] + X[sl] @ coef, -5.0)
            if not np.isfinite(pr).all():
                continue
            rows.append(pd.DataFrame({
                "w": end_s, "err": pr - fi[sl], "act": fi[sl]}))

    r = pd.concat(rows, ignore_index=True)
    counts = r.groupby("w").size()
    r = r[r.w.isin(counts.index[counts == counts.max()])]

    print("\n" + "=" * 82)
    print(f"FIXED-WIDTH SLIDING WINDOW ({WIDTH_DAYS} d each) — size held, "
          "recency varies")
    print(f"eval 2025-07 onward, {int((r.w == SLIDE_ENDS[0]).sum()):,} "
          "scored hours per window")
    print("=" * 82)
    print(f"\n  {'train period':24s} {'hours':>7s} {'wks':>4s} "
          f"{'trainP':>7s} {'MAE':>7s} {'bias':>8s}")
    out = {}
    for w in SLIDE_ENDS:
        g = r[r.w == w]
        if g.empty or w not in info:
            continue
        i = info[w]
        rec = {**i, "mae": float(g.err.abs().mean()),
               "bias": float(g.err.mean())}
        out[w] = rec
        print(f"  {i['train_from']} .. {i['train_to']}  {i['train_hours']:7,d} "
              f"{i['weeks_covered']:4d} {i['train_price_mean']:7.1f} "
              f"{rec['mae']:7.2f} {rec['bias']:+8.2f}")

    b = np.array([out[w]["bias"] for w in out])
    if len(b) > 2:
        x = np.arange(len(b))
        slope = float(np.polyfit(x, b, 1)[0])
        print(f"\n  bias slope across windows: {slope:+.2f} EUR/MWh per step")
        print(f"  bias range: {b.min():+.2f} .. {b.max():+.2f} "
              f"(spread {b.max()-b.min():.2f})")
        print(f"\n  VERDICT: " + (
            "bias STILL trends with recency at fixed sample size — the\n"
            "           process is drifting, and a longer window cannot fix it."
            if abs(slope) > 1.0 else
            "bias does NOT trend once sample size is held fixed — the\n"
            "           expanding-ladder trend was coverage + the 2022 regime,\n"
            "           not secular drift."))

    RESULTS.mkdir(parents=True, exist_ok=True)
    f = RESULTS / "exp_regime_drift.json"
    f.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n  -> {f.relative_to(REPO)}")


if __name__ == "__main__":
    main()
