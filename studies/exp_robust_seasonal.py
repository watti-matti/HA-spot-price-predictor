"""Can a robust or multiplicative L1 make the 2022 data usable?

The question this answers
------------------------
Training from 2022-01 costs **30.6 % MAE** with bias **+17.48** against
−1.80 for the 2023-01 cutoff. The conclusion drawn from that was "do not
use 2022". But the bias SIGN identifies the mechanism, and the mechanism
is fixable:

`seasonal_decomposition.fit_components` estimates every component as a
BIN MEAN and subtracts it (`p_hour[k] = residual[mask].mean()`, then
`residual - p_hour[h]`). So the 2022 gas-crisis prices do two things:

  1. the MEAN is not robust — crisis hours drag each bin's level up
  2. the form is ADDITIVE — a regime shift contaminates the level
     rather than scaling out of it

Both are properties of the estimator, not of the data. So "2022 is
unusable" may really be "our seasonal estimator cannot survive a regime
shift", which is a different and more serious finding: it means the
model is fragile to ANY future regime change, not just this past one.

That matters because the 2022 window holds **35,965 training hours
against 27,281** (+32 %) plus genuine regime diversity, which is exactly
what a model whose MSE is 85 % imperfect correlation needs.

Variants (L1 estimator x training start)
----------------------------------------
  MEAN_2023     production equivalent: bin means, train from 2023-01
  MEAN_2022     the failing case, -30.6 %
  MEDIAN_2022   bin MEDIANS — resists the crisis outliers
  MEDIAN_2023   medians without 2022, to separate robustness from window
  ASINH_2022    fit L1 in asinh space, invert on output — multiplicative
                in levels, so a regime SCALES instead of shifting
  ASINH_2023    same without 2022

Everything else is held fixed: origin 06:00 UTC daily, 170 h horizon,
L2 refit monthly on data strictly before the scored month, the nine
shipped features, the same sign constraints, identical scored rows.

Needs SPP_PRICE_WINDOW_START=2021-11-01, or the frame is pre-truncated
at 2023-01 and every 2022 variant silently trains on 2023+ data.

Run:  SPP_PRICE_WINDOW_START=2021-11-01 python studies/exp_robust_seasonal.py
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
from seasonal_decomposition import (circular_smooth, _hour_index,  # noqa: E402
                                    _weekday_index,
                                    _week_of_year_index)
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

VARIANTS = {
    "MEAN_2023":   ("mean",   "2023-01-01"),
    "MEAN_2022":   ("mean",   "2022-01-01"),
    "MEDIAN_2022": ("median", "2022-01-01"),
    "MEDIAN_2023": ("median", "2023-01-01"),
    "ASINH_2022":  ("asinh",  "2022-01-01"),
    "ASINH_2023":  ("asinh",  "2023-01-01"),
}


def fit_components_agg(x, timestamps, depth=("P_hour", "P_day", "P_week"),
                       smooth=None, agg="mean"):
    """`sd.fit_components` with the bin statistic swapped.

    Faithful to the shipped sequential backfitting — P_hour, then P_day
    on its residual, then P_week on that — so the only difference is
    mean vs median per bin.
    """
    depth_set, smooth = set(depth), (smooth or {})
    out: dict[str, list[float]] = {}
    stat = np.nanmean if agg == "mean" else np.nanmedian
    residual = np.asarray(x, dtype=float).copy()

    for key, idx_fn, size in (("P_hour", _hour_index, 24),
                              ("P_day", _weekday_index, 7),
                              ("P_week", _week_of_year_index, 53)):
        if key not in depth_set:
            continue
        i = idx_fn(timestamps)
        p = np.zeros(size, dtype=float)
        for k in range(size):
            m = i == k
            if m.any() and np.isfinite(residual[m]).any():
                p[k] = float(stat(residual[m]))
        if smooth.get(key, 1) > 1:
            p = circular_smooth(p, int(smooth[key]))
        residual = residual - p[i]
        out[key] = p.tolist()
    return out


def main() -> None:
    want = "2021-11-01"
    if os.environ.get("SPP_PRICE_WINDOW_START") != want:
        print(f"ERROR: set SPP_PRICE_WINDOW_START={want}, or the frame is "
              "pre-truncated at 2023-01 and the 2022 variants are a lie.")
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

    # asinh with median/MAD standardisation (Uniejewski/Weron/Ziel 2018);
    # chosen over log because FI summer prices reach zero and negative.
    def fwd(v, med, mad):
        return np.arcsinh((v - med) / mad)

    def inv(v, med, mad):
        return np.sinh(v) * mad + med

    rows: list[pd.DataFrame] = []
    thours: dict[str, list[int]] = {k: [] for k in VARIANTS}

    for name, (agg, start) in VARIANTS.items():
        t0 = pd.Timestamp(start, tz="UTC")
        for m0 in pd.date_range(EVAL_START, idx[-1], freq="MS", tz="UTC"):
            m1 = m0 + pd.offsets.MonthBegin(1)
            tr = np.asarray((idx < m0) & (idx >= t0))
            if tr.sum() < 3000:
                continue
            thours[name].append(int(tr.sum()))

            if agg == "asinh":
                med = float(np.nanmedian(fi[tr]))
                mad = float(np.nanmedian(np.abs(fi[tr] - med))) or 1.0
                target = fwd(fi, med, mad)
            else:
                med = mad = None
                target = fi

            comp = fit_components_agg(
                target[tr], ts[tr],
                depth=("P_hour", "P_day", "P_week"),
                agg=("median" if agg == "median" else "mean"))
            seas = sd.compute_seasonal_part(ts, comp)
            Y = target - seas
            lag = np.nan_to_num(lag_by_hours(Y, idx, 168))

            Yz, Zl = {}, {}
            for z in ("temp", "se1", "se3", "ee"):
                c = fit_components_agg(
                    df[z].values[tr], ts[tr],
                    depth=("P_hour", "P_day", "P_week"),
                    agg=("median" if agg == "median" else "mean"))
                Yz[z] = df[z].values - sd.compute_seasonal_part(ts, c)
            for z in ("se1", "se3", "ee"):
                Zl[z] = np.nan_to_num(lag_by_hours(Yz[z], idx, 168))

            pw = fit_components_agg(wr[tr], ts[tr], depth=("P_hour", "P_week"),
                                    smooth={"P_week": 7}, agg="mean")
            ps = fit_components_agg(se[tr], ts[tr], depth=("P_hour", "P_week"),
                                    smooth={"P_week": 7}, agg="mean")
            Yw = wr - sd.compute_seasonal_part(ts, pw)
            Ys = se - sd.compute_seasonal_part(ts, ps)

            X = np.column_stack([np.ones(n), lag, is_wd, Yw, Ys, Yz["temp"],
                                 Zl["se1"], Zl["se3"], Zl["ee"], is_hol])
            ok = tr & np.isfinite(X).all(1) & np.isfinite(Y)
            coef = sfit(X[ok], Y[ok], 1.0, {3: 0.0, 4: 0.0})

            for o in pd.date_range(m0, m1 - pd.Timedelta(hours=1), freq="D",
                                   tz="UTC"):
                o = o.replace(hour=ORIGIN_HOUR)
                if o not in pos:
                    continue
                i0 = pos[o]
                sl = np.arange(i0 + 1, i0 + 1 + HORIZON)
                if sl[-1] >= n:
                    continue
                raw = seas[sl] + X[sl] @ coef
                pr = inv(raw, med, mad) if agg == "asinh" else raw
                pr = np.maximum(pr, -5.0)
                if not np.isfinite(pr).all():
                    continue
                rows.append(pd.DataFrame({
                    "v": name, "err": pr - fi[sl], "act": fi[sl],
                    "month": pd.DatetimeIndex(idx[sl]).tz_convert(
                        "Europe/Helsinki").strftime("%Y-%m")}))

    r = pd.concat(rows, ignore_index=True)
    counts = r.groupby("v").size()
    r = r[r.v.isin(counts.index[counts == counts.max()])]
    p90 = r[r.v == "MEAN_2023"].act.quantile(0.90)
    ref = r[r.v == "MEAN_2023"].err.abs().mean()

    print("\n" + "=" * 80)
    print("ROBUST / MULTIPLICATIVE L1 — can 2022 be used?")
    print(f"eval {r.month.min()} .. {r.month.max()}   "
          f"{int((r.v == 'MEAN_2023').sum()):,} scored hours per variant")
    print("=" * 80)
    print(f"\n  {'variant':13s} {'train h':>9s} {'MAE':>7s} {'bias':>8s} "
          f"{'p90+':>8s} {'vs MEAN_2023':>13s}")
    out = {}
    for k in VARIANTS:
        g = r[r.v == k]
        if g.empty:
            continue
        mae = g.err.abs().mean()
        rec = {"mae": float(mae), "bias": float(g.err.mean()),
               "p90_mae": float(g.err[g.act >= p90].abs().mean()),
               "mean_train_hours": int(np.mean(thours[k])) if thours[k] else 0,
               "vs_ref_pct": float(100 * (ref - mae) / ref)}
        out[k] = rec
        print(f"  {k:13s} {rec['mean_train_hours']:9,d} {mae:7.2f} "
              f"{rec['bias']:+8.2f} {rec['p90_mae']:8.2f} "
              f"{rec['vs_ref_pct']:+12.2f}%")

    print("\n  readings:")
    if "MEDIAN_2022" in out and "MEAN_2022" in out:
        d = out["MEAN_2022"]["mae"] - out["MEDIAN_2022"]["mae"]
        print(f"    median vs mean, both from 2022: {d:+.2f} MAE "
              f"({'robustness recovers it' if d > 1 else 'robustness alone is not enough'})")
    if "ASINH_2022" in out and "MEAN_2022" in out:
        d = out["MEAN_2022"]["mae"] - out["ASINH_2022"]["mae"]
        print(f"    asinh vs mean, both from 2022:  {d:+.2f} MAE "
              f"({'the additive form was the problem' if d > 1 else 'form alone is not enough'})")
    best = min(out.items(), key=lambda kv: kv[1]["mae"])
    print(f"    best overall: {best[0]} at MAE {best[1]['mae']:.2f} "
          f"({best[1]['vs_ref_pct']:+.2f}%)")

    RESULTS.mkdir(parents=True, exist_ok=True)
    f = RESULTS / "exp_robust_seasonal.json"
    f.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n  -> {f.relative_to(REPO)}")


if __name__ == "__main__":
    main()
