"""asinh VST with a closed-form inverse-transform bias correction.

THE CLAIM UNDER TEST
--------------------
L1 is additive: `P_hour + P_day + P_week` are bin MEANS that get
SUBTRACTED, so the climatology encodes an absolute EUR/MWh level.
Measured consequence: bias = 0.748 * (train mean price - eval mean
price) - 2.46, R^2 0.877, and corr 1.0000 on the two windows not
contaminated by the 2022 crisis. The model inherits ~75-85 % of any
training-vs-operating level gap as bias. It cannot scale; it can only
shift.

An asinh VST should fix that at the source, because a level change in
transformed space maps back to a MULTIPLICATIVE scaling in EUR/MWh.
Supporting evidence: `ASINH_2022` cut the 2022-window penalty from
-30.6 % to -2.0 %, i.e. the transform is what let a wildly different
training level survive at all.

THE PROBLEM THE PREVIOUS TEST LEFT OPEN
---------------------------------------
`ASINH_2023` reached MAE 25.12 (+6.11 %) but with bias -7.70 against
production's -1.81. That is Jensen's inequality: sinh is convex for
x > 0, so inverting the MEAN prediction is not the mean of the inverse.
Shipping that raw trades 1.6 EUR/MWh of MAE for 5.9 of bias, which is a
bad trade for a consumer-facing forecast.

THE CORRECTION, IN CLOSED FORM
------------------------------
With residuals approximately normal in transformed space, X ~ N(mu, s^2),
and sinh(x) = (e^x - e^-x) / 2:

    E[e^X]  = exp(mu + s^2/2)
    E[e^-X] = exp(-mu + s^2/2)
    E[sinh X] = (exp(mu + s^2/2) - exp(-mu + s^2/2)) / 2
              = exp(s^2/2) * sinh(mu)

So the unbiased back-transform is **sinh(prediction) * exp(s^2/2)**,
where s^2 is the variance of the transformed-space residuals, estimated
on TRAIN only. No simulation, no tuning constant.

Variants, so the correction's own contribution is visible
--------------------------------------------------------
  BASE              production replay, no VST, no corrector
  BASE_CORR         + the shipped PerHourBiasCorrector, replayed
  ASINH_NAIVE       VST, naive inverse (sinh only) — exhibits Jensen
  ASINH_CORRECTED   VST + exp(s^2/2) — the claim
  ASINH_CORR_BIAS   VST + exp(s^2/2) + the bias corrector
  ASINH_2022        VST + exp(s^2/2), trained from 2022-01, to show the
                    transform's regime robustness directly

Protocol: origin 06:00 UTC daily, 170 h horizon, L1 and L2 refit monthly
on data strictly before the scored month, nine shipped features, sign
constraints, identical scored rows, softplus floor applied AFTER the
inverse transform, bias correction applied after that.

Run:  SPP_PRICE_WINDOW_START=2021-11-01 \
      python studies/exp_asinh_vst_corrected.py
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
import price_floor as _pf                               # noqa: E402

# hourly_calibration uses package-relative imports, so it must be loaded
# as a package member; importing the real package would pull in Home
# Assistant. Same synthetic-package trick as
# tests/test_harness_production_parity.py.
import importlib.util as _ilu                           # noqa: E402
import types as _types                                  # noqa: E402
_SPP = REPO / "custom_components" / "spot_price_predictor"
_pkg = _types.ModuleType("spp_vst")
_pkg.__path__ = [str(_SPP)]
sys.modules["spp_vst"] = _pkg
for _m in ("seasonal_decomposition", "price_floor", "bias_corrector",
           "dtaci", "hourly_calibration"):
    _sp = _ilu.spec_from_file_location(f"spp_vst.{_m}", _SPP / f"{_m}.py")
    _mod = _ilu.module_from_spec(_sp)
    sys.modules[f"spp_vst.{_m}"] = _mod
    _sp.loader.exec_module(_mod)
PerHourBiasCorrector = sys.modules["spp_vst.hourly_calibration"].PerHourBiasCorrector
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
FLOOR = -5.0

VARIANTS = ("BASE", "BASE_CORR", "ASINH_NAIVE", "ASINH_CORRECTED",
            "ASINH_CORR_BIAS", "ASINH_2022")
TRAIN_FROM = {v: "2023-01-01" for v in VARIANTS}
TRAIN_FROM["ASINH_2022"] = "2022-01-01"


def main() -> None:
    want = "2021-11-01"
    if os.environ.get("SPP_PRICE_WINDOW_START") != want:
        print(f"ERROR: set SPP_PRICE_WINDOW_START={want}, or the frame is "
              "pre-truncated at 2023-01 and ASINH_2022 is a lie.")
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
    utc_hour = pd.DatetimeIndex(idx).hour.values

    rows: list[pd.DataFrame] = []
    # One corrector per variant that uses one; the shipped class, shipped
    # defaults (halflife 3 d, adaptive CMA->EMA init).
    correctors = {v: PerHourBiasCorrector() for v in
                  ("BASE_CORR", "ASINH_CORR_BIAS")}
    sigma_log: list[float] = []

    for m0 in pd.date_range(EVAL_START, idx[-1], freq="MS", tz="UTC"):
        m1 = m0 + pd.offsets.MonthBegin(1)
        for v in VARIANTS:
            t0 = pd.Timestamp(TRAIN_FROM[v], tz="UTC")
            tr = np.asarray((idx < m0) & (idx >= t0))
            if tr.sum() < 8000:
                continue
            use_vst = v.startswith("ASINH")

            if use_vst:
                med = float(np.nanmedian(fi[tr]))
                mad = float(np.nanmedian(np.abs(fi[tr] - med))) or 1.0
                target = np.arcsinh((fi - med) / mad)
            else:
                med = mad = None
                target = fi

            comp = sd.fit_components(
                target[tr], ts[tr],
                depth=tuple(k for k in ("P_hour", "P_day", "P_week")
                            if k in SEASONAL_ARTIFACT["components"]["fi"]))
            seas = sd.compute_seasonal_part(ts, comp)
            Y = target - seas
            lag = np.nan_to_num(lag_by_hours(Y, idx, 168))

            Yz, Zl = {}, {}
            for z in ("temp", "se1", "se3", "ee"):
                shipped = SEASONAL_ARTIFACT["components"][z]
                c = sd.fit_components(
                    df[z].values[tr], ts[tr],
                    depth=tuple(k for k in ("P_hour", "P_day", "P_week")
                                if k in shipped))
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
            ok = tr & np.isfinite(X).all(1) & np.isfinite(Y)
            coef = sfit(X[ok], Y[ok], 1.0, {3: 0.0, 4: 0.0})

            # Transformed-space residual variance, TRAIN ONLY. This is
            # the s^2 in exp(s^2/2); using eval residuals would leak.
            resid = Y[ok] - X[ok] @ coef
            s2 = float(np.var(resid))
            if v == "ASINH_CORRECTED":
                sigma_log.append(s2)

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
                if use_vst:
                    h = np.sinh(raw)
                    if v != "ASINH_NAIVE":
                        # E[sinh X] = exp(s^2/2) * sinh(mu) for X ~ N
                        h = h * np.exp(s2 / 2.0)
                    pr = h * mad + med
                else:
                    pr = raw
                pr = _pf.apply_floor(pr, floor=FLOOR)
                if not np.isfinite(pr).all():
                    continue

                if v in correctors:
                    cr = correctors[v]
                    pr = np.array([cr.correct(p, int(hh))
                                   for p, hh in zip(pr, utc_hour[sl])])
                    for p, hh, a in zip(pr, utc_hour[sl], fi[sl]):
                        if np.isfinite(a):
                            cr.update(float(p), float(a), int(hh))

                rows.append(pd.DataFrame({
                    "v": v, "err": pr - fi[sl], "act": fi[sl],
                    # unique per (origin, lead) so variants can be PAIRED;
                    # key // 1000 recovers the origin for the DM test
                    "key": i0 * 1000 + np.arange(1, HORIZON + 1),
                    "lead_d": np.minimum(
                        (np.arange(1, HORIZON + 1) - 1) // 24 + 1, 8),
                    "month": pd.DatetimeIndex(idx[sl]).tz_convert(
                        "Europe/Helsinki").strftime("%Y-%m")}))

    r = pd.concat(rows, ignore_index=True)
    counts = r.groupby("v").size()
    r = r[r.v.isin(counts.index[counts == counts.max()])]
    base = r[r.v == "BASE"].err.abs().mean()
    p90 = r[r.v == "BASE"].act.quantile(0.90)

    print(f"\n  mean transformed-space residual variance s^2 = "
          f"{np.mean(sigma_log):.4f}  -> correction factor "
          f"exp(s^2/2) = {np.exp(np.mean(sigma_log)/2):.4f}")

    print("\n" + "=" * 84)
    print("asinh VST WITH CLOSED-FORM INVERSE-TRANSFORM CORRECTION")
    print(f"eval {r.month.min()} .. {r.month.max()}   "
          f"{int((r.v == 'BASE').sum()):,} scored hours per variant")
    print("=" * 84)
    print(f"\n  {'variant':18s} {'MAE':>7s} {'bias':>8s} {'|bias|':>7s} "
          f"{'p90+':>8s} {'RMSE':>7s} {'vs BASE':>9s}")
    out = {}
    for v in VARIANTS:
        g = r[r.v == v]
        if g.empty:
            continue
        mae = g.err.abs().mean()
        rec = {"mae": float(mae), "bias": float(g.err.mean()),
               "rmse": float(np.sqrt((g.err ** 2).mean())),
               "p90_mae": float(g.err[g.act >= p90].abs().mean()),
               "vs_base_pct": float(100 * (base - mae) / base)}
        out[v] = rec
        print(f"  {v:18s} {mae:7.2f} {rec['bias']:+8.2f} "
              f"{abs(rec['bias']):7.2f} {rec['p90_mae']:8.2f} "
              f"{rec['rmse']:7.2f} {rec['vs_base_pct']:+8.2f}%")

    print(f"\n  by lead day (MAE):")
    print(f"  {'variant':18s}" + "".join(f"{f'D+{d}':>8s}"
                                         for d in range(1, 9)))
    for v in VARIANTS:
        g = r[r.v == v]
        if g.empty:
            continue
        s = g.groupby("lead_d").err.apply(lambda q: q.abs().mean())
        print(f"  {v:18s}" + "".join(f"{s.get(d, np.nan):8.2f}"
                                     for d in range(1, 9)))

    print(f"\n  monthly |bias| (level tracking — the claim):")
    print(f"  {'variant':18s} {'mean |mth bias|':>16s} {'worst month':>13s}")
    for v in VARIANTS:
        g = r[r.v == v]
        if g.empty:
            continue
        mb = g.groupby("month").err.mean()
        out[v]["mean_abs_monthly_bias"] = float(mb.abs().mean())
        out[v]["worst_monthly_bias"] = float(mb.abs().max())
        print(f"  {v:18s} {mb.abs().mean():16.2f} {mb.abs().max():13.2f}")

    # ---- is any of this distinguishable from noise? ----------------
    # Hourly price errors autocorrelate 0.920 at lag 1 and the 170 h
    # forecasts from consecutive daily origins OVERLAP by 7 days, so an
    # iid test over 79,220 rows would declare every difference
    # significant. Diebold-Mariano on the loss differential, collapsed
    # to ONE observation per origin day (the horizon mean), with a
    # Bartlett HAC kernel at 7 lags to cover the overlap.
    w = r.pivot_table(index="key", columns="v", values="err")
    orig = (w.index.values // 1000)

    def dm(a, b, loss, lag=7):
        d = loss(w[a].values) - loss(w[b].values)
        g = pd.Series(d, index=orig).groupby(level=0).mean().values
        g = g[np.isfinite(g)]
        m, T = float(g.mean()), len(g)
        c = g - m
        s = float(c @ c / T)
        for l in range(1, lag + 1):
            s += 2.0 * (1.0 - l / (lag + 1.0)) * float(c[l:] @ c[:-l] / T)
        return m, m / np.sqrt(max(s, 1e-12) / T), T

    PAIRS = [("BASE", "BASE_CORR"), ("BASE", "ASINH_CORRECTED"),
             ("ASINH_NAIVE", "ASINH_CORRECTED"),
             ("BASE_CORR", "ASINH_CORR_BIAS")]
    print("\n  Diebold-Mariano, paired by origin, HAC(7)  "
          "[d > 0 means the SECOND variant wins]")
    print(f"  {'pair':40s} {'d MAE':>8s} {'t':>7s} {'d MSE':>10s} {'t':>7s}")
    out["dm"] = {}
    for a, b in PAIRS:
        if a not in w or b not in w:
            continue
        m1, t1, T = dm(a, b, np.abs)
        m2, t2, _ = dm(a, b, lambda e: e ** 2)
        out["dm"][f"{a}_vs_{b}"] = {"d_mae": m1, "t_mae": float(t1),
                                    "d_mse": m2, "t_mse": float(t2),
                                    "origins": int(T)}
        print(f"  {a + ' -> ' + b:40s} {m1:+8.3f} {t1:+7.2f} "
              f"{m2:+10.1f} {t2:+7.2f}")
    print(f"  (T = {T} origin days; |t| > 1.96 is the 5% two-sided bar)")

    print("\n  monthly bias, the two production-fair variants:")
    mb_a = r[r.v == "BASE_CORR"].groupby("month").err.mean()
    mb_b = r[r.v == "ASINH_CORR_BIAS"].groupby("month").err.mean()
    print(f"  {'month':9s} {'BASE_CORR':>11s} {'ASINH_CORR_BIAS':>17s}"
          f" {'|b| better?':>13s}")
    wins = 0
    for mth in mb_a.index:
        better = abs(mb_b[mth]) < abs(mb_a[mth])
        wins += int(better)
        print(f"  {mth:9s} {mb_a[mth]:+11.2f} {mb_b[mth]:+17.2f} "
              f"{('asinh' if better else 'base'):>13s}")
    print(f"  asinh has the smaller |monthly bias| in {wins}/{len(mb_a)} "
          "months")
    out["monthly_bias_wins_asinh"] = int(wins)
    out["monthly_bias_months"] = int(len(mb_a))

    RESULTS.mkdir(parents=True, exist_ok=True)
    f = RESULTS / "exp_asinh_vst_corrected.json"
    f.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n  -> {f.relative_to(REPO)}")


if __name__ == "__main__":
    main()
