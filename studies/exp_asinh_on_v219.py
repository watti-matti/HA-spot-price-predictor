"""Does the asinh VST buy tail accuracy that v2.19.0 did not?

WHY RE-OPEN THIS. The VST was measured in 2026-10 and shelved: its
level-inheritance claim failed (mean |monthly bias| 10.50 against 10.19)
and Diebold-Mariano on MAE reached only t +1.81. But it had one merit —
TAIL NARROWING: p90+ MAE 63.64 against 67.90 on the raw path, RMSE 37.61
against 39.72.

v2.19.0 (weather-independent L1 + capacity-aware wind/solar) then
improved almost everything EXCEPT the tail: p90+ 61.89 -> 61.96 flat,
and the >200 EUR/MWh band got WORSE (-1.24 % on predicted price,
-2.49 % on actual). So the two changes are complementary rather than
competing, and the old numbers cannot be reused: the weather-free L1
changes the residual distribution the transform operates on, which moves
the median/MAD standardisation and the exp(s^2/2) factor alike.

THE TRANSFORM, applied in target space only. The modelling target
becomes `asinh((price - med)/mad)` with med/MAD from TRAIN ONLY
(Uniejewski/Weron/Ziel 2018; asinh rather than log because FI summer
prices reach zero and go negative). L1 and L2 both work on that target;
the FEATURES stay in physical units. Inversion is Jensen-corrected:
`E[sinh X] = exp(s^2/2) * sinh(mu)` for `X ~ N(mu, s^2)`, with s^2 the
transformed-space residual variance on TRAIN. That closed form was
Monte-Carlo verified to 0.13 % before first use.

VARIANTS, all carrying the v2.19.0 configuration (weather-free L1 by
L1<->L2 backfitting, capacity-aware physics features):

  V219          the shipped baseline, level-space target
  V219_ASINH    asinh target, Jensen-corrected inverse
  V219_ASINH_NAIVE   asinh target, plain sinh inverse — included to
                re-confirm on THIS baseline that the correction is
                mandatory. If it does not show a large negative bias the
                Jensen diagnosis was wrong.

The question is narrow and the metrics follow it: p90+ and p95+ MAE, and
MAE in the high PREDICTED-price bands. Headline MAE is reported but is
not what this is for. Raw L1+L2 is shown beside the corrected series,
and the bias-corrector queue is causal (pairs flush only once their hour
has elapsed, freshest 24 h only).

Run:  SPP_PRICE_WINDOW_START=2021-11-01 python studies/exp_asinh_on_v219.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
for p in (REPO, REPO / "studies", REPO / "custom_components" / "spot_price_predictor"):
    sys.path.insert(0, str(p))

import seasonal_decomposition as sd                     # noqa: E402
import price_floor as _pf                               # noqa: E402
from holidays import build_holiday_set                  # noqa: E402
from exp_extra_features import (build_dataframe, SEASONAL_ARTIFACT)  # noqa: E402
from honest_horizon_study import sfit                   # noqa: E402
from lag_utils import lag_by_hours                      # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _load_bias_corrector():
    pkg = "spp_shim_vst2"
    if pkg not in sys.modules:
        m = types.ModuleType(pkg)
        m.__path__ = [str(REPO / "custom_components" / "spot_price_predictor")]
        sys.modules[pkg] = m
    name = f"{pkg}.hourly_calibration"
    spec = importlib.util.spec_from_file_location(
        name, REPO / "custom_components" / "spot_price_predictor"
        / "hourly_calibration.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod.PerHourBiasCorrector


PerHourBiasCorrector = _load_bias_corrector()

RESULTS = REPO / "studies" / "results"
# Overridable, so the same script serves both eval windows. The
# p90+/p95+ split has to reproduce on a second window before the
# transform is worth a fingerprint reset.
EVAL_START = pd.Timestamp(
    os.environ.get("SPP_VST_EVAL_START", "2025-01-01"), tz="UTC")
TRAIN_FROM = pd.Timestamp("2023-01-01", tz="UTC")
HORIZON = 170
ORIGIN_HOUR = 6
FLOOR = -5.0
LAG = 168
STC = 1000.0
MAX_BACKFIT = 10
BACKFIT_TOL = 0.1
VARIANTS = ("V219", "V219_ASINH", "V219_ASINH_NAIVE")


def hac_t(d: np.ndarray, lag: int = 7) -> tuple[float, float, int]:
    d = d[np.isfinite(d)]
    m, T = float(d.mean()), len(d)
    c = d - m
    s = float(c @ c / T)
    for l in range(1, lag + 1):
        s += 2.0 * (1.0 - l / (lag + 1.0)) * float(c[l:] @ c[:-l] / T)
    return m, m / np.sqrt(max(s, 1e-12) / T), T


def main() -> None:
    want = "2021-11-01"
    if os.environ.get("SPP_PRICE_WINDOW_START") != want:
        print(f"ERROR: set SPP_PRICE_WINDOW_START={want}.")
        raise SystemExit(2)

    df = build_dataframe()
    idx = df.index
    n = len(df)
    ts = pd.DatetimeIndex(idx, tz="UTC").values
    pos = {t: i for i, t in enumerate(idx)}
    print(f"  frame {idx[0].date()} .. {idx[-1].date()}  ({n:,} rows)")

    fi = df["fi"].values
    utc_hour = pd.DatetimeIndex(idx).hour.values
    loc = pd.DatetimeIndex(idx).tz_convert("Europe/Helsinki")
    hol = build_holiday_set(2021, 2028)
    is_hol = np.array([1.0 if d.strftime("%Y-%m-%d") in hol else 0.0
                       for d in loc])
    is_wd = (loc.weekday < 5).astype(float) * (1.0 - is_hol)

    # v2.19.0 physics: capacity-scaled, GW of potential generation
    wr = df["sigmoid_wind_rho"].values * (df["wind_capacity_mw"].values
                                          / 1000.0)
    se = ((df["solar_effective"].values / STC)
          * (df["solar_capacity_mw"].values / 1000.0))
    fi_depth = tuple(k for k in ("P_hour", "P_day", "P_week")
                     if k in SEASONAL_ARTIFACT["components"]["fi"])

    correctors = {v: PerHourBiasCorrector() for v in VARIANTS}
    pending: dict[str, list] = {v: [] for v in VARIANTS}
    rows: list[pd.DataFrame] = []
    s2_log: list[float] = []
    bf_log: list[int] = []

    for m0 in pd.date_range(EVAL_START, idx[-1], freq="MS", tz="UTC"):
        m1 = m0 + pd.offsets.MonthBegin(1)
        tr = np.asarray((idx < m0) & (idx >= TRAIN_FROM))
        if tr.sum() < 8000:
            continue

        # Non-FI L1s: shipped treatment, identical across variants.
        Yz, Zl = {}, {}
        for z in ("temp", "se1", "se3", "ee"):
            shipped = SEASONAL_ARTIFACT["components"][z]
            c = sd.fit_components(
                df[z].values[tr], ts[tr],
                depth=tuple(k for k in ("P_hour", "P_day", "P_week")
                            if k in shipped))
            Yz[z] = df[z].values - sd.compute_seasonal_part(ts, c)
        for z in ("se1", "se3", "ee"):
            Zl[z] = np.nan_to_num(lag_by_hours(Yz[z], idx, LAG))
        for name, series in (("w", wr), ("s", se)):
            c = sd.fit_components(series[tr], ts[tr],
                                  depth=("P_hour", "P_week"),
                                  smooth={"P_week": 7})
            if name == "w":
                Yw = series - sd.compute_seasonal_part(ts, c)
            else:
                Ys = series - sd.compute_seasonal_part(ts, c)

        for v in VARIANTS:
            use_vst = v.startswith("V219_ASINH")
            if use_vst:
                med = float(np.nanmedian(fi[tr]))
                mad = float(np.nanmedian(np.abs(fi[tr] - med))) or 1.0
                target = np.arcsinh((fi - med) / mad)
            else:
                med = mad = None
                target = fi

            # v2.19.0 weather-free L1, by L1<->L2 backfitting, in
            # whatever space the target lives in.
            def fit_t(y):
                m = tr & np.isfinite(y)
                return sd.fit_components(y[m], ts[m], depth=fi_depth)

            comp = fit_t(target)
            seas = sd.compute_seasonal_part(ts, comp)
            iters, delta = 0, 0.0
            for it in range(MAX_BACKFIT):
                Y = target - seas
                lag = np.nan_to_num(lag_by_hours(Y, idx, LAG))
                X = np.column_stack([np.ones(n), lag, is_wd, Yw, Ys,
                                     Yz["temp"], Zl["se1"], Zl["se3"],
                                     Zl["ee"], is_hol])
                ok = tr & np.isfinite(X).all(1) & np.isfinite(Y)
                cf = sfit(X[ok], Y[ok], 1.0, {3: 0.0, 4: 0.0})
                W = cf[3] * Yw + cf[4] * Ys + cf[5] * Yz["temp"]
                comp = fit_t(target - W)
                seas_new = sd.compute_seasonal_part(ts, comp)
                delta = float(np.nanmax(np.abs(seas_new - seas)))
                seas = seas_new
                iters = it + 1
                # The tolerance is in target units; in asinh space the
                # whole target has sd ~1, so scale it by mad.
                tol = BACKFIT_TOL / (mad if use_vst else 1.0)
                if delta < tol:
                    break
            if v == "V219":
                bf_log.append(iters)

            Y = target - seas
            lag = np.nan_to_num(lag_by_hours(Y, idx, LAG))
            X = np.column_stack([np.ones(n), lag, is_wd, Yw, Ys,
                                 Yz["temp"], Zl["se1"], Zl["se3"],
                                 Zl["ee"], is_hol])
            ok = tr & np.isfinite(X).all(1) & np.isfinite(Y)
            coef = sfit(X[ok], Y[ok], 1.0, {3: 0.0, 4: 0.0})
            # Transformed-space residual variance, TRAIN ONLY. Using
            # eval residuals here would leak.
            s2 = float(np.var(Y[ok] - X[ok] @ coef))
            if v == "V219_ASINH":
                s2_log.append(s2)

            for o in pd.date_range(m0, m1 - pd.Timedelta(hours=1),
                                   freq="D", tz="UTC"):
                o = o.replace(hour=ORIGIN_HOUR)
                if o not in pos:
                    continue
                i0 = pos[o]
                sl = np.arange(i0 + 1, i0 + 1 + HORIZON)
                if sl[-1] >= n:
                    continue
                raw_t = seas[sl] + X[sl] @ coef
                if use_vst:
                    h = np.sinh(raw_t)
                    if v != "V219_ASINH_NAIVE":
                        h = h * np.exp(s2 / 2.0)
                    pr = h * mad + med
                else:
                    pr = raw_t
                pr = _pf.apply_floor(pr, floor=FLOOR)
                if not np.isfinite(pr).all():
                    continue

                cr = correctors[v]
                keep = []
                for tt, q, hh, a in pending[v]:
                    if tt <= o:
                        cr.update(float(q), float(a), int(hh))
                    else:
                        keep.append((tt, q, hh, a))
                pending[v] = keep
                corrected = np.array([cr.correct(q, int(hh))
                                      for q, hh in zip(pr, utc_hour[sl])])
                for tt, q, hh, a in zip(idx[sl][:24], corrected[:24],
                                        utc_hour[sl][:24], fi[sl][:24]):
                    if np.isfinite(a):
                        pending[v].append((tt, float(q), int(hh), float(a)))
                rows.append(pd.DataFrame({
                    "v": v, "key": i0 * 1000 + np.arange(1, len(sl) + 1),
                    "t": idx[sl], "raw": pr, "pred": corrected,
                    "act": fi[sl],
                    "lead_d": np.minimum(
                        (np.arange(1, len(sl) + 1) - 1) // 24 + 1, 8)}))

    r = pd.concat(rows, ignore_index=True)
    counts = r.groupby("v").size()
    r = r[r.v.isin(counts.index[counts == counts.max()])]
    r["err"] = r.pred - r.act
    r["err_raw"] = r.raw - r.act
    r["month"] = pd.DatetimeIndex(r.t).tz_convert(
        "Europe/Helsinki").strftime("%Y-%m")
    base_sel = r[r.v == "V219"]
    p90 = base_sel.act.quantile(0.90)
    p95 = base_sel.act.quantile(0.95)
    base = base_sel.err.abs().mean()

    s2m = float(np.mean(s2_log)) if s2_log else float("nan")
    print(f"\n  mean transformed-space residual variance s^2 = {s2m:.4f}"
          f"  ->  correction factor exp(s^2/2) = {np.exp(s2m / 2):.4f}")
    print(f"  v2.19.0 backfitting: {np.mean(bf_log):.1f} iterations mean")

    print("\n" + "=" * 94)
    print("asinh VST ON THE v2.19.0 BASELINE")
    print(f"eval {r.t.min():%Y-%m} .. {r.t.max():%Y-%m}   "
          f"{int((r.v == 'V219').sum()):,} scored hours per variant")
    print("=" * 94)
    print(f"\n  {'variant':19s} {'MAE':>7s} {'bias':>8s} {'p90+':>8s} "
          f"{'p95+':>8s} {'RMSE':>7s} {'MAEraw':>8s} {'p90+raw':>9s} "
          f"{'vs V219':>9s}")
    out: dict = {"s2_mean": s2m, "jensen_factor": float(np.exp(s2m / 2)),
                 "eval_start": str(EVAL_START.date())}
    for v in VARIANTS:
        g = r[r.v == v]
        if g.empty:
            continue
        mae = g.err.abs().mean()
        mb = g.groupby("month").err.mean()
        rec = {"mae": float(mae), "bias": float(g.err.mean()),
               "rmse": float(np.sqrt((g.err ** 2).mean())),
               "p90_mae": float(g.err[g.act >= p90].abs().mean()),
               "p95_mae": float(g.err[g.act >= p95].abs().mean()),
               "mae_raw": float(g.err_raw.abs().mean()),
               "p90_mae_raw": float(g.err_raw[g.act >= p90].abs().mean()),
               "mean_abs_monthly_bias": float(mb.abs().mean()),
               "vs_base_pct": float(100 * (base - mae) / base)}
        out[v] = rec
        print(f"  {v:19s} {mae:7.2f} {rec['bias']:+8.2f} "
              f"{rec['p90_mae']:8.2f} {rec['p95_mae']:8.2f} "
              f"{rec['rmse']:7.2f} {rec['mae_raw']:8.2f} "
              f"{rec['p90_mae_raw']:9.2f} {rec['vs_base_pct']:+8.2f}%")

    print("\n  BY PREDICTED PRICE BAND (MAE) — where the tail question "
          "lives:")
    EDGES = [-1e9, 0.0, 20.0, 50.0, 100.0, 200.0, 1e9]
    NAMES = ["< 0", "0-20", "20-50", "50-100", "100-200", "> 200"]
    ref = base_sel.set_index("key")["pred"]
    bmap = dict(zip(ref.index, pd.cut(ref, EDGES, labels=NAMES)))
    r["band"] = r.key.map(bmap)
    print(f"  {'band':10s} {'hours':>7s} "
          + "".join(f"{v:>20s}" for v in VARIANTS))
    out["by_pred_band"] = {}
    for nm in NAMES:
        g = r[r.band == nm]
        if g.empty or (g.v == "V219").sum() < 100:
            continue
        maes = {v: float(g[g.v == v].err.abs().mean()) for v in VARIANTS}
        out["by_pred_band"][nm] = maes
        print(f"  {nm:10s} {int((g.v == 'V219').sum()):7,d} "
              + "".join(f"{maes[v]:20.2f}" for v in VARIANTS))

    print("\n  by lead day (MAE):")
    print(f"  {'variant':19s}" + "".join(f"{f'D+{d}':>8s}"
                                         for d in range(1, 9)))
    for v in VARIANTS:
        g = r[r.v == v]
        if g.empty:
            continue
        s = g.groupby("lead_d").err.apply(lambda q: q.abs().mean())
        print(f"  {v:19s}" + "".join(f"{s.get(d, np.nan):8.2f}"
                                     for d in range(1, 9)))

    print("\n  Diebold-Mariano vs V219, paired by origin, HAC(7):")
    w = r.pivot_table(index="key", columns="v", values="err")
    orig = w.index.values // 1000
    for v in VARIANTS:
        if v == "V219" or v not in w:
            continue
        for loss, lbl in ((np.abs, "MAE"), (lambda e: e ** 2, "MSE")):
            dd = loss(w["V219"].values) - loss(w[v].values)
            gg = pd.Series(dd, index=orig).groupby(level=0).mean().values
            m, t, T = hac_t(gg)
            print(f"    {v:19s} {lbl}: d {m:+9.3f}  t {t:+6.2f}  (T {T})")
            out.setdefault("dm", {})[f"{v}|{lbl}"] = {
                "d": float(m), "t": float(t), "origins": int(T)}
    print("    (|t| > 1.96 is the 5 % two-sided bar; d > 0 beats V219)")

    RESULTS.mkdir(parents=True, exist_ok=True)
    f = RESULTS / (f"exp_asinh_on_v219_"
                   f"{EVAL_START:%Y%m}.json")
    f.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"\n  -> {f.relative_to(REPO)}")


if __name__ == "__main__":
    main()
