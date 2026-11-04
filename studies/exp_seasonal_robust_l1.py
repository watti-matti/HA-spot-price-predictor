"""Does a WEATHER-INDEPENDENT seasonal baseline forecast better?

THE PROPOSAL (user, 2026-11-04). The L1 annual cycle should hold only
structural calendar seasonality, so the live forecast carries the ENTIRE
weather-dependent impact. Today part of the weather effect is frozen into
the calendar bins, so the layers double-count. Two supporting changes:
a trimmed mean across years for the thin weekly bins, and — critically —
the removed weather history must be scaled to the wind and solar capacity
IN FORCE AT THAT TIME.

WHY THE CAPACITY ALIGNMENT IS NOT OPTIONAL. The shipped weather features
are capacity-blind: `_sigmoid_turbine_rho` is a 0-1 power-curve fraction
and `_solar_effective` is W/m², and `wind_capacity_mw`/`solar_capacity_mw`
appear nowhere in the inference closure. But installed capacity grew
+70.6 % (wind) and +194.6 % (solar) between 2023-H1 and 2026-H2, so the
same feature value means 1.71x the megawatts. Subtracting a capacity-blind
weather contribution from history is mis-scaled by up to that much at the
ends of the window, leaving a TRENDING residual that the per-year bins
re-absorb — reshaping the contamination instead of removing it.

WHAT IS BEING FIXED, measured in exp_seasonal_parameterisation.py:
the FI price annual curve replicates across disjoint year-halves at only
corr 0.544; excising one nuclear episode moves a week bin by up to
14.28 EUR/MWh; and the per-(bin, year) weather contribution has sd 17.66,
so a 4-year bin mean carries ~8.83 EUR/MWh of pure weather noise against
a P_week signal sd of 22.66 — about 39 %.

VARIANTS (neighbour L1s held exactly as shipped throughout, weather-
dependent seasonality included: there is no weather model for SE/EE and
the cross-border features consume their total level)

  PROD              shipped: P_week bin means, L1 on the raw price,
                    capacity-blind L2 features
  TRIM              P_week trimmed across years; L1 still on raw price
  WFREE             P_week means, L1 fitted on price - W where W is the
                    CAPACITY-AWARE weather contribution, backfitted
  TRIM_WFREE        the full proposal: trimmed bins on weather-free price
  TRIM_WFREE_CAPW   as above, and L2 also uses capacity-scaled weather
                    features (the end state the proposal implies)
  OUTAGE_W0         the fallback idea: nuclear-service-break hours given
                    weight zero in training, bins otherwise unchanged

BACKFITTING. L1 then L2 is currently a single pass. The weather-free
variants iterate, at most 3 times, stopping at max|dseas| < 0.1 EUR/MWh.
Two traps: `Y_fi_lag168` is DERIVED from seas and must be recomputed every
iteration, and "weather" means exactly the wind, solar and temperature
terms — not the neighbour price lags, not the calendar flags, not the AR
term. Arithmetic stays consistent because the final L2 is always refitted
on Y = price - seas, which still contains the weather variation, so
seas + X @ coef reconstructs the full price.

Run:  SPP_PRICE_WINDOW_START=2021-11-01 python studies/exp_seasonal_robust_l1.py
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
from seasonal_decomposition import (circular_smooth, _hour_index,  # noqa: E402
                                    _weekday_index,
                                    _week_of_year_index)
from holidays import build_holiday_set                  # noqa: E402
from exp_extra_features import (build_dataframe, SEASONAL_ARTIFACT)  # noqa: E402
from honest_horizon_study import sfit                   # noqa: E402
from lag_utils import lag_by_hours                      # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _load_bias_corrector():
    pkg = "spp_shim_l1"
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
EVAL_START = pd.Timestamp("2024-07-01", tz="UTC")
TRAIN_FROM = pd.Timestamp("2023-01-01", tz="UTC")
HORIZON = 170
ORIGIN_HOUR = 6
FLOOR = -5.0
NUC_CAP_MW = 4372.0
OUTAGE_MW = 1000.0          # deficit that counts as a service break
# The first run hit a 3-iteration cap on EVERY weather-free variant, so
# nothing had converged and the numbers were not quotable. Raised, with
# the achieved delta reported so non-convergence cannot pass silently.
MAX_BACKFIT = 10
BACKFIT_TOL = 0.1

# A FACTORIAL, so the gain can be attributed rather than just observed.
# The first run paired a capacity-aware W (removed from L1) with
# capacity-BLIND L2 features, which is internally inconsistent: L1 takes
# out one quantity and L2 can only put back another. Those variants
# collapsed (-56 %, replication -0.110) and were a test of the
# mismatch, not of the idea. Every weather-free variant now uses
# capacity-aware features on BOTH sides, and a capacity-only variant
# isolates how much of any gain is the feature rescaling alone.
VARIANTS = ("PROD", "CAPW", "TRIM", "TRIM_CAPW", "WFREE_CAPW",
            "TRIM_WFREE_CAPW", "OUTAGE_W0")
SPEC = {
    # agg, weather_free, capacity_aware_L2, drop_outages
    "PROD":            ("mean",    False, False, False),
    "CAPW":            ("mean",    False, True,  False),
    "TRIM":            ("trimmed", False, False, False),
    "TRIM_CAPW":       ("trimmed", False, True,  False),
    "WFREE_CAPW":      ("mean",    True,  True,  False),
    "TRIM_WFREE_CAPW": ("trimmed", True,  True,  False),
    "OUTAGE_W0":       ("mean",    False, False, True),
}


def trimmed_year_mean(vals: np.ndarray, years: np.ndarray) -> float:
    """Per-year means, then drop the extremes before averaging.

    n >= 4 -> drop the smallest and the largest.
    n == 3 -> drop the LARGEST only. Price disturbances are
              overwhelmingly upward (10x spikes), so a one-sided trim is
              right here; dropping both would leave one observation.
    n <= 2 -> plain mean.
    """
    ok = np.isfinite(vals)
    if not ok.any():
        return 0.0
    v, y = vals[ok], years[ok]
    per = np.array([np.nanmean(v[y == u]) for u in np.unique(y)])
    per = per[np.isfinite(per)]
    if per.size >= 4:
        per = np.sort(per)[1:-1]
    elif per.size == 3:
        per = np.sort(per)[:-1]
    return float(per.mean()) if per.size else float(np.nanmean(v))


def fit_l1(y: np.ndarray, ts, years: np.ndarray, agg: str = "mean",
           week_smooth: int = 1) -> dict:
    """Shipped sequential backfitting, with the P_week statistic swappable.

    P_hour then P_day then P_week, each on the previous residual — the
    same order as `sd.fit_components`, so the ONLY difference is how the
    weekly bin is estimated. P_hour and P_day keep plain means: 24 and 7
    bins over ~1400 h each have ample support and are not the problem.
    Output is the shipped schema, so `sd.compute_seasonal_part` applies it
    unchanged and the runtime needs no modification.
    """
    resid = np.asarray(y, dtype=float).copy()
    out: dict[str, list[float]] = {}

    ih = _hour_index(ts)
    p = np.zeros(24)
    for k in range(24):
        m = ih == k
        if m.any() and np.isfinite(resid[m]).any():
            p[k] = float(np.nanmean(resid[m]))
    resid = resid - p[ih]
    out["P_hour"] = p.tolist()

    iw = _weekday_index(ts)
    p = np.zeros(7)
    for k in range(7):
        m = iw == k
        if m.any() and np.isfinite(resid[m]).any():
            p[k] = float(np.nanmean(resid[m]))
    resid = resid - p[iw]
    out["P_day"] = p.tolist()

    ik = _week_of_year_index(ts)
    p = np.zeros(53)
    for k in range(53):
        m = ik == k
        if not m.any():
            continue
        if agg == "trimmed":
            p[k] = trimmed_year_mean(resid[m], years[m])
        elif np.isfinite(resid[m]).any():
            p[k] = float(np.nanmean(resid[m]))
    if week_smooth > 1:
        p = circular_smooth(p, week_smooth)
    out["P_week"] = p.tolist()
    return out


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
    years = pd.DatetimeIndex(idx).year.values
    pos = {t: i for i, t in enumerate(idx)}
    print(f"  frame {idx[0].date()} .. {idx[-1].date()}  ({n:,} rows)")

    fi = df["fi"].values
    utc_hour = pd.DatetimeIndex(idx).hour.values
    loc = pd.DatetimeIndex(idx).tz_convert("Europe/Helsinki")
    hol = build_holiday_set(2021, 2028)
    is_hol = np.array([1.0 if d.strftime("%Y-%m-%d") in hol else 0.0
                       for d in loc])
    is_wd = (loc.weekday < 5).astype(float) * (1.0 - is_hol)

    # ---- weather terms, blind and capacity-aware ------------------
    wr_blind = df["sigmoid_wind_rho"].values          # 0-1 power fraction
    se_blind = df["solar_effective"].values           # W/m^2
    wcap = df["wind_capacity_mw"].values / 1000.0     # GW
    scap = df["solar_capacity_mw"].values / 1000.0
    wr_cap = wr_blind * wcap                          # GW of potential
    se_cap = (se_blind / 1000.0) * scap               # GW of potential
    print(f"  wind capacity {np.nanmin(wcap):.2f} .. {np.nanmax(wcap):.2f} GW"
          f"   solar {np.nanmin(scap):.2f} .. {np.nanmax(scap):.2f} GW")

    # ---- nuclear service breaks, for OUTAGE_W0 --------------------
    nuc = pd.Series(df["nuclear_mw"].values * NUC_CAP_MW, index=idx)
    ref = nuc.rolling("90D", min_periods=200).max()
    deficit = (ref - nuc).clip(lower=0).values
    outage = deficit >= OUTAGE_MW
    print(f"  nuclear service-break hours (deficit >= {OUTAGE_MW:.0f} MW): "
          f"{outage.sum():,} ({100 * outage.mean():.1f} %)")

    def deseason_physics(v, tr):
        c = sd.fit_components(v[tr], ts[tr], depth=("P_hour", "P_week"),
                              smooth={"P_week": 7})
        return v - sd.compute_seasonal_part(ts, c)

    correctors = {v: PerHourBiasCorrector() for v in VARIANTS}
    pending: dict[str, list] = {v: [] for v in VARIANTS}
    rows: list[pd.DataFrame] = []
    bf_iters: dict[str, list[int]] = {v: [] for v in VARIANTS}
    bf_delta: dict[str, list[float]] = {v: [] for v in VARIANTS}
    replication: dict[str, float] = {}

    for m0 in pd.date_range(EVAL_START, idx[-1], freq="MS", tz="UTC"):
        m1 = m0 + pd.offsets.MonthBegin(1)
        base_tr = np.asarray((idx < m0) & (idx >= TRAIN_FROM))
        if base_tr.sum() < 8000:
            continue

        # neighbour + temp L1s: shipped treatment, identical for every
        # variant, so any difference is the FI parameterisation
        Yz, Zl = {}, {}
        for z in ("temp", "se1", "se3", "ee"):
            shipped = SEASONAL_ARTIFACT["components"][z]
            c = sd.fit_components(
                df[z].values[base_tr], ts[base_tr],
                depth=tuple(k for k in ("P_hour", "P_day", "P_week")
                            if k in shipped))
            Yz[z] = df[z].values - sd.compute_seasonal_part(ts, c)
        for z in ("se1", "se3", "ee"):
            Zl[z] = np.nan_to_num(lag_by_hours(Yz[z], idx, 168))

        Yw_blind = deseason_physics(wr_blind, base_tr)
        Ys_blind = deseason_physics(se_blind, base_tr)
        Yw_cap = deseason_physics(wr_cap, base_tr)
        Ys_cap = deseason_physics(se_cap, base_tr)

        for v in VARIANTS:
            agg, wfree, capw, drop_out = SPEC[v]
            tr = base_tr & (~outage) if drop_out else base_tr
            Yw = Yw_cap if capw else Yw_blind
            Ys = Ys_cap if capw else Ys_blind
            # W is ALWAYS capacity-aware: it is what gets removed from
            # history, and a blind W would be mis-scaled by up to 71 %.
            Yw_for_W, Ys_for_W = Yw_cap, Ys_cap

            # TRAIN ONLY. Fitting L1 on the whole frame leaks the
            # evaluation period into the seasonal estimate — the first
            # two runs of this script did exactly that and their numbers
            # are void. Every other study here uses `fi[tr]`.
            comp = fit_l1(fi[tr], ts[tr], years[tr], agg=agg)
            seas = sd.compute_seasonal_part(ts, comp)
            iters = 0
            last_delta = 0.0
            for it in range(MAX_BACKFIT if wfree else 0):
                Y = fi - seas
                lag = np.nan_to_num(lag_by_hours(Y, idx, 168))
                X = np.column_stack([np.ones(n), lag, is_wd, Yw, Ys,
                                     Yz["temp"], Zl["se1"], Zl["se3"],
                                     Zl["ee"], is_hol])
                ok = tr & np.isfinite(X).all(1) & np.isfinite(Y)
                cf = sfit(X[ok], Y[ok], 1.0, {3: 0.0, 4: 0.0})
                W = (cf[3] * Yw_for_W + cf[4] * Ys_for_W
                     + cf[5] * Yz["temp"])
                wf = fi - W
                comp = fit_l1(wf[tr], ts[tr], years[tr], agg=agg)
                seas_new = sd.compute_seasonal_part(ts, comp)
                delta = float(np.nanmax(np.abs(seas_new - seas)))
                seas = seas_new
                iters = it + 1
                last_delta = delta
                if delta < BACKFIT_TOL:
                    break
            bf_iters[v].append(iters)
            bf_delta[v].append(last_delta)

            Y = fi - seas
            lag = np.nan_to_num(lag_by_hours(Y, idx, 168))
            X = np.column_stack([np.ones(n), lag, is_wd, Yw, Ys,
                                 Yz["temp"], Zl["se1"], Zl["se3"],
                                 Zl["ee"], is_hol])
            ok = tr & np.isfinite(X).all(1) & np.isfinite(Y)
            coef = sfit(X[ok], Y[ok], 1.0, {3: 0.0, 4: 0.0})

            # Split-half replication of THIS variant's L1, computed ONCE
            # on the FULL window. The first run used `base_tr`, which at
            # the first refit (2024-07) leaves 2023 vs 2024 — one year a
            # side — so the figures were not comparable to the 0.544
            # baseline from exp_seasonal_parameterisation.
            if v not in replication:
                full = np.asarray(idx >= TRAIN_FROM)
                hA = full & np.isin(years, (2023, 2025))
                hB = full & np.isin(years, (2024, 2026))
                if hA.sum() > 4000 and hB.sum() > 4000:
                    src = (fi - W) if wfree else fi
                    cA = fit_l1(src[hA] - np.nanmean(src[hA]), ts[hA],
                                years[hA], agg=agg)
                    cB = fit_l1(src[hB] - np.nanmean(src[hB]), ts[hB],
                                years[hB], agg=agg)
                    g = pd.date_range("2025-01-01", "2025-12-31 23:00",
                                      freq="h", tz="UTC")
                    gts = pd.DatetimeIndex(g, tz="UTC").values
                    replication[v] = float(np.corrcoef(
                        sd.compute_seasonal_part(gts, cA),
                        sd.compute_seasonal_part(gts, cB))[0, 1])

            for o in pd.date_range(m0, m1 - pd.Timedelta(hours=1),
                                   freq="D", tz="UTC"):
                o = o.replace(hour=ORIGIN_HOUR)
                if o not in pos:
                    continue
                i0 = pos[o]
                sl = np.arange(i0 + 1, i0 + 1 + HORIZON)
                if sl[-1] >= n:
                    continue
                pr = _pf.apply_floor(seas[sl] + X[sl] @ coef, floor=FLOOR)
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
                    "act": fi[sl], "outage": outage[sl],
                    "lead_d": np.minimum(
                        (np.arange(1, len(sl) + 1) - 1) // 24 + 1, 8)}))

    r = pd.concat(rows, ignore_index=True)
    counts = r.groupby("v").size()
    r = r[r.v.isin(counts.index[counts == counts.max()])]
    r["err"] = r.pred - r.act
    r["err_raw"] = r.raw - r.act
    r["month"] = pd.DatetimeIndex(r.t).tz_convert(
        "Europe/Helsinki").strftime("%Y-%m")
    p90 = r[r.v == "PROD"].act.quantile(0.90)
    base = r[r.v == "PROD"].err.abs().mean()

    print("\n" + "=" * 96)
    print("WEATHER-INDEPENDENT SEASONAL BASELINE vs THE SHIPPED L1")
    print(f"eval {r.t.min():%Y-%m} .. {r.t.max():%Y-%m}   "
          f"{int((r.v == 'PROD').sum()):,} scored hours per variant")
    print("=" * 96)
    print(f"\n  {'variant':17s} {'MAE':>7s} {'bias':>8s} {'p90+':>8s} "
          f"{'RMSE':>7s} {'MAE raw':>8s} {'repl':>7s} {'bf it':>6s} "
          f"{'maxdlt':>8s} {'vs PROD':>9s}")
    out: dict = {}
    for v in VARIANTS:
        g = r[r.v == v]
        if g.empty:
            continue
        mae = g.err.abs().mean()
        mb = g.groupby("month").err.mean()
        rec = {"mae": float(mae), "bias": float(g.err.mean()),
               "rmse": float(np.sqrt((g.err ** 2).mean())),
               "p90_mae": float(g.err[g.act >= p90].abs().mean()),
               "mae_raw": float(g.err_raw.abs().mean()),
               "mean_abs_monthly_bias": float(mb.abs().mean()),
               "worst_monthly_bias": float(mb.abs().max()),
               "replication": replication.get(v),
               "backfit_iters": float(np.mean(bf_iters[v])),
               "backfit_delta": float(np.max(bf_delta[v]))
               if bf_delta[v] else 0.0,
               "vs_prod_pct": float(100 * (base - mae) / base)}
        out[v] = rec
        rp = rec["replication"]
        print(f"  {v:17s} {mae:7.2f} {rec['bias']:+8.2f} "
              f"{rec['p90_mae']:8.2f} {rec['rmse']:7.2f} "
              f"{rec['mae_raw']:8.2f} "
              f"{(f'{rp:+7.3f}' if rp is not None else '      -')} "
              f"{rec['backfit_iters']:6.1f} {rec['backfit_delta']:8.3f} "
              f"{rec['vs_prod_pct']:+8.2f}%")

    print("\n  level tracking (monthly bias) and nuclear-outage hours:")
    print(f"  {'variant':17s} {'mean |mth bias|':>16s} {'worst':>8s} "
          f"{'MAE|outage':>11s} {'MAE|normal':>11s}")
    for v in VARIANTS:
        g = r[r.v == v]
        if g.empty:
            continue
        mo = float(g.err[g.outage].abs().mean())
        mn = float(g.err[~g.outage].abs().mean())
        out[v]["mae_outage"] = mo
        out[v]["mae_normal"] = mn
        print(f"  {v:17s} {out[v]['mean_abs_monthly_bias']:16.2f} "
              f"{out[v]['worst_monthly_bias']:8.2f} {mo:11.2f} {mn:11.2f}")

    print("\n  by lead day (MAE) — does weather dependence cost at range?")
    print(f"  {'variant':17s}" + "".join(f"{f'D+{d}':>8s}"
                                         for d in range(1, 9)))
    for v in VARIANTS:
        g = r[r.v == v]
        if g.empty:
            continue
        s = g.groupby("lead_d").err.apply(lambda q: q.abs().mean())
        print(f"  {v:17s}" + "".join(f"{s.get(d, np.nan):8.2f}"
                                     for d in range(1, 9)))

    print("\n  Diebold-Mariano vs PROD, paired by origin, HAC(7):")
    w = r.pivot_table(index="key", columns="v", values="err")
    orig = w.index.values // 1000
    for v in VARIANTS:
        if v == "PROD" or v not in w:
            continue
        for loss, lbl in ((np.abs, "MAE"), (lambda e: e ** 2, "MSE")):
            dd = loss(w["PROD"].values) - loss(w[v].values)
            gg = pd.Series(dd, index=orig).groupby(level=0).mean().values
            m, t, T = hac_t(gg)
            print(f"    {v:17s} {lbl}: d {m:+9.3f}  t {t:+6.2f}  (T {T})")
            out.setdefault("dm", {})[f"{v}|{lbl}"] = {
                "d": float(m), "t": float(t), "origins": int(T)}
    print("    (|t| > 1.96 is the 5 % two-sided bar; d > 0 beats PROD)")

    RESULTS.mkdir(parents=True, exist_ok=True)
    f = RESULTS / "exp_seasonal_robust_l1.json"
    f.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"\n  -> {f.relative_to(REPO)}")


if __name__ == "__main__":
    main()
