"""Does the auction's own capacity constraint improve the forecast?

THE SOURCE. Since 2024-10-29 the Nordic day-ahead market clears against
the flow-based domain, not per-border NTC, and the Nordic RCC publishes
it pre-gate on the JAO tool because the market needs it. `min_FI` is
Finland's net-position floor — its maximum simultaneous import across
all borders — and it is the right scalar for a single-zone price model,
because flow-based binds on net positions and CNECs rather than on
borders. See `src/jao_flowbased.py`, which also records the four
capacity sources measured and rejected before this one.

Verified: on 2026-11-02 `fb_atc_se3_fi_mw` (Fenno-Skan) reads 1200 MW
through 05:00 UTC and 400 MW from 06:00, `fb_fi_max_import_mw` drops
4095 -> 3294, realised import pinned at 390-400 MW for fourteen hours,
and the FI price went 88 -> 365 EUR/MWh on that hour.

THE WINDOW PROBLEM, which dictates the variants. There is no flow-based
domain before 2024-11-01, so the capacity column cannot exist for the
2023-01..2024-10 part of the shipped L2 training window. Imputing a
nominal value there would invent capacity history. Instead:

  * L1 (the seasonal decomposition) is fitted on the FULL price history
    as production does — it needs no capacity series.
  * L2 is fitted on the FLOW-BASED ERA ONLY, for the baseline too, so
    the comparison isolates the feature and not the window.

  BASE_FULL        L2 on 2023-01+, i.e. production-equivalent. Included
                   to price the cost of the shorter window separately.
  BASE_FB          L2 on 2024-11+ only. The fair baseline.
  FBCAP_PERSIST    BASE_FB + capacity, ORIGIN-ANCHORED: every horizon
                   hour carries the last value observable at the origin.
                   Strictly admissible — the final D+1 domain publishes
                   around 10:00 CET, after the 06:00 UTC origin — and
                   enough for a sustained deration, which is the usual
                   case (Fenno-Skan held 400 MW for weeks).
  FBCAP_DAYAHEAD   BASE_FB + the target hour's own published capacity.
                   Admissible only if the domain really precedes the
                   origin, so it is the optimistic bound.

SIGN CONSTRAINT. More import capacity cannot raise the price, so the
coefficient is bounded <= 0. `sfit` records why: this exact kind of term
once fitted +1.397 unconstrained while proxying the time trend.

Raw L1+L2 is reported beside the corrected series, because a recursive
bias corrector removes offsets without explaining dynamics and must not
be what carries a result. The corrector queue is causal: pairs flush
only once their hour has elapsed, freshest 24 h only.

Run:  SPP_PRICE_WINDOW_START=2021-11-01 python studies/exp_flowbased_capacity_feature.py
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
from exp_extra_features import (build_dataframe, SEASONAL_ARTIFACT,  # noqa: E402
                                OUTPUT_DIR)
from honest_horizon_study import sfit                   # noqa: E402
from lag_utils import lag_by_hours                      # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _load_bias_corrector():
    pkg = "spp_shim_fb"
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
FB_PARQUET = OUTPUT_DIR / "fi_flowbased.parquet"
CAP_COL = "fb_fi_max_import_mw"
EVAL_START = pd.Timestamp("2025-07-01", tz="UTC")
TRAIN_FULL = pd.Timestamp("2023-01-01", tz="UTC")
TRAIN_FB = pd.Timestamp("2024-11-01", tz="UTC")
HORIZON = 170
ORIGIN_HOUR = 6
FLOOR = -5.0
VARIANTS = ("BASE_FULL", "BASE_FB", "FBDERATE", "FBDERATE_X_WIND")
DERATE_REF = "90D"   # rolling reference for "normal" capacity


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

    if not FB_PARQUET.exists():
        print(f"""
  NO FLOW-BASED DATA. {FB_PARQUET.name} is absent.

  It is keyless — no token needed:

      python -m src.data_store update --years 5

  (or back-fill just this source from src.jao_flowbased). History runs
  from 2024-11-01, the flow-based go-live.""")
        raise SystemExit(3)

    df = build_dataframe()
    idx = df.index
    n = len(df)
    ts = pd.DatetimeIndex(idx, tz="UTC").values
    pos = {t: i for i, t in enumerate(idx)}
    print(f"  frame {idx[0].date()} .. {idx[-1].date()}  ({n:,} rows)")

    fb = pd.read_parquet(FB_PARQUET)
    if CAP_COL not in fb.columns:
        print(f"  ERROR: {FB_PARQUET.name} lacks {CAP_COL}; has "
              f"{list(fb.columns)}")
        raise SystemExit(3)
    cap = fb[CAP_COL].reindex(idx) / 1000.0        # GW
    covered = np.isfinite(cap.values)
    print(f"  {CAP_COL}: {100 * covered.mean():.1f} % of frame hours, "
          f"from {fb.index.min():%Y-%m-%d}; mean "
          f"{np.nanmean(cap.values):.2f} GW, p05 "
          f"{np.nanpercentile(cap.values[covered], 5):.2f} GW, "
          f"p95 {np.nanpercentile(cap.values[covered], 95):.2f} GW")
    # RAW CAPACITY CANNOT BE THE FEATURE. Measured: corr(capacity,
    # price) is +0.123 and SURVIVES deseasonalising (+0.163), because FI
    # max import steps from ~2.7 GW (2025) to ~4.1 GW (2026) when Aurora
    # Line commissions while 2026 prices are higher for unrelated
    # domestic reasons. The raw level proxies the time trend, which is
    # what `sfit`'s sign bound exists to stop -- in the first run it
    # pinned the coefficient at 0 in 17/17 refits.
    #
    # So the feature is DERATION against a rolling reference maximum,
    # the device already used for the nuclear fleet: zero in normal
    # operation, positive when capacity is withdrawn, and immune to a
    # commissioning step after one window.
    ref = cap.rolling(DERATE_REF, min_periods=200).max()
    der = (ref - cap).clip(lower=0)
    der_mu = float(np.nanmean(der.values))
    capc = np.nan_to_num(der.values - der_mu)
    fin = np.isfinite(der.values)
    print(f"  deration vs {DERATE_REF} rolling max: mean {der_mu:.3f} GW, "
          f"p95 {np.nanpercentile(der.values[fin], 95):.2f} GW")
    cap_mu = der_mu

    loc = pd.DatetimeIndex(idx).tz_convert("Europe/Helsinki")
    hol = build_holiday_set(2021, 2028)
    is_hol = np.array([1.0 if d.strftime("%Y-%m-%d") in hol else 0.0
                       for d in loc])
    is_wd = (loc.weekday < 5).astype(float) * (1.0 - is_hol)
    fi = df["fi"].values
    se3 = df["se3"].values
    wr = df["sigmoid_wind_rho"].values
    sev = df["solar_effective"].values
    utc_hour = pd.DatetimeIndex(idx).hour.values
    cong = ((fi - se3) > 20.0).astype(float)

    correctors = {v: PerHourBiasCorrector() for v in VARIANTS}
    pending: dict[str, list] = {v: [] for v in VARIANTS}
    rows: list[pd.DataFrame] = []
    coef_cap: list[float] = []
    coef_inter: list[float] = []
    train_h: dict[str, list[int]] = {v: [] for v in VARIANTS}

    for m0 in pd.date_range(EVAL_START, idx[-1], freq="MS", tz="UTC"):
        m1 = m0 + pd.offsets.MonthBegin(1)
        tr_full = np.asarray((idx < m0) & (idx >= TRAIN_FULL))
        tr_fb = np.asarray((idx < m0) & (idx >= TRAIN_FB))
        if tr_fb.sum() < 3000:
            continue

        # L1 on the full history, as production does; it needs no
        # capacity series, so the window problem does not reach it.
        comp = sd.fit_components(
            fi[tr_full], ts[tr_full],
            depth=tuple(k for k in ("P_hour", "P_day", "P_week")
                        if k in SEASONAL_ARTIFACT["components"]["fi"]))
        seas = sd.compute_seasonal_part(ts, comp)
        Y = fi - seas
        lag = np.nan_to_num(lag_by_hours(Y, idx, 168))

        Yz, Zl = {}, {}
        for z in ("temp", "se1", "se3", "ee"):
            shipped = SEASONAL_ARTIFACT["components"][z]
            c = sd.fit_components(
                df[z].values[tr_full], ts[tr_full],
                depth=tuple(k for k in ("P_hour", "P_day", "P_week")
                            if k in shipped))
            Yz[z] = df[z].values - sd.compute_seasonal_part(ts, c)
        for z in ("se1", "se3", "ee"):
            Zl[z] = np.nan_to_num(lag_by_hours(Yz[z], idx, 168))

        pw = sd.fit_components(wr[tr_full], ts[tr_full],
                               depth=("P_hour", "P_week"),
                               smooth={"P_week": 7})
        ps = sd.fit_components(sev[tr_full], ts[tr_full],
                               depth=("P_hour", "P_week"),
                               smooth={"P_week": 7})
        Yw = wr - sd.compute_seasonal_part(ts, pw)
        Ys = sev - sd.compute_seasonal_part(ts, ps)

        X9 = np.column_stack([np.ones(n), lag, is_wd, Yw, Ys, Yz["temp"],
                              Zl["se1"], Zl["se3"], Zl["ee"], is_hol])
        # Deration alone, and deration INTERACTED WITH WIND SCARCITY.
        # Unconditionally deration associates with LOW prices
        # (corr -0.101), because TSOs schedule maintenance into cheap
        # periods -- endogenous, and the reason a linear term is
        # hopeless. Losing import capacity bites when domestic supply is
        # already short, so the interaction is where the physics lives.
        X10 = np.column_stack([X9, np.nan_to_num(capc)])
        X11 = np.column_stack([X9, np.nan_to_num(capc * (-Yw))])

        ok_full = tr_full & np.isfinite(X9).all(1) & np.isfinite(Y)
        ok_fb = tr_fb & np.isfinite(X9).all(1) & np.isfinite(Y) & covered
        if ok_fb.sum() < 3000:
            continue
        coef_full = sfit(X9[ok_full], Y[ok_full], 1.0, {3: 0.0, 4: 0.0})
        coef_fb = sfit(X9[ok_fb], Y[ok_fb], 1.0, {3: 0.0, 4: 0.0})
        # more import capacity cannot raise the price
        # deration RAISES the price, so both are floored at >= 0
        coef_cap10 = sfit(X10[ok_fb], Y[ok_fb], 1.0, {3: 0.0, 4: 0.0},
                          {10: 0.0})
        coef_cap11 = sfit(X11[ok_fb], Y[ok_fb], 1.0, {3: 0.0, 4: 0.0},
                          {10: 0.0})
        coef_cap.append(float(coef_cap10[10]))
        coef_inter.append(float(coef_cap11[10]))
        train_h["BASE_FULL"].append(int(ok_full.sum()))
        for v in ("BASE_FB", "FBDERATE", "FBDERATE_X_WIND"):
            train_h[v].append(int(ok_fb.sum()))

        for o in pd.date_range(m0, m1 - pd.Timedelta(hours=1), freq="D",
                               tz="UTC"):
            o = o.replace(hour=ORIGIN_HOUR)
            if o not in pos:
                continue
            i0 = pos[o]
            sl = np.arange(i0 + 1, i0 + 1 + HORIZON)
            if sl[-1] >= n:
                continue
            # the last capacity value observable AT the origin
            if not np.isfinite(capc[i0]):
                continue
            # Origin-anchored: the deration observable AT the origin,
            # carried across the horizon. The D+1 domain publishes
            # ~10:00 CET, after the 06:00 UTC origin, and derations are
            # sustained (Fenno-Skan held 400 MW for weeks), so this is
            # both strictly admissible and informative.
            f_persist = np.full(len(sl), capc[i0])

            out_rows, bad = {}, False
            for v in VARIANTS:
                if v == "BASE_FULL":
                    pr = seas[sl] + X9[sl] @ coef_full
                elif v == "BASE_FB":
                    pr = seas[sl] + X9[sl] @ coef_fb
                elif v == "FBDERATE":
                    pr = (seas[sl]
                          + np.column_stack([X9[sl], f_persist])
                          @ coef_cap10)
                else:
                    pr = (seas[sl]
                          + np.column_stack([X9[sl], f_persist * (-Yw[sl])])
                          @ coef_cap11)
                pr = _pf.apply_floor(pr, floor=FLOOR)
                if not np.isfinite(pr).all():
                    bad = True
                    break
                out_rows[v] = pr
            if bad:
                continue

            for v in VARIANTS:
                cr = correctors[v]
                keep = []
                for tt, q, hh, a in pending[v]:
                    if tt <= o:
                        cr.update(float(q), float(a), int(hh))
                    else:
                        keep.append((tt, q, hh, a))
                pending[v] = keep
                raw = out_rows[v]
                corrected = np.array([cr.correct(q, int(hh))
                                      for q, hh in zip(raw, utc_hour[sl])])
                for tt, q, hh, a in zip(idx[sl][:24], corrected[:24],
                                        utc_hour[sl][:24], fi[sl][:24]):
                    if np.isfinite(a):
                        pending[v].append((tt, float(q), int(hh), float(a)))
                rows.append(pd.DataFrame({
                    "v": v, "key": i0 * 1000 + np.arange(1, len(sl) + 1),
                    "t": idx[sl], "raw": raw, "pred": corrected,
                    "act": fi[sl], "cong": cong[sl],
                    "cap": der.values[sl],
                    "lead_d": np.minimum(
                        (np.arange(1, len(sl) + 1) - 1) // 24 + 1, 8)}))

    r = pd.concat(rows, ignore_index=True)
    counts = r.groupby("v").size()
    r = r[r.v.isin(counts.index[counts == counts.max()])]
    r["err"] = r.pred - r.act
    r["err_raw"] = r.raw - r.act
    p90 = r[r.v == "BASE_FB"].act.quantile(0.90)
    base = r[r.v == "BASE_FB"].err.abs().mean()

    print("\n" + "=" * 94)
    print("FLOW-BASED CAPACITY AS AN L2 FEATURE")
    print(f"eval {r.t.min():%Y-%m} .. {r.t.max():%Y-%m}   "
          f"{int((r.v == 'BASE_FB').sum()):,} scored hours per variant")
    print("=" * 94)
    print(f"\n  {'variant':16s} {'train h':>8s} {'MAE':>7s} {'bias':>8s} "
          f"{'p90+':>8s} {'RMSE':>7s} {'MAE raw':>8s} {'MAE|cong':>9s} "
          f"{'vs BASE_FB':>11s}")
    out: dict = {"cap_mean_gw": cap_mu, "cap_col": CAP_COL}
    for v in VARIANTS:
        g = r[r.v == v]
        if g.empty:
            continue
        mae = g.err.abs().mean()
        rec = {"mae": float(mae), "bias": float(g.err.mean()),
               "rmse": float(np.sqrt((g.err ** 2).mean())),
               "p90_mae": float(g.err[g.act >= p90].abs().mean()),
               "mae_raw": float(g.err_raw.abs().mean()),
               "mae_congested": float(g.err[g.cong == 1].abs().mean()),
               "bias_congested": float(g.err[g.cong == 1].mean()),
               "train_hours": int(np.mean(train_h[v])) if train_h[v] else 0,
               "vs_base_fb_pct": float(100 * (base - mae) / base)}
        out[v] = rec
        print(f"  {v:16s} {rec['train_hours']:8,d} {mae:7.2f} "
              f"{rec['bias']:+8.2f} {rec['p90_mae']:8.2f} {rec['rmse']:7.2f} "
              f"{rec['mae_raw']:8.2f} {rec['mae_congested']:9.2f} "
              f"{rec['vs_base_fb_pct']:+10.2f}%")

    print("\n  congested hours only (the channel this targets):")
    for v in VARIANTS:
        if v in out:
            print(f"    {v:16s} bias {out[v]['bias_congested']:+8.2f}   "
                  f"MAE {out[v]['mae_congested']:7.2f}")

    for nm, arr, unit in (("deration", coef_cap, "EUR/MWh per GW"),
                          ("interaction", coef_inter,
                           "EUR/MWh per GW-windunit")):
        cs = np.array(arr)
        if not len(cs):
            continue
        print(f"\n  fitted {nm} coefficient ({unit}, bounded >= 0):")
        print(f"    mean {cs.mean():+.3f}   sd {cs.std():.3f}   "
              f"min {cs.min():+.3f}   max {cs.max():+.3f}   "
              f"at the bound in {int((cs <= 1e-9).sum())}/{len(cs)} refits")
        out[f"coef_{nm}"] = {
            "mean": float(cs.mean()), "sd": float(cs.std()),
            "at_bound": int((cs <= 1e-9).sum()), "refits": int(len(cs))}

    print("\n  MAE by deration quintile (is the gain where capacity is "
          "scarce?):")
    g0 = r[r.v == "BASE_FB"]
    edges = np.nanpercentile(g0.cap.dropna(), [0, 20, 40, 60, 80, 100])
    edges[0] -= 1e-6
    lab = [f"{edges[i]:.1f}-{edges[i+1]:.1f}" for i in range(5)]
    for v in ("BASE_FB", "FBDERATE", "FBDERATE_X_WIND"):
        g = r[r.v == v]
        if g.empty:
            continue
        b = pd.cut(g.cap, edges, labels=lab)
        s = g.groupby(b, observed=True).err.apply(lambda q: q.abs().mean())
        print(f"    {v:16s}" + "".join(f"{s.get(k, np.nan):10.2f}"
                                       for k in lab))
    print(f"    {'capacity GW':16s}" + "".join(f"{k:>10s}" for k in lab))

    print("\n  by lead day (MAE):")
    print(f"  {'variant':16s}" + "".join(f"{f'D+{d}':>8s}"
                                         for d in range(1, 9)))
    for v in VARIANTS:
        g = r[r.v == v]
        if g.empty:
            continue
        s = g.groupby("lead_d").err.apply(lambda q: q.abs().mean())
        print(f"  {v:16s}" + "".join(f"{s.get(d, np.nan):8.2f}"
                                     for d in range(1, 9)))

    print("\n  Diebold-Mariano vs BASE_FB, paired by origin, HAC(7):")
    w = r.pivot_table(index="key", columns="v", values="err")
    orig = w.index.values // 1000
    for v in ("BASE_FULL", "FBDERATE", "FBDERATE_X_WIND"):
        if v not in w or "BASE_FB" not in w:
            continue
        for loss, lbl in ((np.abs, "MAE"), (lambda e: e ** 2, "MSE")):
            dd = loss(w["BASE_FB"].values) - loss(w[v].values)
            gg = pd.Series(dd, index=orig).groupby(level=0).mean().values
            m, t, T = hac_t(gg)
            print(f"    {v:16s} {lbl}: d {m:+9.3f}  t {t:+6.2f}  (T {T})")
            out.setdefault("dm", {})[f"{v}|{lbl}"] = {
                "d": float(m), "t": float(t), "origins": int(T)}
    print("    (|t| > 1.96 is the 5 % two-sided bar; d > 0 beats BASE_FB)")

    RESULTS.mkdir(parents=True, exist_ok=True)
    f = RESULTS / "exp_flowbased_capacity_feature.json"
    f.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"\n  -> {f.relative_to(REPO)}")


if __name__ == "__main__":
    main()
