"""Can the model be told the FI-SE link is constrained, admissibly?

CONTEXT. `exp_outage_response.py` measured that FI-SE3 congestion is
this model's dominant error: 13.1 % of hours carry bias -39.70 and MAE
54.63 against +8.28 / 23.70 elsewhere, and one congestion indicator
explains R2 0.124 of the forecast residual (HAC(168), t +21.26). The
shipped L2 has no capacity or congestion input at all.

WHY THIS IS NOT A TRANSFER-CAPACITY FEATURE
-------------------------------------------
It was meant to be. There is no published day-ahead border capacity to
use. Per-border day-ahead NTC for FI<->SE ceased on 2024-10-29 with
Nordic flow-based go-live, and every substitute was measured and
falsified — Fingrid intraday (post-auction, sign-broken, 34 % negative
when reconstructed), ENTSO-E A61 (the same dead quantity), Nord Pool
UMM border figures (contradicted by realised flow on ~100 % of days),
and intraday saturation as a binary flag (1.26x lift, because it is
almost always on). `src/entsoe_capacity.py` holds the numbers.

What DID measure up is the congestion state itself, carried forward: at
a 24 h lag it gives precision 0.454 against a 0.152 base rate, a 3.0x
lift, and the daily congestion fraction autocorrelates +0.583 at one
day. That is what a participant actually holds at the gate, and it
needs no new data source.

ADMISSIBILITY. At origin 06:00 UTC on day D, prices through the end of
day D are published and nothing beyond is. So a feature may use the
congestion state only up to the origin — never the target hour's own.
Both variants here are ORIGIN-ANCHORED, hence valid across all 170 h:

  CONG_ORIGIN   one scalar per origin: the share of the 24 h ending at
                the origin that was congested. Carries the regime.
  CONG_HOURLY   the congested/not state of the SAME HOUR OF DAY on the
                last fully known day, so the diurnal shape survives
                (congestion concentrates in the evening peak).

SIGN CONSTRAINT. Congestion means FI is priced above its neighbour, so
the coefficient is bounded >= 0. `sfit` records why bounds exist here:
the cross-border capacity term once fitted +1.397 unconstrained while
proxying the time trend.

Everything else is held against the baseline: origin 06:00 UTC daily,
170 h horizon, L1 and L2 refit monthly on data strictly before the
scored month, the nine shipped features, identical scored rows, and the
causal bias-corrector queue (pairs flushed only once their hour has
elapsed, freshest 24 h only). Raw L1+L2 is reported beside the
corrected series, because a recursive corrector removes offsets without
explaining dynamics and must not be what carries a result.

Run:  SPP_PRICE_WINDOW_START=2021-11-01 python studies/exp_transfer_capacity_feature.py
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
    pkg = "spp_shim_tc"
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
EVAL_START = pd.Timestamp("2024-01-01", tz="UTC")
TRAIN_FROM = pd.Timestamp("2023-01-01", tz="UTC")
HORIZON = 170
ORIGIN_HOUR = 6
FLOOR = -5.0
CONG_THRESHOLD = 20.0        # FI above SE3 by this much => import binding
VARIANTS = ("BASE", "CONG_ORIGIN", "CONG_HOURLY")


def hac_t(d: np.ndarray, lag: int = 7) -> tuple[float, float, int]:
    """Mean and HAC t of a per-origin loss differential."""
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
    se3 = df["se3"].values
    wr = df["sigmoid_wind_rho"].values
    sev = df["solar_effective"].values
    utc_hour = pd.DatetimeIndex(idx).hour.values

    cong = ((fi - se3) > CONG_THRESHOLD).astype(float)
    cong_s = pd.Series(cong, index=idx)
    # Share of the trailing 24 h that was congested, mean-centred. Read
    # ONLY at an origin, so it never contains the target hour.
    cong_24 = cong_s.rolling("24h", min_periods=12).mean().values
    cong_mu = float(np.nanmean(cong_24))
    print(f"  congestion: {100 * cong.mean():.1f} % of hours; "
          f"trailing-24h share mean {cong_mu:.3f}")

    loc = pd.DatetimeIndex(idx).tz_convert("Europe/Helsinki")
    hol = build_holiday_set(2021, 2028)
    is_hol = np.array([1.0 if d.strftime("%Y-%m-%d") in hol else 0.0
                       for d in loc])
    is_wd = (loc.weekday < 5).astype(float) * (1.0 - is_hol)

    correctors = {v: PerHourBiasCorrector() for v in VARIANTS}
    pending: dict[str, list] = {v: [] for v in VARIANTS}
    rows: list[pd.DataFrame] = []
    coef_log: dict[str, list] = {v: [] for v in VARIANTS}

    for m0 in pd.date_range(EVAL_START, idx[-1], freq="MS", tz="UTC"):
        m1 = m0 + pd.offsets.MonthBegin(1)
        tr = np.asarray((idx < m0) & (idx >= TRAIN_FROM))
        if tr.sum() < 8000:
            continue

        comp = sd.fit_components(
            fi[tr], ts[tr],
            depth=tuple(k for k in ("P_hour", "P_day", "P_week")
                        if k in SEASONAL_ARTIFACT["components"]["fi"]))
        seas = sd.compute_seasonal_part(ts, comp)
        Y = fi - seas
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
        ps = sd.fit_components(sev[tr], ts[tr], depth=("P_hour", "P_week"),
                               smooth={"P_week": 7})
        Yw = wr - sd.compute_seasonal_part(ts, pw)
        Ys = sev - sd.compute_seasonal_part(ts, ps)

        X9 = np.column_stack([np.ones(n), lag, is_wd, Yw, Ys, Yz["temp"],
                              Zl["se1"], Zl["se3"], Zl["ee"], is_hol])

        # The 10th column is fitted on the TRAILING-24h share at every
        # training hour — in training the "origin" is each hour itself,
        # which is leak-free because the window ends at that hour.
        X10 = np.column_stack([X9, np.nan_to_num(cong_24 - cong_mu)])
        ok9 = tr & np.isfinite(X9).all(1) & np.isfinite(Y)
        coef9 = sfit(X9[ok9], Y[ok9], 1.0, {3: 0.0, 4: 0.0})
        # congestion raises the FI price, so the coefficient is >= 0
        coef10 = sfit(X10[ok9], Y[ok9], 1.0, {3: 0.0, 4: 0.0},
                      {10: 0.0})
        coef_log["BASE"].append(coef9)
        for v in ("CONG_ORIGIN", "CONG_HOURLY"):
            coef_log[v].append(coef10)

        for o in pd.date_range(m0, m1 - pd.Timedelta(hours=1), freq="D",
                               tz="UTC"):
            o = o.replace(hour=ORIGIN_HOUR)
            if o not in pos:
                continue
            i0 = pos[o]
            sl = np.arange(i0 + 1, i0 + 1 + HORIZON)
            if sl[-1] >= n:
                continue
            if not np.isfinite(cong_24[i0]):
                continue

            # CONG_ORIGIN: one scalar, the trailing-24h share at o.
            f_origin = np.full(len(sl), cong_24[i0] - cong_mu)

            # CONG_HOURLY: the same hour of day on the last fully known
            # day. The origin is 06:00, so "yesterday" relative to each
            # target hour is the most recent instance of that hour at or
            # before the origin.
            f_hourly = np.empty(len(sl))
            for j, k in enumerate(sl):
                back = int(np.ceil((k - i0) / 24.0)) * 24
                src = k - back
                while src > i0:
                    src -= 24
                f_hourly[j] = (cong[src] - cong_mu) if src >= 0 else 0.0

            feats = {"BASE": None, "CONG_ORIGIN": f_origin,
                     "CONG_HOURLY": f_hourly}
            out_rows, bad = {}, False
            for v in VARIANTS:
                if v == "BASE":
                    pr = seas[sl] + X9[sl] @ coef9
                else:
                    Xv = np.column_stack([X9[sl], feats[v]])
                    pr = seas[sl] + Xv @ coef10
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
                    "lead_d": np.minimum(
                        (np.arange(1, len(sl) + 1) - 1) // 24 + 1, 8)}))

    r = pd.concat(rows, ignore_index=True)
    counts = r.groupby("v").size()
    r = r[r.v.isin(counts.index[counts == counts.max()])]
    r["err"] = r.pred - r.act
    r["err_raw"] = r.raw - r.act
    p90 = r[r.v == "BASE"].act.quantile(0.90)
    base_mae = r[r.v == "BASE"].err.abs().mean()

    print("\n" + "=" * 90)
    print("ADMISSIBLE CONGESTION-STATE FEATURE vs THE SHIPPED NINE")
    print(f"eval {r.t.min():%Y-%m} .. {r.t.max():%Y-%m}   "
          f"{int((r.v == 'BASE').sum()):,} scored hours per variant")
    print("=" * 90)
    print(f"\n  {'variant':14s} {'MAE':>7s} {'bias':>8s} {'p90+':>8s} "
          f"{'RMSE':>7s} {'MAE raw':>8s} {'MAE|cong':>9s} {'vs BASE':>9s}")
    out: dict = {"cong_share_mean": cong_mu}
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
               "vs_base_pct": float(100 * (base_mae - mae) / base_mae)}
        out[v] = rec
        print(f"  {v:14s} {mae:7.2f} {rec['bias']:+8.2f} "
              f"{rec['p90_mae']:8.2f} {rec['rmse']:7.2f} "
              f"{rec['mae_raw']:8.2f} {rec['mae_congested']:9.2f} "
              f"{rec['vs_base_pct']:+8.2f}%")

    print("\n  congested hours only (the channel this targets):")
    for v in VARIANTS:
        if v in out:
            print(f"    {v:14s} bias {out[v]['bias_congested']:+8.2f}   "
                  f"MAE {out[v]['mae_congested']:7.2f}")

    cs = np.array([c[10] for c in coef_log["CONG_ORIGIN"]])
    print(f"\n  fitted congestion coefficient (EUR/MWh per unit share, "
          f"bounded >= 0):")
    print(f"    mean {cs.mean():+.3f}   sd {cs.std():.3f}   "
          f"min {cs.min():+.3f}   max {cs.max():+.3f}   "
          f"at the bound in {int((cs <= 1e-9).sum())}/{len(cs)} refits")
    out["coef_cong"] = {"mean": float(cs.mean()), "sd": float(cs.std()),
                        "at_bound": int((cs <= 1e-9).sum()),
                        "refits": int(len(cs))}

    print("\n  by lead day (MAE):")
    print(f"  {'variant':14s}" + "".join(f"{f'D+{d}':>8s}"
                                         for d in range(1, 9)))
    for v in VARIANTS:
        g = r[r.v == v]
        if g.empty:
            continue
        s = g.groupby("lead_d").err.apply(lambda q: q.abs().mean())
        print(f"  {v:14s}" + "".join(f"{s.get(d, np.nan):8.2f}"
                                     for d in range(1, 9)))

    print("\n  Diebold-Mariano vs BASE, paired by origin, HAC(7):")
    w = r.pivot_table(index="key", columns="v", values="err")
    orig = w.index.values // 1000
    for v in ("CONG_ORIGIN", "CONG_HOURLY"):
        if v not in w:
            continue
        for loss, lbl in ((np.abs, "MAE"), (lambda e: e ** 2, "MSE")):
            dd = loss(w["BASE"].values) - loss(w[v].values)
            gg = pd.Series(dd, index=orig).groupby(level=0).mean().values
            m, t, T = hac_t(gg)
            print(f"    {v:14s} {lbl}: d {m:+9.3f}  t {t:+6.2f}  (T {T})")
            out.setdefault("dm", {})[f"{v}|{lbl}"] = {
                "d": float(m), "t": float(t), "origins": int(T)}
    print("    (|t| > 1.96 is the 5 % two-sided bar; d > 0 means the "
          "congestion feature wins)")

    RESULTS.mkdir(parents=True, exist_ok=True)
    f = RESULTS / "exp_transfer_capacity_feature.json"
    f.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"\n  -> {f.relative_to(REPO)}")


if __name__ == "__main__":
    main()
