"""Does a day-ahead transfer-capacity feature pay for itself?

CONTEXT. `exp_outage_response.py` measured that FI-SE3 congestion is the
model's dominant error: 13.1 % of hours carry bias -39.70 and MAE 54.63
against +8.28 / 23.70 elsewhere, and a single congestion indicator
explains R2 0.124 of the forecast residual (HAC(168), t +21.26). The
shipped L2 has no capacity input of any kind, so none of that is
reachable. This script tests the fix.

WHAT THE FEATURE IS. `atc_imp_gw` = day-ahead available transfer
capacity INTO Finland from SE1 + SE3, in GW, from ENTSO-E A61 (see
`src/entsoe_capacity.py` for why Fingrid cannot supply it and why
reconstructing it from realised flow was rejected).

ADMISSIBILITY, which is the whole difficulty. The day-ahead capacities
for day D+1 are published on day D, but around 10:00 CET — AFTER this
study's 06:00 UTC origin. So two variants, and the difference between
them is the value of trusting that publication:

  ATC_PERSIST   at origin o, every one of the 170 horizon hours gets the
                capacity of the last hour observable at o. Strictly
                admissible under any publication schedule. Captures a
                deration already in effect, which is the common case and
                was the 2026-11-02 case from its second day onward.
  ATC_DAYAHEAD  hours on D+1 get their own published capacity; later
                hours persist. Admissible only if the publication really
                precedes the origin, so it is the optimistic bound.

SIGN CONSTRAINT, non-negotiable. More import capacity cannot raise the
price. `honest_horizon_study.sfit` records that this exact feature once
fitted +1.397 unconstrained — it was proxying the time trend — so the
coefficient is bounded <= 0 here.

Everything else is held fixed against the baseline: origin 06:00 UTC
daily, 170 h horizon, L1 and L2 refit monthly on data strictly before
the scored month, the nine shipped features, identical scored rows, and
the causal bias-corrector queue (pairs flushed only once their hour has
elapsed, freshest 24 h only). Both the raw L1+L2 and the corrected
series are reported, because a recursive corrector removes offsets
without explaining dynamics and must not be what carries a result.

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
from exp_extra_features import (build_dataframe, SEASONAL_ARTIFACT,  # noqa: E402
                                OUTPUT_DIR)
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
CAPACITY_PARQUET = OUTPUT_DIR / "fi_transfer_capacity.parquet"
EVAL_START = pd.Timestamp("2024-01-01", tz="UTC")
TRAIN_FROM = pd.Timestamp("2023-01-01", tz="UTC")
HORIZON = 170
ORIGIN_HOUR = 6
FLOOR = -5.0
IMPORT_COLS = ("atc_se3_fi_mw", "atc_se1_fi_mw")
VARIANTS = ("BASE", "ATC_PERSIST", "ATC_DAYAHEAD")


def load_capacity(index: pd.DatetimeIndex) -> pd.Series | None:
    """Total day-ahead import ATC in GW, reindexed onto `index`.

    Returns None when the store has no capacity parquet — the ENTSO-E
    token is optional, so this script has to say so plainly rather than
    fabricate a series.
    """
    if not CAPACITY_PARQUET.exists():
        return None
    df = pd.read_parquet(CAPACITY_PARQUET)
    have = [c for c in IMPORT_COLS if c in df.columns]
    if not have:
        return None
    # A border reporting nothing for an hour is a published zero far
    # more often than a gap, but treating a true gap as zero would
    # invent a deration. Require every configured border to be present.
    tot = df[have].sum(axis=1, min_count=len(have)) / 1000.0
    return tot.reindex(index)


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

    atc = load_capacity(idx)
    if atc is None:
        print(f"""
  NO CAPACITY DATA. {CAPACITY_PARQUET.name} is absent or has none of
  {', '.join(IMPORT_COLS)}.

  The day-ahead ATC comes from ENTSO-E Transparency and needs a free
  security token. Request one, then:

      $env:ENTSOE_API_TOKEN = "<token>"
      python -m src.data_store update --years 5

  and re-run this script. Everything else here is ready; the Fingrid
  day-ahead capacity datasets this would otherwise use ended 2024-10-29
  (FI-SE) and 2026-10-18 (FI-EE), and the intraday successor is
  post-auction, so there is no offline substitute. See
  src/entsoe_capacity.py.""")
        raise SystemExit(3)

    cov = float(np.isfinite(atc.values).mean())
    print(f"  day-ahead import ATC: {100 * cov:.1f} % of frame hours "
          f"covered, mean {np.nanmean(atc.values):.2f} GW, "
          f"p05 {np.nanpercentile(atc.values, 5):.2f} GW")
    if cov < 0.5:
        print("  WARNING: under half the frame has capacity data; the "
              "comparison will be scored on the covered subset only.")

    loc = pd.DatetimeIndex(idx).tz_convert("Europe/Helsinki")
    hol = build_holiday_set(2021, 2028)
    is_hol = np.array([1.0 if d.strftime("%Y-%m-%d") in hol else 0.0
                       for d in loc])
    is_wd = (loc.weekday < 5).astype(float) * (1.0 - is_hol)
    fi = df["fi"].values
    wr = df["sigmoid_wind_rho"].values
    sev = df["solar_effective"].values
    utc_hour = pd.DatetimeIndex(idx).hour.values
    atc_v = atc.values

    # Mean-centred so the intercept keeps its meaning across variants.
    atc_mu = float(np.nanmean(atc_v))
    atc_c = np.nan_to_num(atc_v - atc_mu, nan=0.0)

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
        X10 = np.column_stack([X9, atc_c])

        ok9 = tr & np.isfinite(X9).all(1) & np.isfinite(Y)
        ok10 = ok9 & np.isfinite(atc_v)
        # upper bounds: wind (3), PV (4) and now capacity (10) <= 0
        coef9 = sfit(X9[ok9], Y[ok9], 1.0, {3: 0.0, 4: 0.0})
        coef10 = sfit(X10[ok10], Y[ok10], 1.0, {3: 0.0, 4: 0.0, 10: 0.0})
        coef_log["BASE"].append(coef9)
        for v in ("ATC_PERSIST", "ATC_DAYAHEAD"):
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

            # Everything strictly before the origin is observable; the
            # last such hour is what PERSIST carries across the horizon.
            last_known = atc_c[i0]
            if not np.isfinite(atc_v[i0]):
                continue
            day_end = o.normalize() + pd.Timedelta(days=1)
            on_d1 = (pd.DatetimeIndex(idx[sl]) < day_end
                     + pd.Timedelta(days=1))

            feats = {
                "BASE": None,
                "ATC_PERSIST": np.full(len(sl), last_known),
                # D+1 hours get their own published value, later ones
                # fall back to persistence.
                "ATC_DAYAHEAD": np.where(on_d1, atc_c[sl], last_known),
            }

            out_rows = {}
            bad = False
            for v in VARIANTS:
                if v == "BASE":
                    pr = seas[sl] + X9[sl] @ coef9
                else:
                    f = feats[v]
                    if not np.isfinite(f).all():
                        bad = True
                        break
                    Xv = np.column_stack([X9[sl], f])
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
                for tt, p, hh, a in pending[v]:
                    if tt <= o:
                        cr.update(float(p), float(a), int(hh))
                    else:
                        keep.append((tt, p, hh, a))
                pending[v] = keep
                raw = out_rows[v]
                corrected = np.array([cr.correct(p, int(hh))
                                      for p, hh in zip(raw, utc_hour[sl])])
                for tt, p, hh, a in zip(idx[sl][:24], corrected[:24],
                                        utc_hour[sl][:24], fi[sl][:24]):
                    if np.isfinite(a):
                        pending[v].append((tt, float(p), int(hh), float(a)))
                rows.append(pd.DataFrame({
                    "v": v, "key": i0 * 1000 + np.arange(1, len(sl) + 1),
                    "t": idx[sl], "raw": raw, "pred": corrected,
                    "act": fi[sl],
                    "lead_d": np.minimum(
                        (np.arange(1, len(sl) + 1) - 1) // 24 + 1, 8)}))

    r = pd.concat(rows, ignore_index=True)
    counts = r.groupby("v").size()
    r = r[r.v.isin(counts.index[counts == counts.max()])]
    p90 = r[r.v == "BASE"].act.quantile(0.90)
    r["err"] = r.pred - r.act
    r["err_raw"] = r.raw - r.act
    base_mae = r[r.v == "BASE"].err.abs().mean()

    print("\n" + "=" * 86)
    print("DAY-AHEAD TRANSFER CAPACITY AS AN L2 FEATURE")
    print(f"eval {r.t.min():%Y-%m} .. {r.t.max():%Y-%m}   "
          f"{int((r.v == 'BASE').sum()):,} scored hours per variant")
    print("=" * 86)
    print(f"\n  {'variant':14s} {'MAE':>7s} {'bias':>8s} {'p90+':>8s} "
          f"{'RMSE':>7s} {'MAE raw':>8s} {'vs BASE':>9s}")
    out: dict = {"coverage": cov, "atc_mean_gw": atc_mu}
    for v in VARIANTS:
        g = r[r.v == v]
        if g.empty:
            continue
        mae = g.err.abs().mean()
        rec = {"mae": float(mae), "bias": float(g.err.mean()),
               "rmse": float(np.sqrt((g.err ** 2).mean())),
               "p90_mae": float(g.err[g.act >= p90].abs().mean()),
               "mae_raw": float(g.err_raw.abs().mean()),
               "vs_base_pct": float(100 * (base_mae - mae) / base_mae)}
        out[v] = rec
        print(f"  {v:14s} {mae:7.2f} {rec['bias']:+8.2f} "
              f"{rec['p90_mae']:8.2f} {rec['rmse']:7.2f} "
              f"{rec['mae_raw']:8.2f} {rec['vs_base_pct']:+8.2f}%")

    print("\n  fitted capacity coefficient (EUR/MWh per GW, bounded <= 0):")
    cs = np.array([c[10] for c in coef_log["ATC_PERSIST"]])
    print(f"    mean {cs.mean():+.3f}   sd {cs.std():.3f}   "
          f"min {cs.min():+.3f}   max {cs.max():+.3f}   "
          f"at the bound in {int((cs >= -1e-9).sum())}/{len(cs)} refits")
    out["coef_atc"] = {"mean": float(cs.mean()), "sd": float(cs.std()),
                       "at_bound": int((cs >= -1e-9).sum()),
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
    for v in ("ATC_PERSIST", "ATC_DAYAHEAD"):
        if v not in w:
            continue
        for loss, lbl in ((np.abs, "MAE"), (lambda e: e ** 2, "MSE")):
            d = loss(w["BASE"].values) - loss(w[v].values)
            g = pd.Series(d, index=orig).groupby(level=0).mean().values
            m, t, T = hac_t(g)
            print(f"    {v:14s} {lbl}: d {m:+9.3f}  t {t:+6.2f}  (T {T})")
            out.setdefault("dm", {})[f"{v}|{lbl}"] = {
                "d": float(m), "t": float(t), "origins": int(T)}
    print("    (|t| > 1.96 is the 5 % two-sided bar; d > 0 means the "
          "capacity feature wins)")

    RESULTS.mkdir(parents=True, exist_ok=True)
    f = RESULTS / "exp_transfer_capacity_feature.json"
    f.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"\n  -> {f.relative_to(REPO)}")


if __name__ == "__main__":
    main()
