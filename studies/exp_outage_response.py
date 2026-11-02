"""Does the model respond to nuclear outages and a constrained FI-SE3 link?

The question (user, 2026-11-02): Olkiluoto 3 has been out since early
September and the service break is now extended to at least Nov 7, and
FI-SE3 import capacity is restricted. Today's prices show the model does
not react realistically to either.

STRUCTURALLY IT CANNOT. The shipped L2 is nine features —

    Y_fi_lag168  is_workday  Y_sigmoid_wind_rho  Y_solar_effective
    Y_temp  Y_se1_lag168  Y_se3_lag168  Y_ee_lag168  is_holiday

— and NONE of them is nuclear availability or transfer capacity. The
config even records why: "Raw nuclear_mw and flow features were removed
due to sign instability in Ridge regression". So an outage can reach the
forecast only through

  * Y_fi_lag168, coefficient +0.0674 — 6.7 % of the FI price deviation
    from one week ago, arriving a WEEK late
  * Y_se3_lag168 +0.0474 / Y_se1_lag168 +0.0458, likewise lagged 168 h
  * L3 AR(1), phi = 0.9056 per hour -> 7.0 h half-life, so it is gone
    within a day
  * the per-hour bias corrector, 3-day half-life

This script measures what that costs, over the five years in the store.

  Part A  inventory: every nuclear deficit episode 2021-10 .. 2026-10,
          and how often FI-SE3 is congested
  Part B  price sensitivity, Newey-West HAC: EUR/MWh per GW of lost
          nuclear and per GW of lost import capacity, with residual load
          controlled, so the outage term is not just reading scarcity
  Part C  the decisive test — regress the LIVE model's forecast residual
          on the same terms. A significant loading is money the current
          feature set leaves on the table, in EUR/MWh.
  Part D  the dynamics the user asked for: model bias by day relative to
          outage onset, D-3 .. D+14, which shows the response lag and
          whether the bias corrector ever catches up.

Run:  SPP_PRICE_WINDOW_START=2021-11-01 python studies/exp_outage_response.py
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
                                load_grid_extra, OUTPUT_DIR)
from honest_horizon_study import sfit                   # noqa: E402
from lag_utils import lag_by_hours                      # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _load_bias_corrector():
    """`hourly_calibration` uses relative imports, so give it a package."""
    pkg = "spp_shim"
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
EVAL_START = pd.Timestamp("2023-07-01", tz="UTC")
TRAIN_FROM = pd.Timestamp("2023-01-01", tz="UTC")
HORIZON = 170
ORIGIN_HOUR = 6
FLOOR = -5.0
NUC_CAP_MW = 4372.0          # config/regions/finland.yaml max_value for 188
DEF_THRESHOLD_MW = 1000.0    # roughly two thirds of an OL3
MIN_EPISODE_H = 24
CONG_THRESHOLD = 20.0        # FI above SE3 by this much => import binding


# ---------------------------------------------------------------- helpers
def hac_ols(y, X, lags=168, names=None):
    """OLS with Newey-West HAC standard errors.

    Hourly price errors autocorrelate 0.920 at lag 1, so iid standard
    errors here would be fiction. Bartlett kernel, 168 lags = one week.
    """
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    y, X = y[ok], X[ok]
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    e = y - X @ beta
    S = (X * e[:, None]).T @ (X * e[:, None])
    for l in range(1, lags + 1):
        G = (X[l:] * e[l:, None]).T @ (X[:-l] * e[:-l, None])
        S += (1.0 - l / (lags + 1.0)) * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    r2 = 1.0 - (e @ e) / float(((y - y.mean()) ** 2).sum())
    return beta, se, beta / np.where(se > 0, se, np.nan), r2, n


def episodes(mask: pd.Series, min_h: int) -> list[tuple]:
    m = mask.astype(int)
    grp = (m.diff().fillna(0) != 0).cumsum()
    out = []
    for _, s in m.groupby(grp):
        if s.iloc[0] == 1 and len(s) >= min_h:
            out.append((s.index[0], s.index[-1], len(s)))
    return out


# ------------------------------------------------------------------- main
def main() -> None:
    want = "2021-11-01"
    if os.environ.get("SPP_PRICE_WINDOW_START") != want:
        print(f"ERROR: set SPP_PRICE_WINDOW_START={want}, or the frame is "
              "truncated at 2023-01 and the 5-year inventory is a lie.")
        raise SystemExit(2)

    df = build_dataframe()
    idx = df.index
    n = len(df)
    ts = pd.DatetimeIndex(idx, tz="UTC").values
    pos = {t: i for i, t in enumerate(idx)}
    print(f"  frame {idx[0].date()} .. {idx[-1].date()}  ({n:,} rows)")

    extra = load_grid_extra(["ntc_se3_fi_mw", "flow_fi_se3_mw",
                             "flow_fi_se1_mw", "wind_actual_mw"], idx)

    # Import from Sweden, positive = flowing INTO Finland. The flow is
    # endogenous (price and flow clear together), so it is not a causal
    # regressor on its own. What IS informative is the daily CEILING:
    # when the link is derated, no hour of that day can import more than
    # the derated limit, whatever the price. `imp_cap_gw` is that ceiling.
    imp_gw = (-(extra["flow_fi_se3_mw"].values
                + extra["flow_fi_se1_mw"].values)) / 1000.0
    imp_s = pd.Series(imp_gw, index=idx)
    imp_cap_gw = imp_s.resample("D").max().reindex(
        idx, method="ffill").values

    fi = df["fi"].values
    se3 = df["se3"].values
    # nuclear_mw is normalised by NUC_CAP_MW in the store
    nuc_mw = df["nuclear_mw"].values * NUC_CAP_MW
    nuc_s = pd.Series(nuc_mw, index=idx)
    # Fleet reference = rolling 90-day max. Not the nameplate 4372, which
    # OL3 only reached in 2023 — a rolling max tracks the fleet as it was
    # actually commissioned, so 2022 is not scored against capacity that
    # did not exist.
    ref = nuc_s.rolling("90D", min_periods=200).max()
    nuc_def_mw = (ref - nuc_s).clip(lower=0)
    nuc_def_gw = (nuc_def_mw / 1000.0).values

    resid_load_gw = ((df["consumption_mw"].values
                      - df["wind_forecast_mw"].values
                      - df["solar_forecast_mw"].values) / 1000.0)

    spread = fi - se3
    cong = (spread > CONG_THRESHOLD).astype(float)

    # ---------------------------------------------------- Part A
    print("\n" + "=" * 78)
    print("A. INVENTORY  2021-10 .. 2026-10")
    print("=" * 78)
    print(f"\n  nuclear: fleet reference (90 d rolling max) mean "
          f"{ref.mean():.0f} MW, deficit mean {nuc_def_mw.mean():.0f} MW")
    for th in (500, 1000, 1600):
        m = nuc_def_mw >= th
        print(f"    hours with >= {th:5.0f} MW out: {m.sum():6,d} "
              f"({100 * m.mean():4.1f} %)")

    eps = episodes(nuc_def_mw >= DEF_THRESHOLD_MW, MIN_EPISODE_H)
    big = [e for e in eps if e[2] >= 72]
    print(f"\n  {len(eps)} episodes >= {DEF_THRESHOLD_MW:.0f} MW for "
          f">= {MIN_EPISODE_H} h; {len(big)} of them >= 72 h")
    print(f"\n  {'onset':16s} {'end':16s} {'hours':>6s} {'def MW':>7s} "
          f"{'FI price':>9s} {'vs prior 14 d':>14s}")
    ep_rows = []
    for a, b, h in big:
        d = float(nuc_def_mw[a:b].mean())
        during = float(np.nanmean(fi[(idx >= a) & (idx <= b)]))
        pre = (idx >= a - pd.Timedelta(days=14)) & (idx < a)
        before = float(np.nanmean(fi[pre])) if pre.any() else np.nan
        ep_rows.append({"onset": str(a), "end": str(b), "hours": h,
                        "deficit_mw": d, "fi_during": during,
                        "fi_prior_14d": before})
        print(f"  {a:%Y-%m-%d %H:%M} {b:%Y-%m-%d %H:%M} {h:6d} {d:7.0f} "
              f"{during:9.1f} {during - before:+14.1f}")

    print(f"\n  FI-SE3: FI priced above SE3 by > {CONG_THRESHOLD:.0f} "
          f"EUR/MWh in {100 * cong.mean():.1f} % of hours")
    for y in sorted(set(idx.year)):
        m = idx.year == y
        sp = spread[m]
        print(f"    {y}  mean spread {np.nanmean(sp):+7.1f}  "
              f"congested {100 * np.nanmean(cong[m]):5.1f} %  "
              f"|spread| p95 {np.nanpercentile(np.abs(sp), 95):6.1f}")

    # ---------------------------------------------------- Part B
    print("\n" + "=" * 78)
    print("B. PRICE SENSITIVITY — HAC(168), residual load controlled")
    print("=" * 78)
    loc = pd.DatetimeIndex(idx).tz_convert("Europe/Helsinki")
    hol = build_holiday_set(2021, 2028)
    is_hol = np.array([1.0 if d.strftime("%Y-%m-%d") in hol else 0.0
                       for d in loc])
    is_wd = (loc.weekday < 5).astype(float) * (1.0 - is_hol)

    ntc_lag24 = np.nan_to_num(
        lag_by_hours(extra["ntc_se3_fi_mw"].values, idx, 24), nan=0.0) / 1000.0

    specs = {
        "deficit alone": (["nuc_def_gw"],),
        "+ residual load": (["nuc_def_gw", "resid_load_gw"],),
        "+ congestion": (["nuc_def_gw", "resid_load_gw", "cong"],),
        "+ SE3 NTC (lag 24 h)": (["nuc_def_gw", "resid_load_gw", "cong",
                                  "ntc_lag24"],),
        "+ import ceiling": (["nuc_def_gw", "resid_load_gw",
                              "imp_cap_gw"],),
    }
    cols = {"nuc_def_gw": nuc_def_gw, "resid_load_gw": resid_load_gw,
            "cong": cong, "ntc_lag24": ntc_lag24,
            "imp_cap_gw": imp_cap_gw,
            "is_wd": is_wd, "is_hol": is_hol}
    out: dict = {"episodes": ep_rows, "sensitivity": {}}
    for label, (names,) in specs.items():
        use = names + ["is_wd", "is_hol"]
        X = np.column_stack([np.ones(n)] + [cols[c] for c in use])
        beta, se, t, r2, nn = hac_ols(fi, X)
        print(f"\n  {label}   (R2 {r2:.3f}, n {nn:,})")
        for j, c in enumerate(use, start=1):
            print(f"    {c:16s} {beta[j]:+9.2f}  se {se[j]:6.2f}  "
                  f"t {t[j]:+7.2f}")
        out["sensitivity"][label] = {
            c: {"beta": float(beta[j]), "se": float(se[j]),
                "t": float(t[j])} for j, c in enumerate(use, start=1)}

    # ---------------------------------------------------- Part C/D setup
    print("\n" + "=" * 78)
    print("C. WHAT THE LIVE MODEL MISSES — honest protocol, origin 06:00 "
          "UTC, 170 h")
    print("=" * 78)
    wr = df["sigmoid_wind_rho"].values
    sev = df["solar_effective"].values
    utc_hour = pd.DatetimeIndex(idx).hour.values
    corrector = PerHourBiasCorrector()
    # Pairs wait here until their hour has actually elapsed. Feeding the
    # corrector the whole 170 h horizon at the origin would let the NEXT
    # origin learn from a week of future actuals — a leak that flatters
    # the corrector and hides exactly the lag this study measures.
    pending: list[tuple[pd.Timestamp, float, int, float]] = []
    rows: list[pd.DataFrame] = []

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
            pr = _pf.apply_floor(seas[sl] + X[sl] @ coef, floor=FLOOR)
            if not np.isfinite(pr).all():
                continue
            keep = []
            for tt, p, hh, a in pending:
                if tt <= o:
                    corrector.update(float(p), float(a), int(hh))
                else:
                    keep.append((tt, p, hh, a))
            pending = keep
            pr_raw = pr.copy()          # L1+L2 only, no adaptive state
            pr = np.array([corrector.correct(p, int(hh))
                           for p, hh in zip(pr, utc_hour[sl])])
            # Only the first 24 h: origins are daily, so this is the
            # freshest forecast for each hour and each hour is enqueued
            # exactly once — the same pairing the coordinator reconciles.
            for tt, p, hh, a in zip(idx[sl][:24], pr[:24],
                                    utc_hour[sl][:24], fi[sl][:24]):
                if np.isfinite(a):
                    pending.append((tt, float(p), int(hh), float(a)))
            rows.append(pd.DataFrame({
                "t": idx[sl], "pred": pr, "pred_raw": pr_raw, "act": fi[sl],
                "lead_d": np.minimum((np.arange(1, HORIZON + 1) - 1) // 24
                                     + 1, 8)}))

    r = pd.concat(rows, ignore_index=True)
    r["resid"] = r.act - r.pred          # > 0 = model UNDER-predicts
    r["resid_raw"] = r.act - r.pred_raw  # structural only, no adaptive state
    aux = pd.DataFrame({"nuc_def_gw": nuc_def_gw, "cong": cong,
                        "resid_load_gw": resid_load_gw,
                        "imp_cap_gw": imp_cap_gw, "imp_gw": imp_gw,
                        "spread": spread}, index=idx)
    r = r.join(aux, on="t")
    print(f"\n  eval {r.t.min():%Y-%m} .. {r.t.max():%Y-%m}   "
          f"{len(r):,} scored hours   MAE {r.resid.abs().mean():.2f}   "
          f"bias {-r.resid.mean():+.2f}")

    # One observation per origin-day is not needed here: HAC(168) over the
    # hourly panel is the same convention Part B uses.
    # Both targets, identical rows. `resid` carries the per-hour bias
    # corrector, `resid_raw` is L1+L2 alone. The corrector is a recursive
    # EMA over recent error (half-life 3 d) — it removes an OFFSET and
    # explains no dynamics, so if the congestion loading were an artifact
    # of adaptive state it would differ sharply between the two columns.
    # L3 AR(1) and the DtACI fan chart are absent by construction: this
    # harness never applies AR(1), and DtACI only writes interval bands
    # (`dtaci_integration.attach_dk_intervals`), never the point.
    for target, tlabel in (("resid_raw", "L1+L2 ONLY (no adaptive state)"),
                           ("resid", "+ per-hour bias corrector")):
        print(f"\n  --- {tlabel} ---   MAE "
              f"{r[target].abs().mean():.2f}   bias "
              f"{-r[target].mean():+.2f}")
        for label, names in (("deficit alone", ["nuc_def_gw"]),
                             ("deficit + congestion",
                              ["nuc_def_gw", "cong"]),
                             ("deficit + congestion + residual load",
                              ["nuc_def_gw", "cong", "resid_load_gw"]),
                             ("deficit + residual load + import ceiling",
                              ["nuc_def_gw", "resid_load_gw",
                               "imp_cap_gw"])):
            X = np.column_stack([np.ones(len(r))]
                                + [r[c].values for c in names])
            beta, se, t, r2, nn = hac_ols(r[target].values, X)
            print(f"\n  {target} ~ {label}   (R2 {r2:.3f}, n {nn:,})")
            print(f"    {'intercept':20s} {beta[0]:+9.2f}  se {se[0]:6.2f}  "
                  f"t {t[0]:+7.2f}")
            for j, c in enumerate(names, start=1):
                print(f"    {c:20s} {beta[j]:+9.2f}  se {se[j]:6.2f}  "
                      f"t {t[j]:+7.2f}")
            out.setdefault("residual_loading", {})[f"{target}|{label}"] = {
                "r2": float(r2),
                **{c: {"beta": float(beta[j]), "se": float(se[j]),
                       "t": float(t[j])} for j, c in enumerate(names,
                                                               start=1)}}

    print("\n  model residual by nuclear-deficit bucket:")
    b = pd.cut(r.nuc_def_gw, [-0.01, 0.3, 0.8, 1.3, 1.8, 9.9],
               labels=["<0.3", "0.3-0.8", "0.8-1.3", "1.3-1.8", ">1.8"])
    gb = r.groupby(b, observed=True).agg(
        hours=("resid", "size"), mean_act=("act", "mean"),
        bias_raw=("resid_raw", lambda s: -s.mean()),
        mae_raw=("resid_raw", lambda s: s.abs().mean()),
        bias=("resid", lambda s: -s.mean()), mae=("resid",
                                                  lambda s: s.abs().mean()))
    print(gb.round(2).to_string())
    out["by_deficit_bucket"] = json.loads(gb.to_json(orient="index"))

    print("\n  model residual by congestion state:")
    gc = r.groupby("cong", observed=True).agg(
        hours=("resid", "size"), mean_act=("act", "mean"),
        mean_spread=("spread", "mean"),
        bias_raw=("resid_raw", lambda s: -s.mean()),
        mae_raw=("resid_raw", lambda s: s.abs().mean()),
        bias=("resid", lambda s: -s.mean()),
        mae=("resid", lambda s: s.abs().mean()))
    print(gc.round(2).to_string())
    out["by_congestion"] = json.loads(gc.to_json(orient="index"))

    # ---------------------------------------------------- Part D
    print("\n" + "=" * 78)
    print("D. DYNAMICS — model bias by day relative to outage onset")
    print("=" * 78)
    rr = r.set_index("t").sort_index()
    onsets = [a for a, _, h in big if a >= EVAL_START + pd.Timedelta(days=20)]
    print(f"\n  {len(onsets)} onsets inside the eval window")
    print(f"\n  {'day':>5s} {'episodes':>9s} {'hours':>7s} "
          f"{'mean act':>9s} {'bias raw':>9s} {'bias':>8s} {'MAE':>8s}")
    dyn = {}
    for dday in range(-3, 15):
        parts = []
        for a in onsets:
            lo = a.normalize() + pd.Timedelta(days=dday)
            hi = lo + pd.Timedelta(days=1)
            seg = rr.loc[(rr.index >= lo) & (rr.index < hi)]
            if len(seg):
                parts.append(seg)
        if not parts:
            continue
        s = pd.concat(parts)
        dyn[dday] = {"episodes": len(parts), "hours": int(len(s)),
                     "mean_act": float(s.act.mean()),
                     "bias_raw": float(-s.resid_raw.mean()),
                     "bias": float(-s.resid.mean()),
                     "mae": float(s.resid.abs().mean())}
        print(f"  {dday:+5d} {len(parts):9d} {len(s):7,d} "
              f"{s.act.mean():9.1f} {-s.resid_raw.mean():+9.2f} "
              f"{-s.resid.mean():+8.2f} {s.resid.abs().mean():8.2f}")
    out["onset_dynamics"] = dyn

    # The live episode, hour by hour at daily resolution.
    live = [e for e in eps if e[1] >= idx[-1] - pd.Timedelta(days=2)]
    if live:
        a, b, h = live[-1]
        print(f"\n  LIVE episode {a:%Y-%m-%d} .. store end ({h} h, mean "
              f"deficit {nuc_def_mw[a:b].mean():.0f} MW):")
        seg = rr.loc[rr.index >= a]
        dd = seg.resample("D").agg(act=("act", "mean"),
                                   pred=("pred", "mean"))
        dd["bias"] = dd.pred - dd.act
        print(dd.round(1).tail(40).to_string())
        out["live_episode"] = {
            "onset": str(a), "hours": int(h),
            "deficit_mw": float(nuc_def_mw[a:b].mean()),
            "mean_act": float(seg.act.mean()),
            "mean_pred": float(seg.pred.mean()),
            "bias": float((seg.pred - seg.act).mean())}

    print("\n  model residual by SE1+SE3 import ceiling (GW):")
    bc = pd.cut(r.imp_cap_gw, [-9, 0.6, 1.0, 1.4, 1.8, 9],
                labels=["<0.6", "0.6-1.0", "1.0-1.4", "1.4-1.8", ">1.8"])
    gi = r.groupby(bc, observed=True).agg(
        hours=("resid", "size"), mean_act=("act", "mean"),
        bias=("resid", lambda s: -s.mean()),
        mae=("resid", lambda s: s.abs().mean()))
    print(gi.round(2).to_string())
    out["by_import_ceiling"] = json.loads(gi.to_json(orient="index"))

    # ---------------------------------------------------- Part E
    # The derating is a near-natural experiment: within a single day the
    # nuclear fleet and the load ramp move slowly and smoothly, so a step
    # in the import limit is close to the only thing that changes.
    print("\n" + "=" * 78)
    print("E. THE LIVE DERATING — one day, hour by hour")
    print("=" * 78)
    # Read the store DIRECTLY here: build_dataframe slices prices at
    # `WINDOW_END = now().floor("D")`, so the analysis frame stops at
    # midnight and cannot contain today's hours — which are the ones the
    # live derating is in.
    gg = pd.read_parquet(OUTPUT_DIR / "fi_grid_data.parquet")
    pp = pd.read_parquet(OUTPUT_DIR / "fi_prices.parquet")["price_eur_mwh"]
    nn = pd.read_parquet(OUTPUT_DIR / "fi_neighbor_prices.parquet"
                         ).resample("1h").mean()
    gnuc = gg["nuclear_mw"] * NUC_CAP_MW
    gdef = (gnuc.rolling("90D", min_periods=200).max() - gnuc).clip(lower=0)
    tab = pd.DataFrame({
        "fi": pp, "se3": nn["se3"], "nuc_mw": gnuc, "def_mw": gdef,
        "rl_gw": (gg["consumption_mw"] - gg["wind_forecast_mw"]
                  - gg["solar_forecast_mw"]) / 1000.0,
        "wind_gw": gg["wind_forecast_mw"] / 1000.0,
        "imp_se3_gw": -gg["flow_fi_se3_mw"] / 1000.0,
        "imp_se1_gw": -gg["flow_fi_se1_mw"] / 1000.0,
        "ntc_free_mw": gg["ntc_se3_fi_mw"],
    }).dropna(subset=["fi"])
    tab = tab.loc[str(tab.index[-1].date())]
    print(tab.round(2).to_string())
    if len(tab) > 10:
        pre = tab.iloc[2:6].mean()
        post = tab.iloc[6:16].mean()
        print("\n  step, mean of hours 02-05 UTC vs 06-15 UTC:")
        for c in ("fi", "se3", "nuc_mw", "def_mw", "rl_gw", "wind_gw",
                  "imp_se3_gw", "imp_se1_gw"):
            print(f"    {c:12s} {pre[c]:+9.2f} -> {post[c]:+9.2f}   "
                  f"delta {post[c] - pre[c]:+9.2f}")
        out["live_step"] = {c: {"pre": float(pre[c]), "post": float(post[c])}
                            for c in tab.columns}
    out["live_derating_day"] = json.loads(
        tab.reset_index().to_json(orient="records", date_format="iso"))

    RESULTS.mkdir(parents=True, exist_ok=True)
    f = RESULTS / "exp_outage_response.json"
    f.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"\n  -> {f.relative_to(REPO)}")


if __name__ == "__main__":
    main()
