"""Score the WFREE_CAPW deployment candidate against what is shipped.

`exp_seasonal_robust_l1.py` measured the ESTIMATOR with L1 and L2 refit
monthly. A deployment is different: one FROZEN artifact pair is applied
to every future hour. This scores the actual candidates produced by
`build_wfree_capw_artifacts.py`, frozen, under the same honest protocol.

THREE CONFIGURATIONS, so freshness and the estimator stay separable —
retraining alone was previously measured as WORSE in 14 of 16 months, so
a single bundled candidate could credit the estimator with a freshness
penalty, or hide one:

  SHIPPED      data/seasonal_components_default.json + spike_model_default
  FRESH_BLIND  refit on the current window, CURRENT capacity-blind
               estimator — the freshness-only control
  WFREE_CAPW   refit on the current window, weather-independent L1 and
               capacity-aware physics features

Protocol: origin 06:00 UTC daily, 170 h horizon, artifacts frozen, the
causal bias-corrector queue (pairs flush only once their hour has
elapsed, freshest 24 h only), softplus floor at -5. Raw L1+L2 is
reported beside the corrected series. Diebold-Mariano is paired by
origin with a Bartlett HAC(7) kernel.

Each configuration is scored with ITS OWN L1 throughout — the lag-168
feature is `price(t-168) - seasonal(t-168)` under that artifact's own
seasonal, and the physics features are deseasonalised with that
artifact's own `physics_seasonal`, exactly as `Pipeline` does. Mixing
them would compare nothing meaningful.

Run:  SPP_PRICE_WINDOW_START=2021-11-01 python studies/exp_wfree_capw_deployment.py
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
from exp_extra_features import build_dataframe          # noqa: E402
from lag_utils import lag_by_hours                      # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _load_bias_corrector():
    pkg = "spp_shim_dep"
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
DATA = REPO / "custom_components" / "spot_price_predictor" / "data"
OUT = REPO / "output"
EVAL_START = pd.Timestamp("2025-01-01", tz="UTC")
HORIZON = 170
ORIGIN_HOUR = 6
FLOOR = -5.0
LAG = 168
STC = 1000.0

CONFIGS = {
    # The PRE-v2.19.0 artifacts, pinned in output/ rather than read from
    # data/. Once the candidate is promoted, data/ IS the candidate, and
    # pointing here at data/ silently compares the model against itself —
    # which happened, and reported +0.00 % in every bucket. Regenerate
    # with:
    #   git show <pre-promotion commit>:custom_components/spot_price_predictor/data/<f> > output/<f>_prev.json
    "SHIPPED": (OUT / "seasonal_components_prev.json",
                OUT / "spike_model_prev.json"),
    "FRESH_BLIND": (OUT / "seasonal_components_fresh_blind.json",
                    OUT / "spike_model_fresh_blind.json"),
    "WFREE_CAPW": (DATA / "seasonal_components_default.json",
                   DATA / "spike_model_default.json"),
}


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
    missing = [str(p) for pair in CONFIGS.values() for p in pair
               if not p.exists()]
    if missing:
        print("Missing artifacts:\n  " + "\n  ".join(missing)
              + "\n\nProduce them first:\n"
              "  python studies/build_wfree_capw_artifacts.py --mode blind\n"
              "  python studies/build_wfree_capw_artifacts.py --mode wfree")
        raise SystemExit(3)

    # Two configurations pointing at the same bytes compare a model
    # against itself and report a flat 0 % — easy to mistake for "the
    # change does nothing". Refuse instead.
    import hashlib
    seen: dict[str, str] = {}
    for cfg, pair in CONFIGS.items():
        h = hashlib.sha256(
            b"".join(p.read_bytes() for p in pair)).hexdigest()[:16]
        if h in seen:
            print(f"ERROR: {cfg} and {seen[h]} are byte-identical "
                  f"({h}). Comparing a model against itself. If the "
                  f"candidate was promoted into data/, re-extract the "
                  f"previous artifacts into output/*_prev.json from the "
                  f"pre-promotion commit.")
            raise SystemExit(4)
        seen[h] = cfg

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
    wcap = df["wind_capacity_mw"].values
    scap = df["solar_capacity_mw"].values
    wr_raw = df["sigmoid_wind_rho"].values
    se_raw = df["solar_effective"].values

    rows: list[pd.DataFrame] = []
    info: dict[str, dict] = {}

    for cfg, (sp, kp) in CONFIGS.items():
        seas_art = json.loads(sp.read_text(encoding="utf-8"))
        spike = json.loads(kp.read_text(encoding="utf-8"))
        feats = spike["ridge_features"]
        coef = np.asarray(spike["ridge_coef"], dtype=float)
        phys = spike.get("physics_seasonal") or {}
        cap_scaled = bool(spike.get("capacity_scaled", False))
        info[cfg] = {"capacity_scaled": cap_scaled,
                     "version": spike.get("version"),
                     "n_train": spike.get("stats", {}).get("n_train")}
        print(f"\n  {cfg}: {spike.get('version')}  "
              f"capacity_scaled={cap_scaled}")

        # L1 for this artifact, applied to every hour
        seas = sd.compute_seasonal_part(ts, seas_art["components"]["fi"])
        Y = fi - seas
        lag168 = np.nan_to_num(lag_by_hours(Y, idx, LAG))

        # physics features under THIS artifact's scaling + components
        wr = wr_raw * (wcap / 1000.0) if cap_scaled else wr_raw
        se = ((se_raw / STC) * (scap / 1000.0)) if cap_scaled else se_raw
        Yw = wr - sd.compute_seasonal_part(ts, phys["sigmoid_wind_rho"])
        Ys = se - sd.compute_seasonal_part(ts, phys["solar_effective"])
        Yt = (df["temp"].values
              - sd.compute_seasonal_part(ts, seas_art["components"]["temp"]))
        Zl = {}
        for z in ("se1", "se3", "ee"):
            Yz = (df[z].values - sd.compute_seasonal_part(
                ts, seas_art["components"][z]))
            Zl[z] = np.nan_to_num(lag_by_hours(Yz, idx, LAG))

        col = {"Y_fi_lag168": lag168, "is_workday": is_wd,
               "Y_sigmoid_wind_rho": Yw, "Y_solar_effective": Ys,
               "Y_temp": Yt, "Y_se1_lag168": Zl["se1"],
               "Y_se3_lag168": Zl["se3"], "Y_ee_lag168": Zl["ee"],
               "is_holiday": is_hol}
        X = np.column_stack([np.ones(n)] + [col[f] for f in feats])

        corrector = PerHourBiasCorrector()
        pending: list = []
        for o in pd.date_range(EVAL_START, idx[-1], freq="D", tz="UTC"):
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
            for tt, q, hh, a in pending:
                if tt <= o:
                    corrector.update(float(q), float(a), int(hh))
                else:
                    keep.append((tt, q, hh, a))
            pending = keep
            cr = np.array([corrector.correct(q, int(hh))
                           for q, hh in zip(pr, utc_hour[sl])])
            for tt, q, hh, a in zip(idx[sl][:24], cr[:24],
                                    utc_hour[sl][:24], fi[sl][:24]):
                if np.isfinite(a):
                    pending.append((tt, float(q), int(hh), float(a)))
            rows.append(pd.DataFrame({
                "v": cfg, "key": i0 * 1000 + np.arange(1, len(sl) + 1),
                "t": idx[sl], "raw": pr, "pred": cr, "act": fi[sl],
                "lead_d": np.minimum(
                    (np.arange(1, len(sl) + 1) - 1) // 24 + 1, 8)}))

    r = pd.concat(rows, ignore_index=True)
    counts = r.groupby("v").size()
    r = r[r.v.isin(counts.index[counts == counts.max()])]
    r["err"] = r.pred - r.act
    r["err_raw"] = r.raw - r.act
    r["month"] = pd.DatetimeIndex(r.t).tz_convert(
        "Europe/Helsinki").strftime("%Y-%m")
    p90 = r[r.v == "SHIPPED"].act.quantile(0.90)
    base = r[r.v == "SHIPPED"].err.abs().mean()

    print("\n" + "=" * 92)
    print("FROZEN DEPLOYMENT CANDIDATES vs SHIPPED")
    print(f"eval {r.t.min():%Y-%m} .. {r.t.max():%Y-%m}   "
          f"{int((r.v == 'SHIPPED').sum()):,} scored hours per config")
    print("=" * 92)
    print(f"\n  {'config':13s} {'MAE':>7s} {'bias':>8s} {'p90+':>8s} "
          f"{'RMSE':>7s} {'MAE raw':>8s} {'mean|mth bias|':>15s} "
          f"{'vs SHIPPED':>11s}")
    out: dict = {"info": info}
    for cfg in CONFIGS:
        g = r[r.v == cfg]
        if g.empty:
            continue
        mae = g.err.abs().mean()
        mb = g.groupby("month").err.mean()
        rec = {"mae": float(mae), "bias": float(g.err.mean()),
               "rmse": float(np.sqrt((g.err ** 2).mean())),
               "p90_mae": float(g.err[g.act >= p90].abs().mean()),
               "mae_raw": float(g.err_raw.abs().mean()),
               "mean_abs_monthly_bias": float(mb.abs().mean()),
               "vs_shipped_pct": float(100 * (base - mae) / base)}
        out[cfg] = rec
        print(f"  {cfg:13s} {mae:7.2f} {rec['bias']:+8.2f} "
              f"{rec['p90_mae']:8.2f} {rec['rmse']:7.2f} "
              f"{rec['mae_raw']:8.2f} "
              f"{rec['mean_abs_monthly_bias']:15.2f} "
              f"{rec['vs_shipped_pct']:+10.2f}%")

    print("\n  by lead day (MAE):")
    print(f"  {'config':13s}" + "".join(f"{f'D+{d}':>8s}"
                                        for d in range(1, 9)))
    for cfg in CONFIGS:
        g = r[r.v == cfg]
        if g.empty:
            continue
        s = g.groupby("lead_d").err.apply(lambda q: q.abs().mean())
        print(f"  {cfg:13s}" + "".join(f"{s.get(d, np.nan):8.2f}"
                                       for d in range(1, 9)))

    print("\n  monthly MAE:")
    piv = r.pivot_table(index="month", columns="v", values="err",
                        aggfunc=lambda q: float(np.abs(q).mean()))
    print(piv.round(2).to_string())

    # ---- by season -------------------------------------------------
    # Local months, so "winter" is the Finnish heating season.
    mon = pd.DatetimeIndex(r.t).tz_convert("Europe/Helsinki").month
    r["season"] = np.select(
        [np.isin(mon, [12, 1, 2]), np.isin(mon, [3, 4, 5]),
         np.isin(mon, [6, 7, 8])],
        ["winter Dec-Feb", "spring Mar-May", "summer Jun-Aug"],
        default="autumn Sep-Nov")
    print("\n  BY SEASON (MAE, EUR/MWh):")
    print(f"  {'season':16s} {'hours':>7s} {'mean act':>9s} "
          + "".join(f"{c:>13s}" for c in CONFIGS) + f"{'gain':>9s}")
    out["by_season"] = {}
    for s in ("winter Dec-Feb", "spring Mar-May", "summer Jun-Aug",
              "autumn Sep-Nov"):
        g = r[r.season == s]
        if g.empty:
            continue
        maes = {c: float(g[g.v == c].err.abs().mean()) for c in CONFIGS}
        gain = 100 * (maes["SHIPPED"] - maes["WFREE_CAPW"]) / maes["SHIPPED"]
        nn = int((g.v == "SHIPPED").sum())
        mp = float(g[g.v == "SHIPPED"].act.mean())
        out["by_season"][s] = {**maes, "gain_pct": gain, "hours": nn}
        print(f"  {s:16s} {nn:7,d} {mp:9.1f} "
              + "".join(f"{maes[c]:13.2f}" for c in CONFIGS)
              + f"{gain:+8.2f}%")

    # ---- by price band ---------------------------------------------
    # Bucketing on the PREDICTION is the operationally honest view: at
    # forecast time that is what you hold. Bucketing on the ACTUAL adds
    # a selection effect — an hour lands in the top bucket partly
    # BECAUSE the model missed it — which is why the old `tail p95` row
    # reads bias = -MAE. Both are reported.
    EDGES = [-1e9, 0.0, 20.0, 50.0, 100.0, 200.0, 1e9]
    NAMES = ["< 0", "0-20", "20-50", "50-100", "100-200", "> 200"]
    for key, label in (("pred", "PREDICTED"), ("act", "ACTUAL")):
        ref = r[r.v == "SHIPPED"].set_index("key")[key]
        bmap = dict(zip(ref.index, pd.cut(ref, EDGES, labels=NAMES)))
        r["band"] = r.key.map(bmap)
        print(f"\n  BY {label} PRICE BAND (MAE, EUR/MWh):")
        print(f"  {'band':10s} {'hours':>7s} {'mean act':>9s} "
              + "".join(f"{c:>13s}" for c in CONFIGS) + f"{'gain':>9s}")
        out[f"by_{key}_band"] = {}
        for nm in NAMES:
            g = r[r.band == nm]
            if g.empty or (g.v == "SHIPPED").sum() < 100:
                continue
            maes = {c: float(g[g.v == c].err.abs().mean()) for c in CONFIGS}
            gain = (100 * (maes["SHIPPED"] - maes["WFREE_CAPW"])
                    / maes["SHIPPED"])
            nn = int((g.v == "SHIPPED").sum())
            mp = float(g[g.v == "SHIPPED"].act.mean())
            out[f"by_{key}_band"][nm] = {**maes, "gain_pct": gain,
                                         "hours": nn, "mean_act": mp}
            print(f"  {nm:10s} {nn:7,d} {mp:9.1f} "
                  + "".join(f"{maes[c]:13.2f}" for c in CONFIGS)
                  + f"{gain:+8.2f}%")

    print("\n  Diebold-Mariano vs SHIPPED, paired by origin, HAC(7):")
    w = r.pivot_table(index="key", columns="v", values="err")
    orig = w.index.values // 1000
    for cfg in CONFIGS:
        if cfg == "SHIPPED" or cfg not in w:
            continue
        for loss, lbl in ((np.abs, "MAE"), (lambda e: e ** 2, "MSE")):
            dd = loss(w["SHIPPED"].values) - loss(w[cfg].values)
            gg = pd.Series(dd, index=orig).groupby(level=0).mean().values
            m, t, T = hac_t(gg)
            print(f"    {cfg:13s} {lbl}: d {m:+9.3f}  t {t:+6.2f}  (T {T})")
            out.setdefault("dm", {})[f"{cfg}|{lbl}"] = {
                "d": float(m), "t": float(t), "origins": int(T)}
    print("    (|t| > 1.96 is the 5 % two-sided bar; d > 0 beats SHIPPED)")

    RESULTS.mkdir(parents=True, exist_ok=True)
    f = RESULTS / "exp_wfree_capw_deployment.json"
    f.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"\n  -> {f.relative_to(REPO)}")


if __name__ == "__main__":
    main()
