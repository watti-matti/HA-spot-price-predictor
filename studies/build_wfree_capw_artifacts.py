"""Producer for the WFREE_CAPW deployment candidate.

WHAT THIS SHIPS, and why
------------------------
Two coupled changes, measured together at **+8.54 % MAE, Diebold-Mariano
t +7.08** over 143,820 scored hours in
`studies/exp_seasonal_robust_l1.py` — the largest verified gain on this
model (previous best RL_PROXY, +1.70 %):

1. **Capacity-aware physics features.** `sigmoid_wind_rho` is a 0-1
   power-curve fraction and `solar_effective` is W/m²; neither saw
   installed capacity, while the fleet grew +70.6 % (wind) and +194.6 %
   (solar) across the training window, so one coefficient had to average
   over a 1.71x change in megawatts. Now scaled to GW of potential
   generation.
2. **A weather-independent L1 for the FI price.** L1 is fitted on
   `price - W`, where W is the capacity-aware wind/solar/temperature
   contribution, iterated with L2 until the seasonal curve settles. The
   live forecast then carries the entire weather-dependent impact instead
   of part of it being frozen into calendar bins. Replication of the
   annual curve across disjoint year-halves rises **0.544 -> 0.767**.

The trimmed-mean bin estimator was measured and NOT adopted: -0.08 %,
t -0.09 on its own, and it lowers the DM t of the combination. Nor is
nuclear-outage exclusion adopted: -2.22 %.

WHAT IS HELD FIXED
------------------
Only `components["fi"]` is replaced in the seasonal artifact. The
neighbour (se1/se3/ee) and weather components are copied BYTE-IDENTICAL
from the shipped artifact: there is no weather model for SE/EE, the
cross-border features consume their total level, and holding them fixed
keeps the deployed change equal to the measured one.

FRESHNESS IS A SEPARATE AXIS, so this emits two candidates:

  --mode blind   refit on the current window with the CURRENT estimator
  --mode wfree   refit on the current window with WFREE_CAPW

Comparing shipped vs blind vs wfree separates retraining from the
estimator change. That matters because retraining alone was measured as
WORSE in 14 of 16 months, so a single bundled candidate could credit the
estimator with a freshness penalty or vice versa.

Writes CANDIDATES to output/ only. Production artifacts under
`custom_components/spot_price_predictor/data/` are never overwritten
here — promote deliberately after the harness agrees.

Run:  SPP_PRICE_WINDOW_START=2021-11-01 python studies/build_wfree_capw_artifacts.py --mode wfree
"""
from __future__ import annotations

import argparse
import importlib.util as _ilu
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
from exp_extra_features import build_dataframe          # noqa: E402
from honest_horizon_study import sfit                   # noqa: E402
from lag_utils import lag_by_hours                      # noqa: E402
from v2510_layer3_ar_wind import fit_ar1                # noqa: E402

_spec = _ilu.spec_from_file_location(
    "peak_model_feasibility", REPO / "studies" / "peak_model_feasibility.py")
_pmf = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_pmf)
fit_gpd_pot = _pmf.fit_gpd_pot
hill_estimator = _pmf.hill_estimator

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

DATA = REPO / "custom_components" / "spot_price_predictor" / "data"
OUT = REPO / "output"
SHIPPED_SEASONAL = DATA / "seasonal_components_default.json"
SHIPPED_SPIKE = DATA / "spike_model_default.json"

FEATS = ["Y_fi_lag168", "is_workday", "Y_sigmoid_wind_rho",
         "Y_solar_effective", "Y_temp",
         "Y_se1_lag168", "Y_se3_lag168", "Y_ee_lag168", "is_holiday"]
LAG = 168
PHYS_DEPTH = ("P_hour", "P_week")
PHYS_SMOOTH = {"P_week": 7}
NON_POSITIVE = ("Y_solar_effective", "Y_sigmoid_wind_rho")
FI_TRAIN_FROM = pd.Timestamp("2023-01-01", tz="UTC")
STC_IRRADIANCE_W_M2 = 1000.0
MAX_BACKFIT = 10
BACKFIT_TOL = 0.1


def snapshot_id() -> str:
    mf = REPO / "data_store" / "manifest.json"
    if mf.exists():
        return json.loads(mf.read_text()).get("snapshot_id", "unknown")
    return "no-data-store"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("blind", "wfree"), required=True)
    args = ap.parse_args()
    wfree = args.mode == "wfree"

    want = "2021-11-01"
    if os.environ.get("SPP_PRICE_WINDOW_START") != want:
        print(f"ERROR: set SPP_PRICE_WINDOW_START={want}, or the frame is "
              "pre-truncated and the L1 window is not what you think.")
        raise SystemExit(2)

    df = build_dataframe()
    idx = df.index
    n = len(df)
    ts = pd.DatetimeIndex(idx, tz="UTC").values
    years = pd.DatetimeIndex(idx).year.values
    print(f"  frame {idx[0].date()} .. {idx[-1].date()}  ({n:,} rows)")

    # ---- capacity-aware physics series -----------------------------
    wcap = df["wind_capacity_mw"].values
    scap = df["solar_capacity_mw"].values
    wr = df["sigmoid_wind_rho"].values
    se = df["solar_effective"].values
    if wfree:
        wr_use = wr * (wcap / 1000.0)
        se_use = (se / STC_IRRADIANCE_W_M2) * (scap / 1000.0)
        print(f"  capacity-scaled: wind {np.nanmin(wr_use):.3f}.."
              f"{np.nanmax(wr_use):.3f} GW   solar "
              f"{np.nanmin(se_use):.3f}..{np.nanmax(se_use):.3f} GW")
    else:
        wr_use, se_use = wr, se

    # Train-time reference, for the runtime fallback when a capacity
    # fetch fails. The LAST observed value, because capacity is a step
    # series that only grows.
    cap_ref = {"wind_mw": float(pd.Series(wcap, index=idx).ffill().iloc[-1]),
               "solar_mw": float(pd.Series(scap, index=idx).ffill().iloc[-1])}
    print(f"  capacity_reference: {cap_ref}")

    phys: dict = {}
    for name, series in (("sigmoid_wind_rho", wr_use),
                         ("solar_effective", se_use)):
        comp = sd.fit_components(series, ts, depth=PHYS_DEPTH,
                                 smooth=PHYS_SMOOTH)
        phys[name] = comp
        df[f"Y_{name}"] = series - sd.compute_seasonal_part(ts, comp)

    # ---- fixed non-FI features -------------------------------------
    loc = pd.DatetimeIndex(idx).tz_convert("Europe/Helsinki")
    hol = build_holiday_set(2021, 2028)
    df["is_holiday"] = np.array(
        [1.0 if d.strftime("%Y-%m-%d") in hol else 0.0 for d in loc])
    df["is_workday"] = ((loc.weekday < 5)
                        & (df["is_holiday"].values == 0)).astype(float)
    for z in ("se1", "se3", "ee"):
        df[f"Y_{z}_lag168"] = np.nan_to_num(
            lag_by_hours(df[f"Y_{z}"], idx, LAG))

    fi = df["fi"].values
    fi_mask = np.asarray(idx >= FI_TRAIN_FROM)
    shipped_seasonal = json.loads(
        SHIPPED_SEASONAL.read_text(encoding="utf-8"))
    fi_depth = tuple(k for k in ("P_hour", "P_day", "P_week")
                     if k in shipped_seasonal["components"]["fi"])

    def fit_fi(target: np.ndarray) -> dict:
        """FI L1 on the FI training window only, shipped depth."""
        m = fi_mask & np.isfinite(target)
        return sd.fit_components(target[m], ts[m], depth=fi_depth)

    # ---- L1 <-> L2 backfitting (wfree only) ------------------------
    comp_fi = fit_fi(fi)
    seas = sd.compute_seasonal_part(ts, comp_fi)
    iters, delta = 0, 0.0
    if wfree:
        print("\n  backfitting L1 on weather-corrected prices:")
        for it in range(MAX_BACKFIT):
            Y = fi - seas
            df["Y_fi_lag168"] = np.nan_to_num(lag_by_hours(Y, idx, LAG))
            X = np.column_stack([np.ones(n)]
                                + [df[f].values for f in FEATS])
            ok = fi_mask & np.isfinite(X).all(1) & np.isfinite(Y)
            upper = {FEATS.index(f) + 1: 0.0 for f in NON_POSITIVE}
            cf = sfit(X[ok], Y[ok], 1.0, upper)
            # W is the capacity-aware weather contribution ONLY: wind,
            # solar, temperature. Not the neighbour lags (prices), not
            # the calendar flags, not the AR term.
            W = (cf[FEATS.index("Y_sigmoid_wind_rho") + 1]
                 * df["Y_sigmoid_wind_rho"].values
                 + cf[FEATS.index("Y_solar_effective") + 1]
                 * df["Y_solar_effective"].values
                 + cf[FEATS.index("Y_temp") + 1] * df["Y_temp"].values)
            comp_fi = fit_fi(fi - W)
            seas_new = sd.compute_seasonal_part(ts, comp_fi)
            delta = float(np.nanmax(np.abs(seas_new - seas)))
            seas = seas_new
            iters = it + 1
            print(f"    iter {iters}: max|dseas| = {delta:.4f} EUR/MWh"
                  f"   W sd = {np.nanstd(W):.2f}")
            if delta < BACKFIT_TOL:
                break
        if delta >= BACKFIT_TOL:
            print(f"  WARNING: did not converge in {MAX_BACKFIT} iterations "
                  f"(last delta {delta:.4f}); artifact NOT written")
            raise SystemExit(3)

    pw = np.asarray(comp_fi["P_week"], dtype=float)
    pw_old = np.asarray(shipped_seasonal["components"]["fi"]["P_week"],
                        dtype=float)
    print(f"\n  FI P_week: sd {pw.std():.2f} (shipped {pw_old.std():.2f}), "
          f"range [{pw.min():.1f}, {pw.max():.1f}]")

    # ---- final L2 / L3 / L4 on the new L1 --------------------------
    Y = fi - seas
    df["Y_fi_lag168"] = np.nan_to_num(lag_by_hours(Y, idx, LAG))
    X = np.column_stack([np.ones(n)] + [df[f].values for f in FEATS])
    ok = fi_mask & np.isfinite(X).all(1) & np.isfinite(Y)
    upper = {FEATS.index(f) + 1: 0.0 for f in NON_POSITIVE}
    coef = sfit(X[ok], Y[ok], 1.0, upper)
    print(f"\n  ridge on {int(ok.sum()):,} h:")
    for nm, c in zip(["intercept"] + FEATS, coef):
        print(f"    {nm:22s} {c:+12.5f}")

    eps = Y[ok] - X[ok] @ coef
    phi, _ = fit_ar1(eps)
    eta = np.empty_like(eps)
    eta[0] = eps[0]
    eta[1:] = eps[1:] - phi * eps[:-1]
    gpd = fit_gpd_pot(eta)
    right = gpd.get("right") if isinstance(gpd, dict) else None
    k_hill = max(50, len(eta) // 100)
    print(f"  phi = {phi:+.4f}   sigma(eta) = {eta.std():.2f}")

    # ---- seasonal artifact: replace ONLY components["fi"] ----------
    seasonal_out = json.loads(json.dumps(shipped_seasonal))  # deep copy
    seasonal_out["components"]["fi"] = comp_fi
    seasonal_out.setdefault("per_input_fit_window", {})["fi"] = [
        str(idx[fi_mask][0]), str(idx[fi_mask][-1])]
    seasonal_out["version"] = (
        f"{shipped_seasonal.get('version', 'v?')}+"
        f"{'wfree' if wfree else 'fresh'}")
    seasonal_out["notes"] = (
        ("FI P_week/P_hour/P_day refitted on WEATHER-CORRECTED prices "
         f"(L1<->L2 backfitting, {iters} iterations, final "
         f"max|dseas| {delta:.4f} EUR/MWh) with capacity-aware wind/solar "
         "terms. Every other input's components are byte-identical to the "
         "previous artifact: neighbours keep their full weather-dependent "
         "seasonality by design. Measured +8.54 % MAE, DM t +7.08."
         if wfree else
         "FI components refitted on the current window with the EXISTING "
         "capacity-blind estimator. Freshness-only control, to separate "
         "retraining from the estimator change.")
        + f" Produced by studies/build_wfree_capw_artifacts.py --mode "
          f"{args.mode}.")

    spike_out = {
        "version": f"v2.18.0/{'wfree-capw' if wfree else 'fresh-blind'}",
        "layer": "L4 GPD POT on FI post-AR residual",
        "ridge_features": FEATS,
        "ridge_coef": coef.tolist(),
        "ar1_phi": float(phi),
        "gpd_right": right if isinstance(right, dict) and "shape" in right
        else None,
        "hill_right_alpha": float(hill_estimator(eta, k=k_hill)),
        "hill_left_alpha": float(hill_estimator(-eta, k=k_hill)),
        "physics_seasonal": phys,
        "capacity_scaled": bool(wfree),
        "capacity_reference": cap_ref if wfree else None,
        "stats": {
            "n_train": int(ok.sum()),
            "eta_train_mean": float(eta.mean()),
            "eta_train_sigma": float(eta.std()),
            "backfit_iters": int(iters),
            "backfit_final_delta": float(delta),
        },
        "train_window": [str(idx[fi_mask][0]), str(idx[fi_mask][-1])],
        "data_store_snapshot": snapshot_id(),
        "notes": seasonal_out["notes"],
    }

    OUT.mkdir(parents=True, exist_ok=True)
    tag = "wfree_capw" if wfree else "fresh_blind"
    f1 = OUT / f"seasonal_components_{tag}.json"
    f2 = OUT / f"spike_model_{tag}.json"
    f1.write_text(json.dumps(seasonal_out, indent=2), encoding="utf-8")
    f2.write_text(json.dumps(spike_out, indent=2), encoding="utf-8")
    print(f"\n  -> {f1.relative_to(REPO)}")
    print(f"  -> {f2.relative_to(REPO)}")
    print("\n  CANDIDATES ONLY. Promote into "
          "custom_components/spot_price_predictor/data/ deliberately, "
          "after the harness agrees.")


if __name__ == "__main__":
    main()
