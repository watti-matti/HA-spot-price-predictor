"""What does the model say for today and tomorrow, during the OL3 outage?

The data store ends 2026-10-17, so the current event is invisible to the
offline frame. Prices, neighbour prices and weather are all KEYLESS
(Sahkotin, elprisetjustnu, Elering, Open-Meteo), so this script fetches
them itself and extends the store in memory. It never writes to
`data_store/`, so the recorded baseline fingerprint stays valid.

The Fingrid series — nuclear availability and transfer capacity — DO need
`FINGRID_API_KEY` and are therefore not refreshed here. They are not
model inputs, so the forecast is unaffected; only the outage annotation
has to come from the user's own refresh.

PROTOCOL. Origin 06:00 UTC, which is before the 12:45 CET day-ahead gate,
so nothing published at the auction being forecast is visible. L1 and L2
are refit on data strictly before each origin day from 2023-01-01 — i.e.
the model gets the most generous possible version of itself, a fresh
retrain, rather than the frozen shipped artifact. The per-hour bias
corrector runs continuously from WARM_START so it reaches the origin in a
realistic state rather than cold.

Run:  SPP_PRICE_WINDOW_START=2021-11-01 python studies/exp_current_event_nowcast.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parent.parent
for p in (REPO, REPO / "studies", REPO / "custom_components" / "spot_price_predictor"):
    sys.path.insert(0, str(p))

import seasonal_decomposition as sd                     # noqa: E402
import solar_clear_sky as scs                           # noqa: E402
import price_floor as _pf                               # noqa: E402
from holidays import build_holiday_set                  # noqa: E402
from exp_extra_features import (SEASONAL_ARTIFACT, SOLAR_ARTIFACT,  # noqa: E402
                                OUTPUT_DIR, REPO_DATA)
from build_seasonal_components import load_weather_extended  # noqa: E402
from v2512_sigmoid_turbine_curve import sigmoid_turbine_rho  # noqa: E402
from v2511_physics_features import solar_effective      # noqa: E402
from honest_horizon_study import sfit                   # noqa: E402
from lag_utils import lag_by_hours                      # noqa: E402
from src.data_sources import fetch_prices, fetch_neighbor_prices  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _load_bias_corrector():
    pkg = "spp_shim_nc"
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
CACHE = REPO / "studies" / ".cache"
TRAIN_FROM = pd.Timestamp("2023-01-01", tz="UTC")
WARM_START = pd.Timestamp("2026-06-01", tz="UTC")
FETCH_FROM = datetime(2026, 8, 1, tzinfo=timezone.utc)
HORIZON = 170
ORIGIN_HOUR = 6
FLOOR = -5.0
# Grid columns exist only to keep the inner join from truncating the
# frame; NONE of them is a model input, so carrying the last store value
# forward cannot change a single prediction.
GRID_COLS = ("nuclear_mw", "consumption_mw", "wind_forecast_mw",
             "solar_forecast_mw", "solar_capacity_mw", "wind_capacity_mw")


def fresh_prices(cfg, end: datetime) -> tuple[pd.Series, pd.DataFrame]:
    """Store parquets extended with a live keyless fetch (disk-cached)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    tag = end.strftime("%Y%m%d")
    fp, fn = CACHE / f"live_fi_{tag}.parquet", CACHE / f"live_nb_{tag}.parquet"
    if fp.exists() and fn.exists():
        print("  using cached live fetch")
        p_new = pd.read_parquet(fp)["price_eur_mwh"]
        nb_new = pd.read_parquet(fn)
    else:
        p_new = fetch_prices(cfg, FETCH_FROM, end)
        p_new.to_frame().to_parquet(fp)
        nb_new = pd.DataFrame(fetch_neighbor_prices(cfg, FETCH_FROM, end))
        nb_new.to_parquet(fn)

    p_old = pd.read_parquet(OUTPUT_DIR / "fi_prices.parquet")["price_eur_mwh"]
    nb_old = pd.read_parquet(OUTPUT_DIR / "fi_neighbor_prices.parquet")

    # Resample first: elprisetjustnu now serves 15-minute data, and the
    # store is hourly. Concatenating raw would interleave :15/:30/:45 rows
    # into an hourly index and every lag_by_hours lookup would miss.
    nb_new = nb_new.resample("1h").mean()
    nb_old = nb_old.resample("1h").mean()
    p_new = p_new.resample("1h").mean()
    p_old = p_old.resample("1h").mean()

    # Live values win on overlap — they are the published figures.
    p = pd.concat([p_old[p_old.index < p_new.index.min()], p_new]).sort_index()
    nb = pd.concat([nb_old[nb_old.index < nb_new.index.min()],
                    nb_new]).sort_index()
    return p.rename("fi"), nb


def main() -> None:
    want = "2021-11-01"
    if os.environ.get("SPP_PRICE_WINDOW_START") != want:
        print(f"ERROR: set SPP_PRICE_WINDOW_START={want}.")
        raise SystemExit(2)

    cfg = yaml.safe_load(
        (REPO / "config" / "regions" / "finland.yaml").read_text(
            encoding="utf-8"))
    now = pd.Timestamp.now(tz="UTC")
    end = (now.floor("D") + pd.Timedelta(days=3)).to_pydatetime()

    p, nb = fresh_prices(cfg, end)
    print(f"  FI prices  {p.index.min()} .. {p.index.max()}")
    print(f"  neighbours {nb.index.min()} .. {nb.index.max()}")

    sites = cfg["weather_source"]["locations"]
    wea = load_weather_extended(pd.Timestamp("2018-01-01", tz="UTC"),
                                pd.Timestamp(end), sites)
    print(f"  weather    {min(s.index.min() for s in wea.values())} .. "
          f"{max(s.index.max() for s in wea.values())}")

    inputs: dict[str, pd.Series] = {"fi": p}
    for k in ("se1", "se3", "ee"):
        inputs[k] = nb[k].rename(k)
    inputs.update(wea)

    # Clear-sky GHI proxy, same as build_dataframe.
    ws_idx = None
    for s in wea.values():
        ws_idx = s.index if ws_idx is None else ws_idx.intersection(s.index)
    ghi = np.zeros(len(ws_idx))
    wt = 0.0
    for site in SOLAR_ARTIFACT["sites"]:
        sw = float(site.get("solar_weight", 0.0))
        if sw <= 0:
            continue
        ghi += sw * scs.clear_sky_series(
            ws_idx.values, lat_deg=float(site["lat"]),
            lon_deg=float(site["lon"]),
            model=SOLAR_ARTIFACT["clear_sky_model"])
        wt += sw
    inputs["ghi_cs"] = pd.Series(ghi / wt if wt else ghi, index=ws_idx)

    common = None
    for s in inputs.values():
        common = s.index if common is None else common.intersection(s.index)
    common = common[common >= pd.Timestamp("2021-11-01", tz="UTC")]
    frame = {k: s.reindex(common) for k, s in inputs.items()}

    grid = pd.read_parquet(OUTPUT_DIR / "fi_grid_data.parquet")
    for c in GRID_COLS:
        frame[c] = grid[c].reindex(common).ffill().bfill()

    df = pd.DataFrame(frame)
    before = len(df)
    df = df.dropna()
    idx = df.index
    n = len(df)
    print(f"  frame {idx[0]} .. {idx[-1]}  ({n:,} rows, dropped "
          f"{before - n})")

    ts = pd.DatetimeIndex(idx, tz="UTC").values
    pos = {t: i for i, t in enumerate(idx)}
    loc = pd.DatetimeIndex(idx).tz_convert("Europe/Helsinki")
    hol = build_holiday_set(2021, 2028)
    is_hol = np.array([1.0 if d.strftime("%Y-%m-%d") in hol else 0.0
                       for d in loc])
    is_wd = (loc.weekday < 5).astype(float) * (1.0 - is_hol)
    fi = df["fi"].values
    utc_hour = pd.DatetimeIndex(idx).hour.values

    wr = sigmoid_turbine_rho(df["wind"].values, df["temp"].values)
    sev = solar_effective(df["solar"].values, df["temp"].values)

    corrector = PerHourBiasCorrector()
    # See exp_outage_response: pairs wait until their hour has elapsed,
    # and only the freshest 24 h are enqueued, so the corrector never
    # learns from a future it could not have seen.
    pending: list[tuple[pd.Timestamp, float, int, float]] = []
    records: list[pd.DataFrame] = []
    coef_last = None
    # The last origin that is a genuine FORECAST. At 06:00 UTC on day D
    # the day-ahead auction for D+1 has not cleared (gate 12:45 CET), so
    # D+1 is unknown — but day D itself was published yesterday. Running
    # an origin on D+1 would "forecast" prices already in the frame.
    last_origin = (now.floor("D") + pd.Timedelta(hours=ORIGIN_HOUR))
    if now < last_origin:
        last_origin -= pd.Timedelta(days=1)

    # Refit monthly, exactly as the harness studies do; the final pass
    # covers the current month and produces the live origins.
    for m0 in pd.date_range(WARM_START, idx[-1], freq="MS", tz="UTC"):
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
        coef_last = coef

        for o in pd.date_range(m0, m1 - pd.Timedelta(hours=1), freq="D",
                               tz="UTC"):
            o = o.replace(hour=ORIGIN_HOUR)
            if o not in pos or o > last_origin:
                continue
            i0 = pos[o]
            sl = np.arange(i0 + 1, min(i0 + 1 + HORIZON, n))
            if len(sl) == 0:
                continue
            pr = _pf.apply_floor(seas[sl] + X[sl] @ coef, floor=FLOOR)
            raw = pr.copy()
            keep = []
            for tt, q, hh, a in pending:
                if tt <= o:
                    corrector.update(float(q), float(a), int(hh))
                else:
                    keep.append((tt, q, hh, a))
            pending = keep
            pr = np.array([corrector.correct(q, int(hh))
                           for q, hh in zip(pr, utc_hour[sl])])
            for tt, q, hh, a in zip(idx[sl][:24], pr[:24],
                                    utc_hour[sl][:24], fi[sl][:24]):
                if np.isfinite(a):
                    pending.append((tt, float(q), int(hh), float(a)))
            records.append(pd.DataFrame({
                "origin": o, "t": idx[sl], "raw": raw, "pred": pr,
                "act": fi[sl], "lag168": lag[sl],
                "lead_h": np.arange(1, len(sl) + 1)}))

    r = pd.concat(records, ignore_index=True)
    out: dict = {}

    print("\n  shipped-equivalent L2 coefficients from the final refit:")
    for nm, c in zip(("intercept", "Y_fi_lag168", "is_workday",
                      "Y_sigmoid_wind_rho", "Y_solar_effective", "Y_temp",
                      "Y_se1_lag168", "Y_se3_lag168", "Y_ee_lag168",
                      "is_holiday"), coef_last):
        print(f"    {nm:20s} {c:+10.4f}")
    out["coef"] = {nm: float(c) for nm, c in zip(
        ("intercept", "Y_fi_lag168", "is_workday", "Y_sigmoid_wind_rho",
         "Y_solar_effective", "Y_temp", "Y_se1_lag168", "Y_se3_lag168",
         "Y_ee_lag168", "is_holiday"), coef_last)}

    # ---- the latest origin: today and tomorrow -------------------
    last_origin = r.origin.max()
    g = r[r.origin == last_origin].copy()
    g["local"] = pd.DatetimeIndex(g.t).tz_convert("Europe/Helsinki")
    print("\n" + "=" * 78)
    print(f"LATEST ORIGIN {last_origin:%Y-%m-%d %H:%M} UTC — what the model "
          "says now")
    print("=" * 78)
    scored = g[np.isfinite(g.act)]
    print(f"\n  {len(scored)} of {len(g)} forecast hours already have a "
          "published price")
    print(f"\n  {'local hour':17s} {'fcst':>8s} {'pre-corr':>9s} "
          f"{'actual':>8s} {'error':>8s} {'lag168':>8s}")
    for _, row in g.iterrows():
        a = row.act
        e = row.pred - a if np.isfinite(a) else np.nan
        print(f"  {row.local:%Y-%m-%d %H:%M}  {row.pred:8.1f} "
              f"{row.raw:9.1f} "
              f"{(f'{a:8.1f}' if np.isfinite(a) else '       -')} "
              f"{(f'{e:+8.1f}' if np.isfinite(e) else '       -')} "
              f"{row.lag168:+8.1f}")
        if row.lead_h >= 48:
            break

    for lbl, day in (("today", (pd.Timestamp.now(tz='Europe/Helsinki')
                                .normalize())),
                     ("tomorrow", (pd.Timestamp.now(tz='Europe/Helsinki')
                                   .normalize() + pd.Timedelta(days=1)))):
        d = g[(g.local >= day) & (g.local < day + pd.Timedelta(days=1))]
        d = d[np.isfinite(d.act)]
        if d.empty:
            continue
        print(f"\n  {lbl} ({day:%Y-%m-%d} local, {len(d)} h): "
              f"forecast mean {d.pred.mean():7.1f}  actual mean "
              f"{d.act.mean():7.1f}  bias {d.pred.mean() - d.act.mean():+7.1f}"
              f"  MAE {np.abs(d.pred - d.act).mean():6.1f}")
        pk = d.nlargest(1, "act").iloc[0]
        print(f"    peak hour {pk.local:%H:%M}  actual {pk.act:.1f}  "
              f"forecast {pk.pred:.1f}  MISSED BY {pk.act - pk.pred:+.1f}")
        out[lbl] = {"date": str(day.date()), "hours": int(len(d)),
                    "pred_mean": float(d.pred.mean()),
                    "act_mean": float(d.act.mean()),
                    "mae": float(np.abs(d.pred - d.act).mean()),
                    "peak_actual": float(pk.act),
                    "peak_pred": float(pk.pred)}

    # ---- the whole outage span, D+1 only -------------------------
    print("\n" + "=" * 78)
    print("DAY-AHEAD (lead 1-30 h) THROUGH THE OUTAGE")
    print("=" * 78)
    da = r[(r.lead_h >= 1) & (r.lead_h <= 30) & np.isfinite(r.act)].copy()
    da["day"] = pd.DatetimeIndex(da.t).tz_convert(
        "Europe/Helsinki").normalize()
    dd = da.groupby("day").agg(hours=("act", "size"),
                               act=("act", "mean"), pred=("pred", "mean"),
                               mae=("act", "size"))
    dd["mae"] = da.groupby("day").apply(
        lambda s: float(np.abs(s.pred - s.act).mean()), include_groups=False)
    dd["bias"] = dd.pred - dd.act
    print(dd.tail(35).round(1).to_string())
    out["daily_day_ahead"] = json.loads(
        dd.tail(60).reset_index().to_json(orient="records", date_format="iso"))

    sel = dd.tail(30)
    print(f"\n  last 30 days, day-ahead lead: mean actual {sel.act.mean():.1f}"
          f"  mean forecast {sel.pred.mean():.1f}  bias "
          f"{sel.bias.mean():+.1f}  MAE {sel.mae.mean():.1f}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    f = RESULTS / "exp_current_event_nowcast.json"
    f.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"\n  -> {f.relative_to(REPO)}")


if __name__ == "__main__":
    main()
