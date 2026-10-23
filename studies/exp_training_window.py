"""Does training on the full 4 years beat the 2023-01 cutoff?

The shipped L1 trains from 2023-01-01. `docs/BACKLOG.md` records why:
identical model, window start varied, 2022-06 -> MAE 32.40 / bias
+11.67; **2023-01 -> 26.86 / -3.92**; 2024-01 -> 29.83 / -6.85. More
data was a WORSE model, because 2022 is the gas-crisis regime and it
inflates the climatology. That entry ends "re-test when the crisis ages
out of the rolling window".

This is that re-test. The store now reaches 2022-10-17, so a literal
"last 4 years" window starts inside the crisis tail. Three more months
of post-crisis data have accumulated since the original measurement.

METHOD. Only the training start varies. Everything else is held fixed:
origin 06:00 UTC daily, 170 h horizon, L1 and L2 refit monthly on data
strictly before the scored month, the same nine shipped features, the
same sign constraints, identical scored rows across every variant. So
the deltas isolate the window, not the protocol.

CONFOUND, reported rather than hidden: a later start means both LESS
data and MORE RECENT data, and those pull in opposite directions. The
training-hours column makes the trade visible; a start later than
roughly 2025-01 leaves too little history to fit a 53-bin P_week at
all, which is a sample-size artifact rather than a regime finding.

Run:  python studies/exp_training_window.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
for p in (REPO, REPO / "studies", REPO / "custom_components" / "spot_price_predictor"):
    sys.path.insert(0, str(p))

import seasonal_decomposition as sd                     # noqa: E402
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
STARTS = ["2022-01-01", "2022-04-01", "2022-07-01", "2022-10-01",
          "2023-01-01", "2023-04-01", "2023-07-01", "2024-01-01",
          "2024-07-01", "2025-01-01"]


def main() -> None:
    import os
    # build_seasonal_components slices prices on PRICE_WINDOW_START, so
    # without the override the frame begins 2023-01-08 and EVERY variant
    # silently trains on the same data. That invalidated the 2026-10-17
    # run, which reported identical MAE for 2022-10 and 2023-01.
    want = "2021-11-01"
    if os.environ.get("SPP_PRICE_WINDOW_START") != want:
        print(f"ERROR: set SPP_PRICE_WINDOW_START={want} before running, "
              "or every window start measures the same training set.")
        raise SystemExit(2)
    df = build_dataframe()
    idx = df.index
    n = len(df)
    ts = pd.DatetimeIndex(idx, tz="UTC").values
    pos = {t: i for i, t in enumerate(idx)}

    loc = pd.DatetimeIndex(idx).tz_convert("Europe/Helsinki")
    hol = build_holiday_set(2022, 2028)
    is_hol = np.array([1.0 if d.strftime("%Y-%m-%d") in hol else 0.0
                       for d in loc])
    is_wd = (loc.weekday < 5).astype(float) * (1.0 - is_hol)
    fi = df["fi"].values
    wr = df["sigmoid_wind_rho"].values
    se = df["solar_effective"].values

    print(f"  data spans {idx[0].date()} .. {idx[-1].date()}")
    rows: list[pd.DataFrame] = []
    train_hours: dict[str, list[int]] = {s: [] for s in STARTS}

    for s in STARTS:
        t0 = pd.Timestamp(s, tz="UTC")
        for m0 in pd.date_range(EVAL_START, idx[-1], freq="MS", tz="UTC"):
            m1 = m0 + pd.offsets.MonthBegin(1)
            tr = np.asarray((idx < m0) & (idx >= t0))
            if tr.sum() < 3000:
                continue
            train_hours[s].append(int(tr.sum()))

            comp = sd.fit_components(
                fi[tr], ts[tr],
                depth=tuple(k for k in ("P_hour", "P_day", "P_week")
                            if k in SEASONAL_ARTIFACT["components"]["fi"]))
            seas = sd.compute_seasonal_part(ts, comp)
            Yfi = fi - seas
            lag = np.nan_to_num(lag_by_hours(Yfi, idx, 168))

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
            ok = tr & np.isfinite(X).all(1) & np.isfinite(Yfi)
            coef = sfit(X[ok], Yfi[ok], 1.0, {3: 0.0, 4: 0.0})

            for o in pd.date_range(m0, m1 - pd.Timedelta(hours=1), freq="D",
                                   tz="UTC"):
                o = o.replace(hour=ORIGIN_HOUR)
                if o not in pos:
                    continue
                i0 = pos[o]
                sl = np.arange(i0 + 1, i0 + 1 + HORIZON)
                if sl[-1] >= n:
                    continue
                pr = np.maximum(seas[sl] + X[sl] @ coef, -5.0)
                if not np.isfinite(pr).all():
                    continue
                rows.append(pd.DataFrame({
                    "start": s, "err": pr - fi[sl], "act": fi[sl],
                    "month": pd.DatetimeIndex(idx[sl]).tz_convert(
                        "Europe/Helsinki").strftime("%Y-%m")}))

    r = pd.concat(rows, ignore_index=True)
    # score every variant on the rows ALL of them produced
    counts = r.groupby("start").size()
    keep = counts.index[counts == counts.max()]
    r = r[r.start.isin(keep)]
    p90 = r[r.start == "2023-01-01"].act.quantile(0.90)
    ref = r[r.start == "2023-01-01"].err.abs().mean()

    print("\n" + "=" * 78)
    print("TRAINING-WINDOW START — only the start varies")
    print(f"eval {r.month.min()} .. {r.month.max()}   "
          f"{int((r.start == '2023-01-01').sum()):,} scored hours per variant")
    print("=" * 78)
    print(f"\n  {'start':12s} {'train h':>9s} {'MAE':>7s} {'bias':>7s} "
          f"{'p90+':>8s} {'vs 2023-01':>11s}")
    out = {}
    for s in STARTS:
        g = r[r.start == s]
        if g.empty:
            print(f"  {s:12s} {'—':>9s}   excluded (insufficient history)")
            continue
        mae = g.err.abs().mean()
        th = int(np.mean(train_hours[s])) if train_hours[s] else 0
        rec = {"mae": float(mae), "bias": float(g.err.mean()),
               "p90_mae": float(g.err[g.act >= p90].abs().mean()),
               "mean_train_hours": th,
               "vs_ref_pct": float(100 * (ref - mae) / ref)}
        out[s] = rec
        mark = "  <- shipped cutoff" if s == "2023-01-01" else ""
        print(f"  {s:12s} {th:9,d} {mae:7.2f} {rec['bias']:+7.2f} "
              f"{rec['p90_mae']:8.2f} {rec['vs_ref_pct']:+10.2f}%{mark}")

    best = min(out.items(), key=lambda kv: kv[1]["mae"])
    print(f"\n  best MAE: {best[0]} at {best[1]['mae']:.2f} "
          f"({best[1]['vs_ref_pct']:+.2f}% vs the shipped cutoff)")
    full = out.get("2022-10-17")
    if full:
        print(f"  full 4 years ({full['mean_train_hours']:,} h avg): "
              f"{full['vs_ref_pct']:+.2f}% vs 2023-01 — "
              f"{'BETTER' if full['vs_ref_pct'] > 0 else 'WORSE'}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    f = RESULTS / "exp_training_window.json"
    f.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n  -> {f.relative_to(REPO)}")


if __name__ == "__main__":
    main()
