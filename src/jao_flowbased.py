"""Transfer capacity as the Nord Pool day-ahead auction actually sees it.

THIS IS THE SOURCE THE MARKET CLEARS ON
---------------------------------------
Since Nordic flow-based market coupling went live on 2024-10-29, the
day-ahead auction is no longer constrained by per-border NTC. It is
constrained by the FLOW-BASED DOMAIN: critical network elements with
remaining available margins, plus per-bidding-zone net-position limits
and the HVDC virtual-zone limits. The Nordic RCC publishes all of it on
the JAO publication tool BEFORE the gate, because the market needs it to
clear.

So "there must be a capacity input, or the market could not work" is
exactly right, and four earlier attempts here failed only because they
looked for the pre-2024 SHAPE of that input:

  * Fingrid day-ahead NTC 24/25/26/27, 142-145  - ended 2024-10-29
  * Fingrid intraday 38/39/44/45                - post-auction, and
    Fingrid's own page warns of sign errors; 34 % of a reconstructed
    `import + free` ATC comes out negative
  * ENTSO-E A61                                 - the same dead NTC
  * Nord Pool UMM border figures                - contradicted by
    realised flow on ~100 % of days

WHAT THIS GIVES, verified against realised flow on 2026-11-02
-------------------------------------------------------------
`max_SE3_FS` (the Fenno-Skan virtual zone, i.e. the FI-SE3 HVDC link)
reads 1200 MW through 05:00 UTC and 400 MW from 06:00 onward. Realised
import on that border measured 1193 MW overnight and then pinned at
390-400 MW for fourteen hours. The published limit and the physical
outcome agree to the megawatt, and the step lands on the hour the FI
price went from 88 to 365 EUR/MWh.

`min_FI` is Finland's net-position floor, i.e. its maximum IMPORT across
all borders at once, and it moved -4107 -> -3294 MW at the same hour.
For a single-zone price model that is the better scalar than any one
border: under flow-based the binding constraint is on net position and
on CNECs, not on a border.

PROPERTIES
----------
  * keyless - no token, no registration
  * hourly to 2025, 15-minute after; resampled to hourly means here
  * history from 2024-11-01 (go-live). There is NO flow-based domain
    before that, so any feature built on it is undefined for the
    2023-01..2024-10 part of the training window. That is a real
    constraint on the measurement, not a gap to impute away.
  * at most 2 days per request, enforced server-side

Admissibility: the final domain for day D+1 is published on day D after
capacity calculation but around 10:00 CET, i.e. AFTER this project's
06:00 UTC forecast origin. So a strictly admissible feature uses the
last domain observable at the origin. Derations are sustained - the
Fenno-Skan restriction above held for weeks - so persistence captures
them from their second day, and the day-ahead-published variant is the
optimistic bound. Both are measured in
`studies/exp_flowbased_capacity_feature.py`.

Endpoint: https://publicationtool.jao.eu/nordic/api/data/<dataset>
Handbook: https://publicationtool.jao.eu/nordic/Nordic_PublicationHandbook
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta
from typing import Any

import pandas as pd
import requests

logger = logging.getLogger(__name__)

BASE_URL = "https://publicationtool.jao.eu/nordic/api/data"
MAX_DAYS = 2                 # server-enforced: "range exceeds 2 day(s)"
THROTTLE_S = 0.4
FB_START = pd.Timestamp("2024-11-01", tz="UTC")   # flow-based go-live

# Published column -> store column. Import limits are published as
# NEGATIVE net positions, so they are sign-flipped into positive
# "capacity to import" here; a feature whose sign flips silently is how
# the cross-border term once fitted +1.397 (see honest_horizon_study.sfit).
NET_POSITION_MAP = {
    "min_FI":      ("fb_fi_max_import_mw", -1.0),
    "max_FI":      ("fb_fi_max_export_mw", +1.0),
    "max_SE3_FS":  ("fb_atc_se3_fi_mw",    +1.0),   # Fenno-Skan (HVDC)
    "max_FI_FS":   ("fb_atc_fi_se3_mw",    +1.0),
    "max_FI_EL":   ("fb_atc_fi_ee_mw",     +1.0),   # EstLink
}
EXCHANGE_MAP = {
    "border_SE1_FI": ("fb_atc_se1_fi_mw", +1.0),
    "border_NO4_FI": ("fb_atc_no4_fi_mw", +1.0),
}


def _utc(t) -> pd.Timestamp:
    """Accept naive or tz-aware and return UTC.

    `data_store.update` passes tz-aware datetimes while ad-hoc callers
    often pass naive ones; `pd.Timestamp(t, tz="UTC")` raises on the
    former, which is how the first backfill attempt died.
    """
    ts = pd.Timestamp(t)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _get(dataset: str, start: datetime, end: datetime,
         session: Any | None = None) -> list[dict]:
    get = (session or requests).get
    params = {"FromUtc": pd.Timestamp(start).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "ToUtc": pd.Timestamp(end).strftime("%Y-%m-%dT%H:%M:%SZ")}
    headers = {"Accept": "application/json", "User-Agent": "spp-data-store"}
    for attempt in range(3):
        try:
            r = get(f"{BASE_URL}/{dataset}", params=params,
                    headers=headers, timeout=90)
            if r.status_code == 200:
                return r.json().get("data") or []
            # A 400 on an empty pre-go-live window is expected, not a fault.
            if r.status_code == 400:
                logger.debug("  JAO 400 for %s %s: %s", dataset,
                             params["FromUtc"], r.text[:120])
                return []
            logger.warning("  JAO HTTP %d for %s, retry %d/3",
                           r.status_code, dataset, attempt + 1)
        except requests.RequestException as e:
            logger.warning("  JAO request error: %s, retry %d/3",
                           e, attempt + 1)
        time.sleep(2 ** (attempt + 1))
    return []


def parse_rows(rows: list[dict], mapping: dict) -> pd.DataFrame:
    """Published rows -> hourly frame with store column names.

    Values are resampled to hourly MEANS so the 15-minute MTU and the
    older hourly rows land on one grid, matching the rest of the store.
    """
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    if "dateTimeUtc" not in df.columns:
        return pd.DataFrame()
    idx = pd.to_datetime(df["dateTimeUtc"], utc=True, format="mixed")
    out = {}
    for src, (dest, sign) in mapping.items():
        if src in df.columns:
            out[dest] = pd.to_numeric(df[src], errors="coerce") * sign
    if not out:
        return pd.DataFrame()
    frame = pd.DataFrame(out)
    frame.index = idx
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    return frame.resample("h").mean()


def fetch_flowbased_capacity(
    config: dict[str, Any],
    start: datetime,
    end: datetime,
    session: Any | None = None,
) -> dict[str, pd.Series]:
    """Flow-based capacity limits for the FI borders, hourly, in MW.

    Returns {} when the window lies entirely before flow-based go-live,
    so a short refresh of an old window is a quiet no-op.
    """
    block = config.get("flowbased_source")
    if not block:
        logger.info("No flowbased_source configured, skipping")
        return {}

    lo = max(_utc(start), FB_START)
    hi = _utc(end)
    if lo >= hi:
        logger.info("  Flow-based: window ends before go-live %s, skipping",
                    FB_START.date())
        return {}

    wanted = {b["feature_name"] for b in block.get("series", [])}
    datasets = (("maxNetPos", NET_POSITION_MAP),
                ("maxExchanges", EXCHANGE_MAP))
    collected: dict[str, list[pd.DataFrame]] = {}
    for dataset, mapping in datasets:
        use = {k: v for k, v in mapping.items() if v[0] in wanted}
        if not use:
            continue
        logger.info("Fetching JAO %s  %s .. %s", dataset, lo.date(), hi.date())
        chunk = lo
        parts: list[pd.DataFrame] = []
        while chunk < hi:
            chunk_end = min(chunk + timedelta(days=MAX_DAYS), hi)
            got = parse_rows(_get(dataset, chunk, chunk_end, session), use)
            if len(got):
                parts.append(got)
            chunk = chunk_end
            time.sleep(THROTTLE_S)
        if parts:
            collected[dataset] = parts
            logger.info("  %s: %d chunks", dataset, len(parts))

    out: dict[str, pd.Series] = {}
    for parts in collected.values():
        frame = pd.concat(parts)
        frame = frame[~frame.index.duplicated(keep="last")].sort_index()
        for col in frame.columns:
            s = frame[col].dropna()
            if len(s):
                out[col] = s
                logger.info("  %s: %d rows, range [%.0f, %.0f] MW",
                            col, len(s), s.min(), s.max())
    return out
