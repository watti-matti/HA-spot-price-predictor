"""Day-ahead available transfer capacity from ENTSO-E Transparency.

NOT WIRED INTO THE DATA STORE, and the reason is the point of this file.
----------------------------------------------------------------------
Per-border day-ahead NTC for FI<->SE **stopped existing** on
2024-10-29, the day Nordic flow-based market coupling went live. The
Nordic RCC states it plainly: "with the introduction of flow-based
methodology, the capacity is no longer described at the border level."
documentType A61 is that same quantity, so this client can only return
FI<->SE history up to 2024-10-29, plus FI<->EE up to 2026-09-29.

It is kept, with its tests, because A78 (unavailability of transmission
infrastructure) shares the request shape and the parser, and A78 does
have full history. If the border-capacity question is reopened, start
from here rather than from scratch — but read the measurements below
first, because three candidate sources have already been falsified.

WHY NOT FINGRID
---------------
Fingrid's day-ahead capacity datasets are gone. FI<->SE ended
2024-10-29 (datasets 24/25/26/27, and the planned series 142-145) and
FI<->EE ended 2026-10-18 (confirmed in the store: `ntc_ee_fi_da_mw`
stops there). What remains is INTRADAY capacity (38/44/39/45), which
Fingrid defines as free capacity *after* the day-ahead auction — a
consequence of the clearing rather than an input to it. Measured, it is
useless ex ante: corr +0.031 with congestion once lagged 24 h.

Reconstructing capacity as `realised import + remaining intraday` was
tried and REJECTED. 34 % of FI-SE3 hours come out negative, and clipping
at zero leaves a 1200 MW link with a median ATC of 0 through 2023-24
while it was actively importing, because the sign convention of the
intraday series is not stable across years.

ENTSO-E publishes the real quantity: article 11.1 "Forecasted Transfer
Capacities - Day Ahead", `documentType=A61` with
`contract_MarketAgreement.Type=A01`, per ORDERED pair of bidding zones,
published BEFORE the day-ahead gate. That is the number the bidders
themselves see, which is what makes it admissible for a market-follower
model rather than an anti-causal peek.

AND WHY NOT NORD POOL UMM EITHER (measured 2026-11-04)
------------------------------------------------------
UMMs are keyless, already fetched elsewhere in this repo, and the
Nordic RCC says border-level reductions are still published there for
HVDC outages. They still do not work as a capacity series:

  * direction. `name` "X -> Y" carries inAreaName=X, so most FI-SE3
    messages describe the EXPORT direction, not the import one that
    congests.
  * levels. Four messages overlap 2026-11-02 with availableCapacity
    0, 200, 300 and 400 MW. Every composition rule — min, max, latest
    published, installed minus summed unavailable — is CONTRADICTED by
    realised flow on ~100 % of days: the link carried 1194 MW on days
    UMM claimed 200 MW available. Mean |gap| 572-1127 MW.
  * state. "Any active restriction" covers 1052 of ~1050 hours in the
    test window, because one message runs 2026-05-03 to 2026-11-27, so
    it discriminates nothing.
  * onset. Of 11 observed low-import episodes, 8 have no UMM period
    starting within 36 h (most are FI exporting, not derated).

The messages carry the TSOs' own caveat: "our current tool for
estimating the impact on cross-zonal exchange ... is not yet optimized
for the flow-based capacity calculation process."

Fingrid's intraday headroom was tried as a binary saturation flag too:
lagged 24 h it gives precision 0.191 against a 0.152 base rate, a
1.26x lift, because saturation is almost always on (recall 0.86).

WHAT IS USED INSTEAD
--------------------
The admissible proxy that did measure up: the observed CONGESTION STATE
carried forward (FI priced above SE3), which at a 24 h lag gives
precision 0.454 against the same 0.152 base rate — a 3.0x lift — plus
ex-ante residual load and nuclear deficit (corr +0.351 with
congestion). That is what a market participant actually has at the
gate. See `studies/exp_transfer_capacity_feature.py`.

Endpoint reference: https://web-api.tp.entsoe.eu/api
"""

from __future__ import annotations

import logging
import os
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from typing import Any

import pandas as pd
import requests

logger = logging.getLogger(__name__)

BASE_URL = "https://web-api.tp.entsoe.eu/api"
MAX_DAYS = 180              # the platform rejects very long spans
THROTTLE_S = 1.0            # it rate-limits at 400 requests/minute

# Resolution codes that appear on A61 Periods. Nordic MTU moved to
# 15 minutes, so this is read from the document rather than assumed.
_STEP_MINUTES = {"PT15M": 15, "PT30M": 30, "PT60M": 60, "PT1H": 60}


def _strip_ns(tag: str) -> str:
    """`{urn:...}Point` -> `Point`.

    The A61 namespace URI carries a document version that changes
    between platform releases, so matching on it is a liability.
    """
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def parse_capacity_document(xml_text: str) -> pd.Series:
    """Parse an A61 Publication_MarketDocument into an hourly MW series.

    Each TimeSeries holds Periods with a `resolution` and 1-based
    `position` offsets from `timeInterval/start`. The result is
    resampled to hourly means, matching the rest of the data store.

    An Acknowledgement_MarketDocument means "no data for this window",
    which is normal for a quiet border, so it yields an empty series
    rather than raising.
    """
    root = ET.fromstring(xml_text)
    if _strip_ns(root.tag).startswith("Acknowledgement"):
        return pd.Series(dtype=float)

    stamps: list[pd.Timestamp] = []
    values: list[float] = []

    for node in root.iter():
        if _strip_ns(node.tag) != "Period":
            continue
        start_txt = None
        res_txt = None
        for child in node:
            name = _strip_ns(child.tag)
            if name == "timeInterval":
                for gc in child:
                    if _strip_ns(gc.tag) == "start":
                        start_txt = (gc.text or "").strip()
            elif name == "resolution":
                res_txt = (child.text or "").strip()
        if not start_txt or res_txt not in _STEP_MINUTES:
            continue
        t0 = pd.Timestamp(start_txt)
        t0 = t0.tz_convert("UTC") if t0.tzinfo else t0.tz_localize("UTC")
        minutes = _STEP_MINUTES[res_txt]

        for child in node:
            if _strip_ns(child.tag) != "Point":
                continue
            pos = None
            qty = None
            for gc in child:
                name = _strip_ns(gc.tag)
                if name == "position":
                    pos = int((gc.text or "0").strip())
                elif name == "quantity":
                    qty = float((gc.text or "nan").strip())
            if pos is None or qty is None:
                continue
            stamps.append(t0 + pd.Timedelta(minutes=minutes * (pos - 1)))
            values.append(qty)

    if not stamps:
        return pd.Series(dtype=float)
    s = pd.Series(values, index=pd.DatetimeIndex(stamps, tz="UTC"))
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.resample("h").mean().dropna()


def fetch_pair(
    token: str,
    in_domain: str,
    out_domain: str,
    start: datetime,
    end: datetime,
    session: Any | None = None,
) -> pd.Series | None:
    """One ordered zone pair, chunked across the requested window.

    `in_domain` is the IMPORTING zone and `out_domain` the exporting
    one, which is the ENTSO-E convention and the opposite of what the
    names suggest on first reading.
    """
    get = (session or requests).get
    parts: list[pd.Series] = []
    chunk = start
    while chunk < end:
        chunk_end = min(chunk + timedelta(days=MAX_DAYS), end)
        params = {
            "securityToken": token,
            "documentType": "A61",
            "contract_MarketAgreement.Type": "A01",
            "in_Domain": in_domain,
            "out_Domain": out_domain,
            "periodStart": chunk.strftime("%Y%m%d%H%M"),
            "periodEnd": chunk_end.strftime("%Y%m%d%H%M"),
        }
        body: str | None = None
        for attempt in range(3):
            try:
                r = get(BASE_URL, params=params, timeout=90)
                if r.status_code == 200:
                    body = r.text
                    break
                # A 400 carrying a Reason is "no matching data", not a
                # fault — do not burn retries on it.
                if r.status_code == 400 and "matching data" in r.text:
                    break
                logger.warning("  ENTSO-E HTTP %d, retry %d/3",
                               r.status_code, attempt + 1)
            except requests.RequestException as e:
                logger.warning("  ENTSO-E request error: %s, retry %d/3",
                               e, attempt + 1)
            time.sleep(2 ** (attempt + 1))

        if body:
            try:
                got = parse_capacity_document(body)
                if len(got):
                    parts.append(got)
            except Exception as e:
                logger.warning("  ENTSO-E parse failed %s..%s: %s",
                               chunk.date(), chunk_end.date(), e)
        chunk = chunk_end
        time.sleep(THROTTLE_S)

    if not parts:
        return None
    s = pd.concat(parts)
    return s[~s.index.duplicated(keep="last")].sort_index()


def fetch_transfer_capacity(
    config: dict[str, Any],
    start: datetime,
    end: datetime,
    session: Any | None = None,
) -> dict[str, pd.Series]:
    """Day-ahead ATC in MW for every configured border direction.

    Returns {} when the token is absent, so a deployment without one is
    unaffected.
    """
    block = config.get("transfer_capacity_source")
    if not block:
        logger.info("No transfer_capacity_source configured, skipping")
        return {}

    env_key = block.get("env_key", "")
    token = os.environ.get(env_key, "").strip()
    if not token:
        logger.info("  Skipping day-ahead transfer capacity (no %s env var)",
                    env_key)
        return {}

    zones = block.get("zones", {})
    out: dict[str, pd.Series] = {}
    for border in block.get("borders", []):
        a, b = border["from"], border["to"]
        if a not in zones or b not in zones:
            logger.warning("  border %s->%s: zone EIC missing, skipped", a, b)
            continue
        logger.info("Fetching day-ahead ATC %s -> %s from ENTSO-E...", a, b)
        try:
            s = fetch_pair(token, zones[b], zones[a], start, end,
                           session=session)
        except Exception as e:
            logger.warning("  %s->%s fetch failed: %s, skipping", a, b, e)
            continue
        if s is None or not len(s):
            logger.warning("  %s->%s: no data returned", a, b)
            continue
        out[border["feature_name"]] = s
        logger.info("  %s: %d rows, range [%.0f, %.0f] MW",
                    border["feature_name"], len(s), s.min(), s.max())
    return out
