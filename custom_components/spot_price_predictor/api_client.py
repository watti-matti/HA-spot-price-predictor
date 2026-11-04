"""Async API clients for external data sources."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from aiohttp import ClientSession

from .const import (
    API_SAHKOTIN,
    API_OPENMETEO_FORECAST,
    API_ELERING,
    API_ELPRISET,
    API_FINGRID,
    API_NORDPOOL_UMM,
    UMM_FUEL_TYPE_NUCLEAR,
    UMM_AREA_FINLAND,
    FINGRID_NUCLEAR,
    FINGRID_CONSUMPTION_FORECAST,
    FINGRID_WIND_FORECAST,
    FINGRID_SOLAR_FORECAST,
    FINGRID_WIND_CAPACITY,
    FINGRID_SOLAR_CAPACITY,
    FINGRID_MAX_VALUES,
    FINNISH_NUCLEAR_CAPACITY_MW,
    FINLAND_LOCATIONS,
    FORECAST_HOURS,
)

_LOGGER = logging.getLogger(__name__)


class ApiClientError(Exception):
    """Raised when an API call fails."""


class SpotPriceApiClient:
    """Async API client for all external data sources."""

    def __init__(self, session: ClientSession, fingrid_api_key: str | None = None) -> None:
        self._session = session
        self._fingrid_api_key = fingrid_api_key

    # ------------------------------------------------------------------
    # Open-Meteo weather forecast
    # ------------------------------------------------------------------

    async def fetch_weather(self) -> list[dict[str, float]]:
        """Fetch weather forecasts from Open-Meteo for all Finnish locations.

        Returns a list of dicts (one per hour) with keys:
        wind_weighted, solar_weighted, temp_weighted.
        """
        location_data: list[dict[str, list[float]]] = []

        for loc in FINLAND_LOCATIONS:
            params = {
                "latitude": loc["lat"],
                "longitude": loc["lon"],
                "hourly": "wind_speed_120m,global_tilted_irradiance_instant,temperature_2m",
                "wind_speed_unit": "ms",
                "tilt": 45,
                "forecast_days": 8,
                "timezone": "UTC",
            }
            try:
                async with self._session.get(API_OPENMETEO_FORECAST, params=params) as resp:
                    resp.raise_for_status()
                    data = await resp.json()
                    hourly = data.get("hourly", {})
                    location_data.append({
                        "wind": hourly.get("wind_speed_120m", []),
                        "solar": hourly.get("global_tilted_irradiance_instant", []),
                        "temp": hourly.get("temperature_2m", []),
                        "time": hourly.get("time", []),
                        "loc": loc,
                    })
            except Exception as err:
                _LOGGER.warning("Open-Meteo fetch failed for %s: %s", loc["name"], err)
                continue

        if not location_data:
            raise ApiClientError("Failed to fetch weather data from any location")

        # Compute weight sums for available locations (for normalization)
        wind_weight_sum = sum(ld["loc"]["wind_weight"] for ld in location_data)
        solar_weight_sum = sum(ld["loc"]["solar_weight"] for ld in location_data)
        temp_weight_sum = sum(ld["loc"]["temp_weight"] for ld in location_data)

        if len(location_data) < len(FINLAND_LOCATIONS):
            _LOGGER.warning(
                "Only %d/%d locations available, normalizing weights "
                "(wind=%.2f, solar=%.2f, temp=%.2f)",
                len(location_data), len(FINLAND_LOCATIONS),
                wind_weight_sum, solar_weight_sum, temp_weight_sum,
            )

        # Determine number of hours from shortest series
        n_hours = min(
            len(ld["wind"]) for ld in location_data
        )
        n_hours = min(n_hours, FORECAST_HOURS + 24)  # cap

        # Open-Meteo returns the hourly grid starting at 00:00 UTC of the
        # current day (timezone=UTC, no start_hour), NOT at the current
        # hour. Carry the per-hour timestamp so downstream code can align
        # the series to the forecast clock by time instead of by position
        # (avoids the now.hour-sized shift fixed in v2.11.5).
        ref_times = next(
            (ld["time"] for ld in location_data if ld.get("time")), [])

        result: list[dict[str, float]] = []
        for i in range(n_hours):
            wind_w = 0.0
            solar_w = 0.0
            temp_w = 0.0
            for ld in location_data:
                loc = ld["loc"]
                wind_val = ld["wind"][i] if i < len(ld["wind"]) else 0.0
                solar_val = ld["solar"][i] if i < len(ld["solar"]) else 0.0
                temp_val = ld["temp"][i] if i < len(ld["temp"]) else 0.0
                # Handle None values from API
                if wind_val is None:
                    wind_val = 0.0
                if solar_val is None:
                    solar_val = 0.0
                if temp_val is None:
                    temp_val = 0.0
                wind_w += wind_val * loc["wind_weight"]
                solar_w += solar_val * loc["solar_weight"]
                temp_w += temp_val * loc["temp_weight"]

            # Normalize: divide by available weight sum so result is a
            # proper weighted average regardless of how many locations succeeded
            row: dict[str, Any] = {
                "wind_weighted": wind_w / wind_weight_sum if wind_weight_sum > 0 else 0.0,
                "solar_weighted": solar_w / solar_weight_sum if solar_weight_sum > 0 else 0.0,
                "temp_weighted": temp_w / temp_weight_sum if temp_weight_sum > 0 else 0.0,
            }
            if i < len(ref_times) and ref_times[i]:
                # Open-Meteo UTC string e.g. "2026-06-01T00:00"; normalise.
                ts = str(ref_times[i])
                row["timestamp"] = ts if ("+" in ts or ts.endswith("Z")) \
                    else ts + "+00:00"
            result.append(row)

        _LOGGER.info("Weather data: %d hours from %d/%d locations",
                      len(result), len(location_data), len(FINLAND_LOCATIONS))
        return result

    # ------------------------------------------------------------------
    # Sahkotin spot prices (Finland)
    # ------------------------------------------------------------------

    async def fetch_spot_prices(self) -> list[dict[str, Any]]:
        """Fetch Finnish spot prices from Sahkotin.

        Returns list of dicts with keys: timestamp (ISO), price_eur_mwh.
        """
        try:
            params = {"hours": 48}
            async with self._session.get(API_SAHKOTIN, params=params) as resp:
                resp.raise_for_status()
                data = await resp.json()
                prices = []
                if isinstance(data, dict) and "prices" in data:
                    raw = data["prices"]
                elif isinstance(data, list):
                    raw = data
                else:
                    raw = []
                for entry in raw:
                    prices.append({
                        "timestamp": entry.get("date") or entry.get("timestamp"),
                        "price_eur_mwh": float(entry.get("value", 0.0)),
                    })
                _LOGGER.info("Sahkotin: fetched %d price entries", len(prices))
                return prices
        except Exception as err:
            _LOGGER.error("Sahkotin fetch failed: %s", err)
            raise ApiClientError(f"Sahkotin: {err}") from err

    async def fetch_spot_prices_historical(self, days: int = 2) -> list[dict[str, Any]]:
        """Fetch past N days + today of Finnish spot prices from Sahkotin.

        Uses start/end parameters (hours= is forward-looking only).
        Includes today since Nordpool day-ahead prices are known.
        Returns list of dicts with keys: timestamp (ISO), price_eur_mwh.
        """
        try:
            from datetime import datetime, timedelta, timezone
            # End = tomorrow 00:00 to include all of today's known prices
            end = (datetime.now(timezone.utc) + timedelta(days=1)).strftime(
                "%Y-%m-%dT00:00:00.000Z")
            start = (datetime.now(timezone.utc) - timedelta(days=days)).strftime(
                "%Y-%m-%dT00:00:00.000Z")
            params = {"start": start, "end": end}
            async with self._session.get(API_SAHKOTIN, params=params) as resp:
                resp.raise_for_status()
                data = await resp.json()
                prices = []
                if isinstance(data, dict) and "prices" in data:
                    raw = data["prices"]
                elif isinstance(data, list):
                    raw = data
                else:
                    raw = []
                for entry in raw:
                    prices.append({
                        "timestamp": entry.get("date") or entry.get("timestamp"),
                        "price_eur_mwh": float(entry.get("value", 0.0)),
                    })
                _LOGGER.info("Sahkotin historical: fetched %d price entries (%d days)",
                             len(prices), days)
                return prices
        except Exception as err:
            _LOGGER.warning("Sahkotin historical fetch failed: %s", err)
            return []

    # ------------------------------------------------------------------
    # Cross-border prices: Elering (Estonia) and Elpriset (Sweden)
    # ------------------------------------------------------------------

    async def fetch_neighbor_prices(self) -> dict[str, list[dict[str, Any]]]:
        """Fetch cross-border neighbor prices.

        Returns dict with keys se1, se3, ee mapping to price lists.
        """
        result: dict[str, list[dict[str, Any]]] = {}
        now = datetime.now(timezone.utc)
        start = (now - timedelta(days=8)).strftime("%Y-%m-%d")
        end = (now + timedelta(days=2)).strftime("%Y-%m-%d")

        # Estonia via Elering
        try:
            params = {"start": f"{start}T00:00:00.000Z", "end": f"{end}T00:00:00.000Z"}
            async with self._session.get(API_ELERING, params=params) as resp:
                resp.raise_for_status()
                data = await resp.json()
                ee_data = data.get("data", {}).get("ee", [])
                result["ee"] = [
                    {"timestamp": e.get("timestamp"), "price_eur_mwh": float(e.get("price", 0.0))}
                    for e in ee_data
                ]
        except Exception as err:
            _LOGGER.warning("Elering fetch failed: %s", err)
            result["ee"] = []

        # Sweden SE1 and SE3 via elpriset
        for zone in ("SE1", "SE3"):
            key = zone.lower()
            try:
                prices_list: list[dict[str, Any]] = []
                # Fetch day by day for last 8 days
                for day_offset in range(-8, 2):
                    d = now + timedelta(days=day_offset)
                    url = f"{API_ELPRISET}/{d.strftime('%Y/%m-%d')}_{zone}.json"
                    try:
                        async with self._session.get(url) as resp:
                            if resp.status == 200:
                                data = await resp.json()
                                for entry in data:
                                    prices_list.append({
                                        "timestamp": entry.get("time_start"),
                                        "price_eur_mwh": float(entry.get("EUR_per_kWh", 0.0)) * 1000,
                                    })
                    except Exception:
                        continue
                result[key] = prices_list
            except Exception as err:
                _LOGGER.warning("Elpriset fetch failed for %s: %s", zone, err)
                result[key] = []

        _LOGGER.info(
            "Neighbor prices: EE=%d, SE1=%d, SE3=%d",
            len(result.get("ee", [])),
            len(result.get("se1", [])),
            len(result.get("se3", [])),
        )
        return result

    # ------------------------------------------------------------------
    # Fingrid nuclear/grid data
    # ------------------------------------------------------------------

    async def fetch_fingrid_data(self) -> dict[str, float]:
        """Fetch latest Fingrid nuclear production data.

        Returns normalized nuclear_mw (0-1) for nuclear_x_scarcity feature.
        """
        if not self._fingrid_api_key:
            return {}

        headers = {"x-api-key": self._fingrid_api_key}
        now = datetime.now(timezone.utc)
        start = (now - timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
        end = now.strftime("%Y-%m-%dT%H:%M:%SZ")

        result: dict[str, float] = {}
        try:
            url = f"{API_FINGRID}/{FINGRID_NUCLEAR}/data"
            params = {"startTime": start, "endTime": end, "format": "json",
                      "pageSize": 1, "sortOrder": "desc"}
            async with self._session.get(url, headers=headers, params=params) as resp:
                resp.raise_for_status()
                data = await resp.json()
                entries = data.get("data", [])
                if entries:
                    raw_val = float(entries[0].get("value", 0.0))
                    max_val = FINGRID_MAX_VALUES.get("nuclear_mw", 4372)
                    result["nuclear_mw"] = raw_val / max_val if max_val else 0.0
                else:
                    result["nuclear_mw"] = 0.0
        except Exception as err:
            _LOGGER.warning("Fingrid nuclear fetch failed: %s", err)
            result["nuclear_mw"] = 0.0

        # Installed wind / solar capacity, for the capacity-aware physics
        # features. Daily step series, so the newest value inside a wide
        # window is the current one.
        #
        # A FAILED FETCH MUST LEAVE THE KEY ABSENT, never set it to 0.0:
        # the pipeline falls back to the capacity baked into the artifact
        # at train time, which reproduces the trained scaling. A zero
        # would null the wind and solar terms entirely and read as "no
        # renewables installed".
        for key, dataset in (("wind_capacity_mw", FINGRID_WIND_CAPACITY),
                             ("solar_capacity_mw", FINGRID_SOLAR_CAPACITY)):
            try:
                url = f"{API_FINGRID}/{dataset}/data"
                params = {
                    "startTime": (now - timedelta(days=14)).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"),
                    "endTime": end, "format": "json",
                    "pageSize": 1, "sortOrder": "desc",
                }
                async with self._session.get(
                        url, headers=headers, params=params) as resp:
                    resp.raise_for_status()
                    entries = (await resp.json()).get("data", [])
                if entries:
                    val = float(entries[0].get("value", 0.0))
                    if val > 0.0:
                        result[key] = val
            except Exception as err:
                _LOGGER.warning("Fingrid %s fetch failed: %s — the pipeline "
                                "will use the artifact's train-time "
                                "capacity", key, err)

        _LOGGER.info("Fingrid nuclear_mw: %.3f  wind_cap: %s  solar_cap: %s",
                     result.get("nuclear_mw", 0.0),
                     result.get("wind_capacity_mw", "artifact"),
                     result.get("solar_capacity_mw", "artifact"))
        return result

    async def fetch_fingrid_forecasts(
        self, hours_ahead: int = FORECAST_HOURS,
    ) -> dict[str, list[dict[str, Any]]]:
        """v2.2: fetch day-ahead consumption / wind / solar generation
        forecasts for net-load feature construction.

        Returns a dict with one key per dataset; each value is a list of
        ``{"timestamp": ISO-8601 UTC, "value_mw": float}`` records,
        resampled to hourly mean. Empty dict if no Fingrid key.

        Three datasets:
            consumption_mw     — Fingrid 165 (day-ahead consumption forecast)
            wind_forecast_mw   — Fingrid 246 (day-ahead wind generation forecast)
            solar_forecast_mw  — Fingrid 247 (day-ahead solar generation forecast)

        Sub-hourly samples are aggregated to hourly mean. Hour timestamps
        are aligned to the top of the hour (UTC). The integration
        coordinator re-uses these for every forecast hour by lookup.

        The empirical study (`studies/fingrid_netload_study.py`) showed
        net_load = consumption - wind - solar - nuclear has cor 0.80 with
        FI prices and explains 46 % of the AR(2) baseline residual
        variance — strongest single feature improvement measured.
        """
        if not self._fingrid_api_key:
            return {}

        headers = {"x-api-key": self._fingrid_api_key}
        now = datetime.now(timezone.utc)
        # Pull a slightly wider window than FORECAST_HOURS so resampling
        # doesn't lose the trailing hour.
        start = now.strftime("%Y-%m-%dT%H:%M:%SZ")
        end = (now + timedelta(hours=hours_ahead + 6)).strftime(
            "%Y-%m-%dT%H:%M:%SZ")

        out: dict[str, list[dict[str, Any]]] = {}
        datasets = {
            "consumption_mw":    FINGRID_CONSUMPTION_FORECAST,
            "wind_forecast_mw":  FINGRID_WIND_FORECAST,
            "solar_forecast_mw": FINGRID_SOLAR_FORECAST,
        }
        for name, ds_id in datasets.items():
            url = f"{API_FINGRID}/{ds_id}/data"
            params = {
                "startTime": start, "endTime": end,
                "format": "json", "pageSize": 5000,
            }
            try:
                async with self._session.get(
                    url, headers=headers, params=params,
                ) as resp:
                    if resp.status == 429:
                        _LOGGER.info(
                            "Fingrid %s rate-limited; will retry next cycle",
                            name)
                        continue
                    if resp.status != 200:
                        _LOGGER.warning(
                            "Fingrid %s HTTP %d", name, resp.status)
                        continue
                    data = await resp.json()
            except Exception as err:
                _LOGGER.warning("Fingrid %s fetch failed: %s", name, err)
                continue

            entries = data.get("data") if isinstance(data, dict) else data
            if not entries:
                continue

            # Resample sub-hourly entries to hourly mean
            buckets: dict[str, list[float]] = {}
            for entry in entries:
                ts_str = entry.get("startTime")
                if not ts_str:
                    continue
                try:
                    val = float(entry.get("value", 0.0))
                except (TypeError, ValueError):
                    continue
                # Hour key: drop minutes/seconds
                hour_key = ts_str[:13] + ":00:00Z"
                buckets.setdefault(hour_key, []).append(val)

            hourly: list[dict[str, Any]] = []
            for hour_key in sorted(buckets.keys()):
                vals = buckets[hour_key]
                hourly.append({
                    "timestamp": hour_key,
                    "value_mw": sum(vals) / len(vals),
                })
            out[name] = hourly
            _LOGGER.info("Fingrid %s: %d hourly buckets", name, len(hourly))

        return out

    async def validate_fingrid_key(self) -> bool:
        """Validate Fingrid API key by making a test request."""
        if not self._fingrid_api_key:
            return False
        try:
            headers = {"x-api-key": self._fingrid_api_key}
            url = f"{API_FINGRID}/{FINGRID_NUCLEAR}/data"
            params = {"format": "json", "pageSize": 1}
            async with self._session.get(url, headers=headers, params=params) as resp:
                return resp.status == 200
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Utility: compute rolling spread for cross-border prices
    # ------------------------------------------------------------------

    @staticmethod
    def compute_rolling_spreads(
        fi_prices: list[dict[str, Any]],
        neighbor_prices: dict[str, list[dict[str, Any]]],
    ) -> dict[str, float]:
        """Compute 7-day rolling mean spread (FI - neighbor) for each zone.

        Returns a dict with keys se1, se3, ee mapping to average spread values.
        Uses only simple averaging of available overlapping hours.
        """
        # Build FI price lookup by hour
        fi_lookup: dict[str, float] = {}
        for p in fi_prices:
            ts = p.get("timestamp", "")
            if ts:
                key = ts[:13]  # YYYY-MM-DDTHH
                fi_lookup[key] = p["price_eur_mwh"]

        result: dict[str, float] = {}
        for zone, prices in neighbor_prices.items():
            spreads: list[float] = []
            for p in prices:
                ts = p.get("timestamp", "")
                if ts:
                    key = ts[:13]
                    if key in fi_lookup:
                        spreads.append(fi_lookup[key] - p["price_eur_mwh"])
            if spreads:
                result[zone] = sum(spreads) / len(spreads)
            else:
                result[zone] = 0.0

        return result

    # ------------------------------------------------------------------
    # Nord Pool UMM: nuclear outage schedule (public, no key required)
    # ------------------------------------------------------------------

    async def fetch_nuclear_outage_schedule(self) -> list[dict[str, Any]]:
        """Fetch planned nuclear outages from Nord Pool UMM (public API).

        Returns list of outage dicts with keys:
            plant: str (unit name, e.g. "Olkiluoto 2")
            installed_mw: float (nominal capacity)
            periods: list of {start: str, end: str, unavailable_mw: float,
                              available_mw: float}
        """
        try:
            async with self._session.get(
                API_NORDPOOL_UMM,
                headers={"Accept": "application/json"},
                timeout=30,
            ) as resp:
                if resp.status != 200:
                    _LOGGER.warning("Nord Pool UMM HTTP %d", resp.status)
                    return []
                data = await resp.json()
        except Exception as err:
            _LOGGER.warning("Nord Pool UMM fetch error: %s", err)
            return []

        outages: list[dict[str, Any]] = []
        for item in data.get("items", []):
            # Only active messages (eventStatus 1)
            if item.get("eventStatus") != 1:
                continue
            for pu in item.get("productionUnits", []):
                if (pu.get("areaName") != UMM_AREA_FINLAND
                        or pu.get("fuelType") != UMM_FUEL_TYPE_NUCLEAR):
                    continue
                periods = []
                for tp in pu.get("timePeriods", []):
                    periods.append({
                        "start": tp.get("eventStart", ""),
                        "end": tp.get("eventStop", ""),
                        "unavailable_mw": tp.get("unavailableCapacity", 0),
                        "available_mw": tp.get("availableCapacity", 0),
                    })
                if periods:
                    outages.append({
                        "plant": pu.get("name", ""),
                        "installed_mw": pu.get("installedCapacity", 0),
                        "periods": periods,
                    })

        _LOGGER.info("Nord Pool UMM: %d Finnish nuclear outage entries", len(outages))
        return outages

    @staticmethod
    def compute_hourly_nuclear_mw(
        current_nuclear_mw: float,
        outage_schedule: list[dict[str, Any]],
        start_utc: datetime,
        hours: int,
    ) -> list[float]:
        """Compute per-hour normalized nuclear_mw from outage schedule.

        Args:
            current_nuclear_mw: Latest nuclear_mw from Fingrid (normalized 0-1).
            outage_schedule: Outage entries from fetch_nuclear_outage_schedule().
            start_utc: Forecast start time (UTC).
            hours: Number of forecast hours.

        Returns:
            List of normalized nuclear_mw values (0-1), one per hour.
        """
        max_mw = FINGRID_MAX_VALUES["nuclear_mw"]

        # Pre-parse outage periods into (start_dt, end_dt, unavailable_mw) tuples
        parsed_periods: list[tuple[datetime, datetime, float]] = []
        for entry in outage_schedule:
            for period in entry.get("periods", []):
                try:
                    start = datetime.fromisoformat(
                        period["start"].replace("Z", "+00:00"))
                    end = datetime.fromisoformat(
                        period["end"].replace("Z", "+00:00"))
                    parsed_periods.append((start, end, period["unavailable_mw"]))
                except (ValueError, KeyError):
                    continue

        if not parsed_periods:
            # No outages → use constant current value
            return [current_nuclear_mw] * hours

        # Current production in MW
        current_mw = current_nuclear_mw * max_mw

        result: list[float] = []
        for i in range(hours):
            hour_dt = start_utc + timedelta(hours=i)
            # Sum unavailable capacity for all active outage periods at this hour
            total_unavail = 0.0
            for p_start, p_end, unavail_mw in parsed_periods:
                if p_start <= hour_dt < p_end:
                    total_unavail += unavail_mw

            if total_unavail > 0:
                # Estimate available = total capacity - unavailable
                avail_mw = FINNISH_NUCLEAR_CAPACITY_MW - total_unavail
                normalized = max(0.0, min(1.0, avail_mw / max_mw))
            else:
                # No outage at this hour, use current production
                normalized = current_nuclear_mw

            result.append(normalized)

        return result
