"""Tests for the JAO Nordic flow-based capacity source.

The network calls are not exercised here; what is pinned is the parsing,
the sign convention, the timezone handling, and the agreement between
the region config and the store's column expectations.

The sign convention matters more than it looks. JAO publishes IMPORT
limits as negative net positions, and `honest_horizon_study.sfit`
records that a cross-border capacity term once fitted +1.397 where more
capacity must lower the price. A silent sign flip here would reproduce
that, so it is tested rather than trusted.
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.jao_flowbased import (  # noqa: E402
    EXCHANGE_MAP, FB_START, NET_POSITION_MAP, _utc,
    fetch_flowbased_capacity, parse_rows)


def _row(t: str, **vals):
    return {"id": 1, "dateTimeUtc": t, "lastModifiedOn": t, **vals}


def test_import_limit_sign_is_flipped_to_positive_capacity():
    """min_FI is a negative net position; the feature must be positive MW."""
    rows = [_row("2026-11-02T00:00:00Z", min_FI=-4107.0, max_FI=3920.0)]
    df = parse_rows(rows, NET_POSITION_MAP)
    assert df["fb_fi_max_import_mw"].iloc[0] == pytest.approx(4107.0)
    assert df["fb_fi_max_export_mw"].iloc[0] == pytest.approx(3920.0)


def test_fenno_skan_deration_is_preserved():
    """The 2026-11-02 step this source was adopted for: 1200 -> 400 MW."""
    rows = [_row("2026-11-02T05:00:00Z", max_SE3_FS=1200.0),
            _row("2026-11-02T06:00:00Z", max_SE3_FS=400.0)]
    df = parse_rows(rows, NET_POSITION_MAP)
    assert list(df["fb_atc_se3_fi_mw"]) == [1200.0, 400.0]


def test_quarter_hour_rows_are_averaged_to_hours():
    """Nordic MTU is 15 minutes since 2025; the store is hourly."""
    rows = [_row(f"2026-11-02T06:{m:02d}:00Z", max_SE3_FS=v)
            for m, v in ((0, 1200.0), (15, 1200.0), (30, 400.0), (45, 400.0))]
    df = parse_rows(rows, NET_POSITION_MAP)
    assert len(df) == 1
    assert df["fb_atc_se3_fi_mw"].iloc[0] == pytest.approx(800.0)


def test_absent_columns_are_skipped_not_invented():
    """A dataset that stops publishing a zone must yield no column, not
    a column of zeros — zero capacity is a total outage."""
    df = parse_rows([_row("2026-11-02T00:00:00Z", min_FI=-4000.0)],
                    NET_POSITION_MAP)
    assert "fb_fi_max_import_mw" in df.columns
    assert "fb_atc_se3_fi_mw" not in df.columns


def test_empty_and_malformed_input_give_empty_frames():
    assert parse_rows([], NET_POSITION_MAP).empty
    assert parse_rows([{"id": 1, "min_FI": -1.0}], NET_POSITION_MAP).empty


def test_index_is_utc():
    df = parse_rows([_row("2026-11-02T00:00:00Z", min_FI=-4000.0)],
                    NET_POSITION_MAP)
    assert str(df.index.tz) == "UTC"


def test_utc_accepts_naive_and_aware():
    """Regression: `pd.Timestamp(t, tz="UTC")` raises on an aware input,
    and `data_store.update` passes aware datetimes — that killed the
    first backfill run."""
    want = pd.Timestamp("2024-11-01", tz="UTC")
    assert _utc(datetime(2024, 11, 1)) == want
    assert _utc(datetime(2024, 11, 1, tzinfo=timezone.utc)) == want
    assert _utc(pd.Timestamp("2024-11-01")) == want


def test_window_entirely_before_go_live_is_a_quiet_noop(monkeypatch):
    """There is no flow-based domain before 2024-10-29, so an old window
    must not hit the network."""
    def explode(*a, **k):      # pragma: no cover - must not be reached
        raise AssertionError("fetcher hit the network before go-live")

    monkeypatch.setattr("src.jao_flowbased.requests.get", explode)
    cfg = yaml.safe_load(
        (REPO / "config" / "regions" / "finland.yaml").read_text(
            encoding="utf-8"))
    got = fetch_flowbased_capacity(
        cfg, datetime(2023, 1, 1, tzinfo=timezone.utc),
        datetime(2023, 6, 1, tzinfo=timezone.utc))
    assert got == {}


def test_no_config_block_means_no_fetch(monkeypatch):
    def explode(*a, **k):      # pragma: no cover
        raise AssertionError("fetcher ran without configuration")

    monkeypatch.setattr("src.jao_flowbased.requests.get", explode)
    assert fetch_flowbased_capacity(
        {}, datetime(2026, 1, 1, tzinfo=timezone.utc),
        datetime(2026, 1, 2, tzinfo=timezone.utc)) == {}


def test_go_live_constant_matches_published_history():
    """Probed 2026-11-04: 2024-10-28 returns empty, 2024-11-01 returns
    data. A wrong constant here would silently request nothing."""
    assert FB_START == pd.Timestamp("2024-11-01", tz="UTC")


def test_config_series_all_have_a_mapping():
    """A configured feature_name with no source column would be fetched
    forever and never appear."""
    cfg = yaml.safe_load(
        (REPO / "config" / "regions" / "finland.yaml").read_text(
            encoding="utf-8"))
    declared = {s["feature_name"]
                for s in cfg["flowbased_source"]["series"]}
    mapped = {d for d, _ in NET_POSITION_MAP.values()}
    mapped |= {d for d, _ in EXCHANGE_MAP.values()}
    assert declared <= mapped, f"unmapped: {declared - mapped}"


def test_store_registers_flowbased_in_its_own_parquet():
    """Not a grid column: flow-based history starts 2024-11 while the
    grid frame reaches 2021, and `build_dataframe` inner-joins then
    dropna()s — a short column there would truncate every study to two
    years."""
    from src.data_store import SOURCES, _expected_columns

    cfg = yaml.safe_load(
        (REPO / "config" / "regions" / "finland.yaml").read_text(
            encoding="utf-8"))
    assert "flowbased" in SOURCES
    assert SOURCES["flowbased"][0] != SOURCES["grid"][0]
    assert set(_expected_columns("flowbased", cfg)) == {
        s["feature_name"] for s in cfg["flowbased_source"]["series"]}
