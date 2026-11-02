"""Tests for the ENTSO-E day-ahead transfer-capacity source.

The fetcher cannot be exercised without a security token, so what is
pinned here is everything that does NOT need the network: the A61
document parser, the no-token contract, and the agreement between the
region config and the data store's column expectations.

The parser is the risky part. It is fed documents whose namespace URI
carries a version that changes between platform releases, whose
resolution may be PT60M or PT15M (Nordic MTU moved to 15 minutes), and
which may be an Acknowledgement when a border reports nothing.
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

from src.entsoe_capacity import (  # noqa: E402
    fetch_transfer_capacity, parse_capacity_document)

NS = "urn:iec62325.351:tc57wg16:451-3:publicationdocument:7:3"


def _doc(resolution: str, start: str, quantities: list[float],
         namespace: str = NS) -> str:
    points = "".join(
        f"<Point><position>{i}</position>"
        f"<quantity>{q}</quantity></Point>"
        for i, q in enumerate(quantities, start=1))
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<Publication_MarketDocument xmlns="{namespace}">
  <mRID>abc</mRID>
  <TimeSeries>
    <mRID>1</mRID>
    <Period>
      <timeInterval><start>{start}</start><end>{start}</end></timeInterval>
      <resolution>{resolution}</resolution>
      {points}
    </Period>
  </TimeSeries>
</Publication_MarketDocument>"""


def test_parses_hourly_document():
    s = parse_capacity_document(
        _doc("PT60M", "2026-11-02T00:00Z", [1200.0, 1200.0, 400.0]))
    assert len(s) == 3
    assert str(s.index.tz) == "UTC"
    assert s.index[0] == pd.Timestamp("2026-11-02 00:00", tz="UTC")
    assert s.index[2] == pd.Timestamp("2026-11-02 02:00", tz="UTC")
    assert s.iloc[2] == pytest.approx(400.0)


def test_quarter_hour_resolution_is_averaged_to_hours():
    """Nordic MTU is 15 minutes; the store is hourly."""
    s = parse_capacity_document(
        _doc("PT15M", "2026-11-02T00:00Z",
             [1200.0, 1200.0, 800.0, 800.0,      # hour 0 -> mean 1000
              400.0, 400.0, 400.0, 400.0]))      # hour 1 -> mean 400
    assert len(s) == 2
    assert s.iloc[0] == pytest.approx(1000.0)
    assert s.iloc[1] == pytest.approx(400.0)


def test_namespace_version_change_does_not_break_parsing():
    """The URI version is not part of the contract we rely on."""
    other = "urn:iec62325.351:tc57wg16:451-3:publicationdocument:9:9"
    s = parse_capacity_document(
        _doc("PT60M", "2026-11-02T00:00Z", [500.0], namespace=other))
    assert len(s) == 1 and s.iloc[0] == pytest.approx(500.0)


def test_no_namespace_at_all_still_parses():
    xml = _doc("PT60M", "2026-11-02T00:00Z", [700.0]).replace(
        f' xmlns="{NS}"', "")
    s = parse_capacity_document(xml)
    assert len(s) == 1 and s.iloc[0] == pytest.approx(700.0)


def test_acknowledgement_means_no_data_not_an_error():
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Acknowledgement_MarketDocument xmlns="{NS}">
  <Reason><code>999</code><text>No matching data found</text></Reason>
</Acknowledgement_MarketDocument>"""
    s = parse_capacity_document(xml)
    assert len(s) == 0


def test_positions_are_one_based_offsets_not_row_order():
    """A gap in `position` must shift later points in TIME.

    Reading positions as row order instead would silently misplace every
    point after a gap — the same class of defect as the .shift(168) lag
    bug, which moved rows rather than hours.
    """
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Publication_MarketDocument xmlns="{NS}">
  <TimeSeries><Period>
    <timeInterval><start>2026-11-02T00:00Z</start>
      <end>2026-11-02T05:00Z</end></timeInterval>
    <resolution>PT60M</resolution>
    <Point><position>1</position><quantity>1200</quantity></Point>
    <Point><position>5</position><quantity>400</quantity></Point>
  </Period></TimeSeries>
</Publication_MarketDocument>"""
    s = parse_capacity_document(xml)
    assert list(s.index) == [pd.Timestamp("2026-11-02 00:00", tz="UTC"),
                             pd.Timestamp("2026-11-02 04:00", tz="UTC")]


def test_multiple_timeseries_are_concatenated():
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Publication_MarketDocument xmlns="{NS}">
  <TimeSeries><Period>
    <timeInterval><start>2026-11-02T00:00Z</start>
      <end>2026-11-02T01:00Z</end></timeInterval>
    <resolution>PT60M</resolution>
    <Point><position>1</position><quantity>1200</quantity></Point>
  </Period></TimeSeries>
  <TimeSeries><Period>
    <timeInterval><start>2026-11-03T00:00Z</start>
      <end>2026-11-03T01:00Z</end></timeInterval>
    <resolution>PT60M</resolution>
    <Point><position>1</position><quantity>400</quantity></Point>
  </Period></TimeSeries>
</Publication_MarketDocument>"""
    s = parse_capacity_document(xml)
    assert len(s) == 2
    assert s.loc[pd.Timestamp("2026-11-03 00:00", tz="UTC")] == pytest.approx(400.0)


def test_missing_token_skips_without_network(monkeypatch):
    """No token must be a quiet skip, not an exception or a request.

    This is the contract the Fingrid sources follow, and the reason a
    deployment without an ENTSO-E token is unaffected by this source.
    """
    monkeypatch.delenv("ENTSOE_API_TOKEN", raising=False)

    def explode(*a, **k):      # pragma: no cover - must not be reached
        raise AssertionError("fetcher hit the network without a token")

    cfg = yaml.safe_load(
        (REPO / "config" / "regions" / "finland.yaml").read_text(
            encoding="utf-8"))
    monkeypatch.setattr("src.entsoe_capacity.requests.get", explode)
    got = fetch_transfer_capacity(
        cfg, datetime(2026, 1, 1, tzinfo=timezone.utc),
        datetime(2026, 2, 1, tzinfo=timezone.utc))
    assert got == {}


def test_config_declares_both_directions_for_every_border():
    cfg = yaml.safe_load(
        (REPO / "config" / "regions" / "finland.yaml").read_text(
            encoding="utf-8"))
    block = cfg["transfer_capacity_source"]
    pairs = {(b["from"], b["to"]) for b in block["borders"]}
    for a, b in list(pairs):
        assert (b, a) in pairs, f"{a}->{b} has no reverse direction"
    # Every zone referenced by a border must have an EIC code, or the
    # border is silently skipped at fetch time.
    for b in block["borders"]:
        assert b["from"] in block["zones"]
        assert b["to"] in block["zones"]
    names = [b["feature_name"] for b in block["borders"]]
    assert len(names) == len(set(names)), "duplicate feature_name"


def test_eic_codes_are_plausible():
    """EIC codes are 16 characters. A wrong one returns an EMPTY
    document rather than an error, so a typo would look like a dead
    border forever."""
    cfg = yaml.safe_load(
        (REPO / "config" / "regions" / "finland.yaml").read_text(
            encoding="utf-8"))
    for zone, code in cfg["transfer_capacity_source"]["zones"].items():
        assert len(code) == 16, f"{zone}: {code!r} is {len(code)} chars"
        assert code.startswith("10Y"), f"{zone}: {code!r}"


def test_store_expects_the_configured_capacity_columns():
    """`_missing_ranges` compares time coverage only, so a newly
    configured column is never fetched unless the column check knows
    about it. That defect already cost a silent no-op refresh once."""
    from src.data_store import SOURCES, _expected_columns

    cfg = yaml.safe_load(
        (REPO / "config" / "regions" / "finland.yaml").read_text(
            encoding="utf-8"))
    assert "capacity" in SOURCES
    want = _expected_columns("capacity", cfg)
    assert set(want) == {b["feature_name"] for b
                         in cfg["transfer_capacity_source"]["borders"]}


def test_capacity_lives_in_its_own_parquet():
    """Not a column in the grid frame: `build_dataframe` inner-joins and
    dropna()s, so a half-covered capacity column there would truncate
    every study silently."""
    from src.data_store import SOURCES

    assert SOURCES["capacity"][0] != SOURCES["grid"][0]
    assert SOURCES["capacity"][0].endswith(".parquet")
