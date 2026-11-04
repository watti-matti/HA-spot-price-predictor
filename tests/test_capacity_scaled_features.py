"""Tests for the capacity-aware wind/solar physics features.

The risk being guarded is a train/serve mismatch. The coefficient is
fitted against a particular feature SCALE, so scaling at inference when
the artifact was trained blind — or failing to scale when it was trained
scaled — silently changes the forecast by a factor of the installed
capacity in GW. These tests pin the gate, the fallback and the legacy
path.

Why it matters numerically: installed wind grew +70.6 % and solar
+194.6 % across the training window, so a given power-curve fraction
meant 1.71x the megawatts by the end. A capacity of 9.5 GW means the
scaled feature is ~9.5x the blind one, so a mismatch is not a rounding
error.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
SPP = REPO / "custom_components" / "spot_price_predictor"

# `pipeline.py` uses `from . import ...`, so it has to be imported as a
# package member — same shim as tests/test_harness_production_parity.py.
_pkg = types.ModuleType("spp_capscale")
_pkg.__path__ = [str(SPP)]
sys.modules["spp_capscale"] = _pkg
for _m in ("seasonal_decomposition", "solar_clear_sky", "price_floor",
           "bias_corrector", "dtaci", "hourly_calibration", "pipeline"):
    _s = importlib.util.spec_from_file_location(
        f"spp_capscale.{_m}", SPP / f"{_m}.py")
    _mod = importlib.util.module_from_spec(_s)
    sys.modules[f"spp_capscale.{_m}"] = _mod
    _s.loader.exec_module(_mod)
pl = sys.modules["spp_capscale.pipeline"]

DATA = SPP / "data"


def _mk(tmp_path: Path, *, capacity_scaled: bool,
        capacity_reference: dict | None) -> Path:
    """A data dir with the shipped artifacts, spike flags overridden."""
    d = tmp_path / "data"
    d.mkdir(parents=True, exist_ok=True)
    for name in ("seasonal_components_default.json",
                 "spike_model_default.json",
                 "solar_submodel_default.json",
                 "model_coefs_default.json"):
        src = DATA / name
        if src.exists():
            (d / name).write_text(src.read_text(encoding="utf-8"),
                                  encoding="utf-8")
    spike = json.loads((d / "spike_model_default.json").read_text(
        encoding="utf-8"))
    spike["capacity_scaled"] = capacity_scaled
    spike["capacity_reference"] = capacity_reference
    (d / "spike_model_default.json").write_text(json.dumps(spike),
                                                encoding="utf-8")
    return d


def _pipe(tmp_path: Path, **kw) -> pl.Pipeline:
    d = _mk(tmp_path, **kw)
    return pl.Pipeline(d, tmp_path / "storage")


def test_scale_by_capacity_converts_fraction_to_gw():
    got = pl._scale_by_capacity(np.array([0.5, 1.0]),
                                np.array([9000.0, 9000.0]))
    assert got == pytest.approx([4.5, 9.0])


def test_legacy_artifact_is_untouched(tmp_path):
    """No `capacity_scaled` key -> exactly the previous behaviour.

    This is the migration guarantee: an installation running an older
    artifact must not change its forecast when this code lands.
    """
    p = _pipe(tmp_path, capacity_scaled=False, capacity_reference=None)
    assert p._capacity_scaled is False


def test_scaling_is_refused_without_a_usable_reference(tmp_path, caplog):
    """`capacity_scaled` with no reference has no safe fallback.

    Serving scaled features with nothing to fall back on would null the
    wind and solar terms the moment a Fingrid fetch failed, so the
    pipeline must refuse the scaling instead.
    """
    p = _pipe(tmp_path, capacity_scaled=True,
              capacity_reference={"wind_mw": 0.0, "solar_mw": 0.0})
    assert p._capacity_scaled is False


def test_reference_is_loaded_when_present(tmp_path):
    p = _pipe(tmp_path, capacity_scaled=True,
              capacity_reference={"wind_mw": 9552.57, "solar_mw": 2073.8})
    assert p._capacity_scaled is True
    assert p._capacity_ref["wind_mw"] == pytest.approx(9552.57)
    assert p._capacity_ref["solar_mw"] == pytest.approx(2073.8)


def _inputs(n: int = 48):
    t0 = np.datetime64("2026-11-10T00:00:00")
    ts = t0 + np.arange(n) * np.timedelta64(1, "h")
    rng = np.random.default_rng(7)
    return (ts, rng.uniform(2, 14, n), rng.uniform(0, 400, n),
            rng.uniform(-5, 12, n))


def test_missing_capacity_falls_back_to_the_reference_not_zero(tmp_path):
    """A failed capacity fetch must reproduce the trained scaling.

    `api_client.fetch_fingrid_data` deliberately omits the key rather
    than returning 0.0 for this reason; the pipeline side is pinned here.
    """
    ref = {"wind_mw": 9552.57, "solar_mw": 2073.8}
    p = _pipe(tmp_path, capacity_scaled=True, capacity_reference=ref)
    ts, wind, solar, temp = _inputs()
    lag = np.zeros(len(ts))

    none_given = p._build_features(ts, wind, solar, temp, lag)
    explicit = p._build_features(
        ts, wind, solar, temp, lag,
        wind_capacity_mw=np.full(len(ts), ref["wind_mw"]),
        solar_capacity_mw=np.full(len(ts), ref["solar_mw"]))
    assert none_given == pytest.approx(explicit)

    # NaN and non-positive values must also fall back, not propagate
    bad = p._build_features(
        ts, wind, solar, temp, lag,
        wind_capacity_mw=np.full(len(ts), np.nan),
        solar_capacity_mw=np.zeros(len(ts)))
    assert np.isfinite(bad).all()
    assert bad == pytest.approx(none_given)


def test_capacity_changes_the_design_matrix(tmp_path):
    """Sanity: the feature really does scale with capacity.

    If it did not, the whole change would be inert and the +6.10 %
    deployment result could not come from here.
    """
    p = _pipe(tmp_path, capacity_scaled=True,
              capacity_reference={"wind_mw": 9552.57, "solar_mw": 2073.8})
    ts, wind, solar, temp = _inputs()
    lag = np.zeros(len(ts))
    lo = p._build_features(ts, wind, solar, temp, lag,
                           wind_capacity_mw=np.full(len(ts), 5000.0),
                           solar_capacity_mw=np.full(len(ts), 700.0))
    hi = p._build_features(ts, wind, solar, temp, lag,
                           wind_capacity_mw=np.full(len(ts), 9500.0),
                           solar_capacity_mw=np.full(len(ts), 2000.0))
    assert not np.allclose(lo, hi)


def test_blind_artifact_ignores_capacity_arguments(tmp_path):
    """Passing capacity to a blind artifact must change nothing.

    Otherwise a coordinator that starts supplying capacity would
    silently rescale features for an artifact trained without it.
    """
    p = _pipe(tmp_path, capacity_scaled=False, capacity_reference=None)
    ts, wind, solar, temp = _inputs()
    lag = np.zeros(len(ts))
    a = p._build_features(ts, wind, solar, temp, lag)
    b = p._build_features(ts, wind, solar, temp, lag,
                          wind_capacity_mw=np.full(len(ts), 9500.0),
                          solar_capacity_mw=np.full(len(ts), 2000.0))
    assert a == pytest.approx(b)


def test_non_positive_clamp_still_applies(tmp_path):
    """Wind and PV are zero-marginal-cost, so their coefficients must
    stay <= 0 whatever the feature scale. Rescaling must not be a way to
    reintroduce the sign inversion."""
    p = _pipe(tmp_path, capacity_scaled=True,
              capacity_reference={"wind_mw": 9552.57, "solar_mw": 2073.8})
    for name in pl.NON_POSITIVE_FEATURES:
        if name in p._features:
            i = p._features.index(name)
            assert p._ridge_coef[i] <= 1e-12, f"{name} = {p._ridge_coef[i]}"


def test_runtime_fetches_the_capacity_datasets():
    """267/268 must be wired, or the runtime can only ever use the
    train-time reference and the feature stops tracking the build-out."""
    # `const.py` is read as a file: importing the package pulls in
    # `homeassistant`, which is not installed in the test environment.
    const_src = (SPP / "const.py").read_text(encoding="utf-8")
    assert "FINGRID_SOLAR_CAPACITY = 267" in const_src
    assert "FINGRID_WIND_CAPACITY = 268" in const_src
    api_src = (SPP / "api_client.py").read_text(encoding="utf-8")
    assert "FINGRID_WIND_CAPACITY" in api_src
    assert "FINGRID_SOLAR_CAPACITY" in api_src
    # A failed fetch must omit the key, never write 0.0 — the pipeline's
    # fallback to the train-time reference depends on absence.
    assert "will use the artifact's train-time" in api_src
