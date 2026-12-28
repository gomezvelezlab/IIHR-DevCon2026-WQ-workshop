import numpy as np
import pandas as pd
import pytest

from devcon2026.hydrology import HydrologyParameters, HydrologyStates, simulate
from devcon2026.hydrology.constants import SECONDS_PER_HOUR


def test_warm_hours_do_not_create_snow_or_melt() -> None:
    forcing = pd.DataFrame({
        "time": pd.date_range("2013-07-01", periods=24, freq="h", tz="UTC"),
        "temperature_2m_C": 30.0,
        "precipitation_mm": [1.0] + [0.0] * 23,
        "ref_et_mm_hr": 0.0,
    })
    params = HydrologyParameters(min_storage=0.0001)
    initial = HydrologyStates(s_sn=0.0, s_s=0.0, s_gwa=0.0, s_gwp=0.0)
    result = simulate(forcing, params, initial)

    assert (result.states.s_sn == 0.0).all()
    assert (result.fluxes.p_sn == 0.0).all()
    assert (result.fluxes.f_sm == 0.0).all()
    assert (result.states[["s_s", "s_gwa", "s_gwp"]] >= params.min_storage).all().all()


def test_trace_snowfall_and_thaw_conserve_water_hourly() -> None:
    # Accumulate less than the liquid storage minimum, then melt in warm weather.
    forcing = pd.DataFrame({
        "time": pd.date_range("2013-04-01", periods=26, freq="h", tz="UTC"),
        "temperature_2m_C": [-2.0, 0.0] + [30.0] * 24,
        "precipitation_mm": [0.05] + [0.0] * 25,
        "ref_et_mm_hr": 0.0,
    })
    params = HydrologyParameters(min_storage=0.0001)
    initial = HydrologyStates(s_sn=0.0, s_s=0.025, s_gwa=0.03, s_gwp=0.1)
    result = simulate(forcing, params, initial)
    snow = result.states.s_sn.to_numpy()
    melt = result.fluxes.f_sm.to_numpy() * SECONDS_PER_HOUR
    snowfall = result.fluxes.p_sn.to_numpy() * SECONDS_PER_HOUR

    np.testing.assert_allclose(snow[:2], 0.00005, atol=1e-15, rtol=0)
    assert (snow >= 0).all()
    assert (melt >= 0).all()
    np.testing.assert_allclose(
        np.diff(snow, prepend=initial.s_sn), snowfall - melt, atol=1e-15, rtol=0
    )
    # Exact solution of the degree-day equation over the first warm hour.
    decay = np.exp(-params.k_sn * 30 * SECONDS_PER_HOUR / params.m_sn)
    expected = params.m_sn * np.log1p(np.expm1(snow[1] / params.m_sn) * decay)
    assert snow[2] == pytest.approx(expected, rel=1e-6, abs=1e-15)
    assert melt.sum() == pytest.approx(0.00005, abs=1e-15)
