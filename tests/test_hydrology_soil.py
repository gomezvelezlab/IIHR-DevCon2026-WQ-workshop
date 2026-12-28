import numpy as np
import pandas as pd
import pytest

from devcon2026.hydrology import HydrologyForcings, HydrologyParameters, HydrologyStates, simulate
from devcon2026.hydrology.constants import SECONDS_PER_HOUR
from devcon2026.hydrology.physics import compute_fluxes


def _weather(rain_mm: list[float], ref_et_mm_hr: list[float]) -> pd.DataFrame:
    return pd.DataFrame({
        "time": pd.date_range("2013-09-09", periods=len(rain_mm), freq="h", tz="UTC"),
        "temperature_2m_C": 30.0,
        "precipitation_mm": rain_mm,
        "ref_et_mm_hr": ref_et_mm_hr,
    })


def test_dry_soil_stays_empty_until_rain() -> None:
    params = HydrologyParameters(s_max=0.1, min_storage=0.0001, k_sgw=0.0)
    initial = HydrologyStates(s_sn=0.0, s_s=0.0001, s_gwa=0.0, s_gwp=0.0)
    forcing = _weather([0.0] * 48 + [0.02, 0.0], [0.66] * 48 + [0.0, 0.0])
    result = simulate(forcing, params, initial)

    assert (result.states.s_s.iloc[:48] == 0.0).all()
    assert result.fluxes.e_a.iloc[0] * SECONDS_PER_HOUR == pytest.approx(initial.s_s, abs=1e-15)
    assert (result.fluxes[["e_a", "q_sc", "q_sgwa"]].iloc[1:48] == 0.0).all().all()
    assert (result.states[["s_gwa", "s_gwp"]] >= params.min_storage).all().all()
    # With beta_s = 2 and no ET or vertical drainage, dS/dP = 1 - (S/Smax)^2.
    expected = params.s_max * np.tanh(0.00002 / params.s_max)
    np.testing.assert_allclose(result.states.s_s.iloc[-2:], expected, rtol=1e-10, atol=0)


def test_evaporation_leaves_the_analytical_soil_residual() -> None:
    params = HydrologyParameters(s_max=0.1, min_storage=0.0001, k_sgw=0.0)
    initial = HydrologyStates(s_sn=0.0, s_s=0.0001, s_gwa=0.1, s_gwp=0.1)
    result = simulate(_weather([0.0], [0.125]), params, initial)

    # Integrate dS/dt = -E S/(S + a) for a constant ET demand over one hour.
    end = result.states.s_s.iloc[0]
    assert 0.0 < end < params.min_storage
    a = params.m_s * params.s_max
    demand = 0.000125 * params.c_e * (1.0 + params.m_s)
    assert initial.s_s - end + a * np.log(initial.s_s / end) == pytest.approx(
        demand, abs=1e-13
    )


def test_light_rain_can_sustain_trace_water_under_high_et() -> None:
    params = HydrologyParameters(s_max=0.1, min_storage=0.0001)
    initial = HydrologyStates(s_sn=0.0, s_s=0.0, s_gwa=0.1, s_gwp=0.1)
    result = simulate(_weather([0.1], [0.6]), params, initial)

    # The hourly mean must account for the water retained during rewetting.
    assert 0.0 < result.states.s_s.iloc[0] < params.min_storage
    means = result.fluxes.iloc[0]
    net = means.p_r - means.e_a - means.q_sc - means.q_sgwa
    assert net * SECONDS_PER_HOUR == pytest.approx(result.states.s_s.iloc[0], abs=1e-15)

    # The instantaneous rates at the end of the hour are in equilibrium.
    end = HydrologyStates(**result.states.iloc[0].to_dict())
    forcing = HydrologyForcings(p_t=0.0001 / SECONDS_PER_HOUR, t=30.0, e_p=0.0006 / SECONDS_PER_HOUR)
    rates = compute_fluxes(result.states.index[0].timestamp() + SECONDS_PER_HOUR, end, params, forcing)
    assert rates.e_a + rates.q_sc + rates.q_sgwa == pytest.approx(rates.p_r, abs=1e-16)


def test_soil_drainage_reaches_groundwater_without_replenishment() -> None:
    params = HydrologyParameters(
        beta_s=1.0, k_sgw=0.0001, k_gwac=0.0, k_gwap=0.0, k_gwpc=0.0, k_td=0.0
    )
    initial = HydrologyStates(s_sn=0.0, s_s=0.0001, s_gwa=0.1, s_gwp=0.1)
    result = simulate(_weather([0.0], [0.0]), params, initial)
    end = result.states.iloc[0]

    decay = np.exp(-params.k_sgw * SECONDS_PER_HOUR / params.s_max)
    assert end.s_s == pytest.approx(initial.s_s * decay, rel=2e-6)
    assert end.s_s + end.s_gwa == pytest.approx(initial.s_s + initial.s_gwa, abs=1e-15)
