import numpy as np
import pandas as pd
import pytest

from devcon2026.hydrology import HydrologyParameters, HydrologyStates, simulate
from devcon2026.hydrology.constants import SECONDS_PER_HOUR
from devcon2026.hydrology.physics import route_flux_to_discharge
from devcon2026.hydrology.types import TileDrainageMethod
from devcon2026.nitrogen.three_compartment import NitrogenThreeCompartment


def _storm() -> pd.DataFrame:
    return pd.DataFrame({
        "time": pd.date_range("2013-03-01 22:00", periods=6, freq="h", tz="UTC"),
        "temperature_2m_C": [-5.0, 10.0, 20.0, 25.0, 10.0, 0.0],
        "precipitation_mm": [3.0, 0.0, 26.0, 0.0, 4.0, 0.0],
        "ref_et_mm_hr": [0.0, 0.0, 0.3, 0.6, 0.1, 0.0],
    })


@pytest.mark.parametrize("tiles", ["relative_storage", "none"])
def test_hourly_fluxes_close_all_stores_and_feed_routing(tiles: TileDrainageMethod) -> None:
    params = HydrologyParameters(min_storage=0.0, tile_drainage_method=tiles)
    initial = HydrologyStates(s_sn=0.0, s_s=0.03, s_gwa=0.6, s_gwp=0.2)
    weather = _storm()
    result = simulate(weather, params, initial)
    depths = result.fluxes * SECONDS_PER_HOUR
    assert (depths >= 0.0).all().all()
    np.testing.assert_allclose(
        (depths.p_sn + depths.p_r) * 1000, weather.precipitation_mm, rtol=1e-12
    )
    change = np.diff(result.states.to_numpy(), axis=0, prepend=initial.to_array()[None, :])
    expected = np.column_stack([
        depths.p_sn - depths.f_sm,
        depths.p_r + depths.f_sm - depths.e_a - depths.q_sc - depths.q_sgwa,
        depths.q_sgwa - depths.q_gwatd - depths.q_gwac - depths.q_gwap,
        depths.q_gwap - depths.q_gwpc,
    ])
    np.testing.assert_allclose(change, expected, rtol=0, atol=1e-15)

    # Infer channel inflow independently from the catchment water balance.
    channel = weather.precipitation_mm.to_numpy() / 1000 - depths.e_a - change.sum(axis=1)
    routed = route_flux_to_discharge(channel.to_numpy() / SECONDS_PER_HOUR, params)
    np.testing.assert_allclose(result.discharge_cms, routed, rtol=0, atol=1e-11)


def test_rapid_groundwater_recession_precedes_the_storage_minimum() -> None:
    params = HydrologyParameters(k_gwpc=1 / SECONDS_PER_HOUR, k_gwap=0.0, min_storage=0.001)
    initial = HydrologyStates(s_sn=0.0, s_s=0.0, s_gwa=0.0, s_gwp=0.002)
    result = simulate(_storm().iloc[:1], params, initial)
    # Passive GW decays exponentially over the hour before the minimum is applied.
    expected = initial.s_gwp * (1 - np.exp(-1.0))
    assert result.fluxes.q_gwpc.iloc[0] * SECONDS_PER_HOUR == pytest.approx(expected, rel=1e-6)
    assert result.states.s_gwp.iloc[0] == params.min_storage
    assert result.fluxes.q_gwac.iloc[0] == 0.0


def test_storm_partition_and_nitrogen_units() -> None:
    # For beta_s=1, no ET or vertical drainage, and constant gamma=1/2,
    # the loss to each pathway is half of rainfall minus retained water.
    params = HydrologyParameters(beta_s=1.0, k_sgw=0.0, gamma_x=0.0, gamma_i=0.0)
    initial = HydrologyStates(s_sn=0.0, s_s=0.0, s_gwa=0.1, s_gwp=0.1)
    weather = _storm().iloc[2:3].assign(ref_et_mm_hr=0.0, TMP_2maboveground=293.15)
    result = simulate(weather, params, initial)
    rain = 0.026
    retained = params.s_max * (1.0 - np.exp(-rain / params.s_max))
    each = (rain - retained) / 2
    forcing = NitrogenThreeCompartment().from_hydrology_outputs(
        result.states.reset_index(), result.fluxes.reset_index(), weather
    )
    for name in ("q_sc", "q_sgwa"):
        assert result.fluxes[name].iloc[0] * SECONDS_PER_HOUR == pytest.approx(each, rel=1e-8)
        assert forcing[name].iloc[0] / 24 == pytest.approx(each * 1000, rel=1e-8)
