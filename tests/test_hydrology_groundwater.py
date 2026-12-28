from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from devcon2026.hydrology import HydrologyParameters, HydrologyStates, simulate
from devcon2026.hydrology.constants import SECONDS_PER_HOUR
from devcon2026.hydrology.types import TileDrainageMethod
from devcon2026.nitrogen.three_compartment import NitrogenThreeCompartment


def _weather(rain_mm: list[float]) -> pd.DataFrame:
    return pd.DataFrame({
        "time": pd.date_range("2017-12-29", periods=len(rain_mm), freq="h", tz="UTC"),
        "temperature_2m_C": 15.0,
        "TMP_2maboveground": 288.15,
        "precipitation_mm": rain_mm,
        "ref_et_mm_hr": 0.0,
    })


@pytest.mark.parametrize("tiles", ["relative_storage", "water_table", "none"])
def test_empty_groundwater_recharges_only_from_soil(tiles: TileDrainageMethod) -> None:
    # Older workshop configurations explicitly requested a 0.1 mm minimum.
    params = HydrologyParameters(tile_drainage_method=tiles, min_storage=0.0001)
    assert "min_storage" not in asdict(params)
    initial = HydrologyStates(s_sn=0.0, s_s=0.0, s_gwa=0.0, s_gwp=0.0)
    result = simulate(_weather([0.0] * 24 + [20.0, 0.0]), params, initial)
    stores = result.states[["s_gwa", "s_gwp"]]
    assert (stores.iloc[:24] == 0.0).all().all()
    assert (result.fluxes.iloc[:24] == 0.0).all().all()
    assert (result.discharge_cms.iloc[:24] == 0.0).all()
    assert (stores.iloc[24:] > 0.0).all().all()
    depths = result.fluxes * SECONDS_PER_HOUR
    np.testing.assert_allclose(
        np.diff(stores.s_gwa, prepend=0.0),
        depths.q_sgwa - depths.q_gwac - depths.q_gwatd - depths.q_gwap,
        rtol=0, atol=1e-15,
    )
    np.testing.assert_allclose(
        np.diff(stores.s_gwp, prepend=0.0), depths.q_gwap - depths.q_gwpc, rtol=0, atol=1e-15,
    )


@pytest.mark.parametrize("active", [True, False])
def test_fast_groundwater_recession_retains_the_exponential_tail(active: bool) -> None:
    rate = 20 / SECONDS_PER_HOUR
    params = HydrologyParameters(
        k_gwpc=0.0 if active else rate, k_gwac=rate if active else 0.0,
        beta_gwac=1.0, k_gwap=0.0,
    )
    initial = HydrologyStates(s_sn=0.0, s_s=0.0, s_gwa=0.0001, s_gwp=0.0001)
    result = simulate(_weather([0.0]), params, initial)
    storage, flux = ("s_gwa", "q_gwac") if active else ("s_gwp", "q_gwpc")
    end = result.states[storage].iloc[0]
    assert end == pytest.approx(0.0001 * np.exp(-20), rel=1e-5, abs=0.0)
    outlet = result.fluxes[flux].iloc[0] * SECONDS_PER_HOUR
    assert end + outlet == pytest.approx(0.0001, abs=1e-15)


def test_nitrogen_handles_empty_groundwater_and_recharge() -> None:
    weather = _weather([0.0, 0.0, 50.0, 0.0])
    initial = HydrologyStates(s_sn=0.0, s_s=0.0, s_gwa=0.0, s_gwp=0.0)
    hydro = simulate(weather, HydrologyParameters(s_max=0.1), initial)
    model = NitrogenThreeCompartment()
    forcing = model.from_hydrology_outputs(
        hydro.states.reset_index(), hydro.fluxes.reset_index(), weather
    )
    result = model.simulate(forcing, initial_masses=np.ones(9), progress=False)
    assert np.isfinite(result.drop(columns="time").to_numpy()).all()
    assert (result[["gwa_c_don", "gwa_c_din", "gwp_c_don", "gwp_c_din"]].iloc[:2] == 0).all().all()
    assert result.gwa_c_din.iloc[-1] > 0.0
