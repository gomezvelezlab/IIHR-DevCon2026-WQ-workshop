"""Simulation loop."""

from __future__ import annotations

from dataclasses import asdict
from collections.abc import Iterable

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.integrate import solve_ivp
from tqdm.auto import tqdm

from .constants import MILLIMETERS_PER_HOUR_TO_METERS_PER_SECOND, SECONDS_PER_HOUR
from .physics import compute_fluxes, potential_snowmelt, route_flux_to_discharge, solve_ivp_fun
from .types import HydrologyFluxes, HydrologyForcings, HydrologyParameters
from .types import HydrologySimulationResult, HydrologyStates


def _soil_step_limit(
    soil_start: float, input_rate: float, ref_et: float, params: HydrologyParameters
) -> float:
    """Resolve the fastest soil depletion timescale possible this hour [s]."""
    # Bound storage using all available rain and potential melt, then bound
    # losses using that wettest state and unrestricted ET.
    upper = soil_start + input_rate * SECONDS_PER_HOUR
    if upper == 0.0:
        return np.inf
    drainage = (input_rate + params.k_sgw) * (upper / params.s_max) ** params.beta_s
    et = params.c_e * ref_et * (1 + params.m_s)
    lower = max(0.0, soil_start - (et + drainage) * SECONDS_PER_HOUR)

    # ET per unit storage peaks at the dry end. Runoff and recharge per
    # unit storage peak at the wet end for the model's beta_s >= 1.
    loss_rate = et / (lower + params.m_s * params.s_max) + drainage / upper
    return 1.0 / loss_rate if loss_rate > 0.0 else np.inf


def simulate(
    forcing_df: pd.DataFrame,
    params: HydrologyParameters,
    initial_states: HydrologyStates,
    progress: bool = False,
    progress_desc: str | None = None,
) -> HydrologySimulationResult:
    """Run the hydrologic model over forcing time steps and return outputs."""
    y: NDArray[np.float64] = initial_states.to_array()
    snow_roundoff = np.spacing(params.m_sn)
    soil_roundoff = params.soil_roundoff
    flux_history: list[HydrologyFluxes] = []
    states_history: list[HydrologyStates] = []
    time_index = pd.DatetimeIndex(forcing_df["time"])
    if len(time_index) >= 2:
        time_step_seconds = (time_index[1] - time_index[0]).total_seconds()
        if time_step_seconds != 3600.0:
            raise ValueError(
                f"Expected hourly forcing (3600 s), found {time_step_seconds} s."
            )
    precipitation_mm = forcing_df["precipitation_mm"].to_numpy(dtype=float)  # [mm / timestep]
    temperature_c = forcing_df["temperature_2m_C"].to_numpy(dtype=float)  # [C]
    ref_et_mm_hr = forcing_df["ref_et_mm_hr"].to_numpy(dtype=float)  # [mm hr-1]
    iter_time: Iterable[pd.Timestamp] = time_index
    if progress:
        iter_time = tqdm(
            time_index,
            total=len(time_index),
            desc=progress_desc or "simulate",
            unit="step",
        )

    for i, current_time in enumerate(iter_time):
        forcings = HydrologyForcings(
            p_t=float(precipitation_mm[i]) * MILLIMETERS_PER_HOUR_TO_METERS_PER_SECOND,  # [m s-1]
            t=float(temperature_c[i]),  # [C]
            e_p=float(ref_et_mm_hr[i]) * MILLIMETERS_PER_HOUR_TO_METERS_PER_SECOND,  # [m s-1]
        )
        if not np.isfinite([forcings.p_t, forcings.t, forcings.e_p]).all():
            raise ValueError(f"Non-finite forcing values at {current_time}.")
        t_start = current_time.timestamp()
        t_end = (current_time + pd.Timedelta(hours=1)).timestamp()

        snow_start = y[0]
        melt_potential = potential_snowmelt(forcings.t, params)
        snowing = forcings.t <= params.t_0 and forcings.p_t > 0
        # Near zero, snow decays on the timescale m_sn / melt_potential.
        # Limit internal steps during melt to resolve a nearly empty pack.
        soil_input = forcings.p_t if forcings.t > params.t_0 else 0.0
        max_step = np.inf
        if melt_potential > 0 and (snow_start > 0 or snowing):
            max_step = params.m_sn / melt_potential
            soil_input += melt_potential
        max_step = min(max_step, _soil_step_limit(y[1], soil_input, forcings.e_p, params))

        sol = solve_ivp(
            solve_ivp_fun,
            (t_start, t_end),
            y,
            args=(params, forcings),
            method="DOP853",
            max_step=max_step,
        )
        if not sol.success:
            raise RuntimeError(f"Solver failed at {current_time}: {sol.message}")

        y = sol.y[:, -1].copy()
        # Only groundwater retains a positive storage minimum.
        y[2:] = np.maximum(params.min_storage, y[2:])
        # Discard only roundoff at the respective snowmelt and ET scales.
        if y[0] < -snow_roundoff:
            raise RuntimeError(f"Negative snow storage at {current_time}: {y[0]} m")
        if y[0] < snow_roundoff:
            y[0] = 0.0
        if y[1] < -soil_roundoff:
            raise RuntimeError(f"Negative soil storage at {current_time}: {y[1]} m")
        if y[1] < soil_roundoff:
            y[1] = 0.0

        current_state = HydrologyStates.from_array(y)
        states_history.append(current_state)
        fluxes = compute_fluxes(t_end, current_state, params, forcings)
        # The snow balance gives the mean melt rate even if the pack melted
        # early in the hour. The end-of-hour rate alone misses that water.
        if melt_potential > 0:
            snow_loss = (snow_start - current_state.s_sn) / SECONDS_PER_HOUR
            fluxes.f_sm = max(0.0, fluxes.p_sn + snow_loss)
        flux_history.append(fluxes)

    fluxes_into_channel = np.array(
        [f.fluxes_into_channel() for f in flux_history], dtype=float
    )
    discharge_cms = pd.Series(
        route_flux_to_discharge(fluxes_into_channel, params),  # [m3 s-1]
        index=time_index,
        name="discharge_cms",
    )

    states_df = pd.DataFrame([asdict(s) for s in states_history], index=time_index)
    fluxes_df = pd.DataFrame([asdict(f) for f in flux_history], index=time_index)

    return HydrologySimulationResult(
        discharge_cms=discharge_cms, states=states_df, fluxes=fluxes_df
    )
