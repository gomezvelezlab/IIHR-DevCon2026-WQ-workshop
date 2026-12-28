import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import gammainc

from devcon2026.hydrology import HydrologyParameters
from devcon2026.hydrology.constants import SECONDS_PER_HOUR
from devcon2026.hydrology.physics import route_flux_to_discharge


def test_one_hour_pulse_preserves_volume_and_mean_travel_time() -> None:
    params = HydrologyParameters(n_gu=2.0, a_gu_seconds=7200.0, area_km2=100.0)
    # 1 mm, supplied uniformly over an hour, followed by time for the tail.
    inflow = np.zeros(168)
    inflow[0] = 0.001 / SECONDS_PER_HOUR
    discharge = route_flux_to_discharge(inflow, params)
    volume = discharge * SECONDS_PER_HOUR
    assert (volume >= 0).all()
    assert volume.sum() == pytest.approx(100_000.0, rel=1e-13)
    # First-hour mean of F(t) = 1 - (1 + t/2) exp(-t/2), t in hours.
    assert volume[0] / 100_000 == pytest.approx(5 * np.exp(-0.5) - 3, abs=1e-14)
    lag = np.arange(volume.size)
    assert np.average(lag, weights=volume) == pytest.approx(4.0, abs=1e-12)


@pytest.mark.parametrize("shape,scale_h", [(0.7, 1.5), (1.0, 0.1), (2.0, 2.0), (3.2, 4.5)])
def test_hourly_means_match_integration_over_entry_times(shape: float, scale_h: float) -> None:
    params = HydrologyParameters(n_gu=shape, a_gu_seconds=scale_h * SECONDS_PER_HOUR)
    inflow = np.zeros(256)
    inflow[0] = 1 / (params.area_km2 * 1e6)  # 1 m³/s for one hour
    discharge = route_flux_to_discharge(inflow, params)

    def arrived(hours: float) -> float:
        return float(gammainc(shape, max(hours, 0.0) / scale_h))

    for k in range(12):
        expected, _ = quad(
            lambda u: arrived(k + 1 - u) - arrived(k - u), 0, 1, epsabs=1e-13, epsrel=1e-13
        )
        assert discharge[k] == pytest.approx(expected, abs=1e-12)
    assert (discharge >= 0.0).all()
    assert discharge.sum() == pytest.approx(1.0, abs=1e-13)


def test_short_record_leaves_future_arrivals_in_transit() -> None:
    params = HydrologyParameters()
    inflow = np.array([0.0, 0.0, 1e-7])
    short = route_flux_to_discharge(inflow, params)
    extended = route_flux_to_discharge(np.pad(inflow, (0, 120)), params)
    assert short.shape == inflow.shape
    np.testing.assert_array_equal(short[:2], 0)
    np.testing.assert_allclose(short, extended[:3], atol=1e-14, rtol=0)
    assert 0 < short[-1] < extended.sum()
    assert extended.sum() == pytest.approx(10.0, abs=1e-12)


def test_steady_inflow_reaches_same_rate_at_outlet() -> None:
    params = HydrologyParameters(area_km2=25.0)
    discharge = route_flux_to_discharge(np.full(200, 2e-7), params)
    np.testing.assert_allclose(discharge[-24:], 5.0, atol=1e-13, rtol=0)


@pytest.mark.parametrize("shape,scale", [(0.0, 7200.0), (2.0, -1.0), (np.nan, 7200.0), (2.0, np.inf)])
def test_invalid_gamma_parameters_raise(shape: float, scale: float) -> None:
    params = HydrologyParameters(n_gu=shape, a_gu_seconds=scale)
    with pytest.raises(ValueError, match="shape and scale"):
        route_flux_to_discharge(np.ones(2), params)
