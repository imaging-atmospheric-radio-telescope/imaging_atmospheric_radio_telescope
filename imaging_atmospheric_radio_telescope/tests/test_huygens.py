import imaging_atmospheric_radio_telescope as iart
import numpy as np

C = iart.signal.SPEED_OF_LIGHT_M_PER_S


def _gauss_sine(t, nu, sigma):
    return np.exp(-0.5 * (t / sigma) ** 2) * np.sin(2 * np.pi * nu * t)


def _d_gauss_sine(t, nu, sigma):
    g = np.exp(-0.5 * (t / sigma) ** 2)
    w = 2 * np.pi * nu
    return g * (w * np.cos(w * t) - (t / sigma**2) * np.sin(w * t))


def test_single_path_is_scaled_and_delayed_time_derivative():
    """
    One mirror point, one screen point: the output must be
    A K / (2 pi c r) * dE/dt (t - r/c), with an exact (sub-sample) delay.
    """
    nu, sigma, dt = 3e9, 0.6e-9, 1 / (6 * 3.6e9)
    n_in = 600
    t_in0 = -3e-9
    t_in = t_in0 + dt * np.arange(n_in)
    E_in = _gauss_sine(t_in, nu, sigma)
    fields = np.zeros((1, n_in, 3))
    fields[0, :, 1] = E_in

    P = np.array([[0.3, -0.2, 0.05]])
    Q = np.array([[0.0, 0.01, 1.234567]])
    A_SM = 0.01
    w, r = iart.huygens.make_amplitude_weights(
        mirror_positions_m=P,
        mirror_scatter_center_area_m2=A_SM,
        screen_positions_m=Q,
        speed_of_light_m_per_s=C,
        focal_point_m=None,
    )
    tau = r[0, 0] / C
    t_out0 = t_in0 + tau - 1.37 * dt  # deliberately off-grid
    n_out = 600
    out = iart.huygens.propagate(
        mirror_fields=fields,
        mirror_time_slice_duration_s=dt,
        mirror_global_start_time_s=t_in0,
        weights=w,
        distances_m=r,
        speed_of_light_m_per_s=C,
        output_global_start_time_s=t_out0,
        output_num_time_slices=n_out,
    )
    t_out = t_out0 + dt * np.arange(n_out)
    expected = A_SM / (2 * np.pi * C * r[0, 0]) * _d_gauss_sine(t_out - tau, nu, sigma)
    peak = np.max(np.abs(expected))
    np.testing.assert_allclose(out[0, :, 1], expected, atol=2e-3 * peak)
    assert np.max(np.abs(out[0, :, 0])) == 0.0
    assert np.max(np.abs(out[0, :, 2])) == 0.0


def _focal_plane_energy_ratio(nu, f=3.0, R=1.5, Ri=0.3, density=400, n=41, half_airy=5.0):
    """
    Small test mirror, on-axis Gaussian-windowed plane wave. Returns the energy
    integrated over a fine screen grid around the focus divided by the energy
    the mirror collects.
    """
    prng = np.random.default_rng(1)
    A = np.pi * (R**2 - Ri**2)
    M = int(A * density)
    rr = np.sqrt(Ri**2 + (R**2 - Ri**2) * prng.uniform(size=M))
    ph = prng.uniform(0, 2 * np.pi, M)
    P = np.c_[rr * np.cos(ph), rr * np.sin(ph), rr**2 / (4 * f)]

    lam = C / nu
    r_airy = 1.22 * lam / (2 * R) * f
    g = np.linspace(-half_airy * r_airy, half_airy * r_airy, n)
    X, Y = np.meshgrid(g, g)
    Q = np.c_[X.ravel(), Y.ravel(), np.full(X.size, f)]
    dA = (g[1] - g[0]) ** 2

    dt = 1 / (8 * nu)
    sigma = 1.5e-9
    t_in0 = -6 * sigma - 1e-9
    n_in = int(12 * sigma / dt) + int(2e-9 / dt)
    t_in = t_in0 + dt * np.arange(n_in)
    # plane wave travelling in -z: arrives later at lower z
    fields = np.zeros((M, n_in, 1))
    fields[:, :, 0] = _gauss_sine(t_in[None, :] + P[:, 2:3] / C, nu, sigma)

    w, r = iart.huygens.make_amplitude_weights(
        mirror_positions_m=P,
        mirror_scatter_center_area_m2=A / M,
        screen_positions_m=Q,
        speed_of_light_m_per_s=C,
        focal_point_m=[0, 0, f],
    )
    t_out0 = t_in0 + f / C - 2e-9
    n_out = n_in + int(4e-9 / dt)
    out = iart.huygens.propagate(
        mirror_fields=fields,
        mirror_time_slice_duration_s=dt,
        mirror_global_start_time_s=t_in0,
        weights=w,
        distances_m=r,
        speed_of_light_m_per_s=C,
        output_global_start_time_s=t_out0,
        output_num_time_slices=n_out,
    )
    Z = iart.signal.VACUUM_IMPEDANCE_OHM
    E_screen = np.sum(out[:, :, 0].astype(float) ** 2) * dt * dA / Z
    E_mirror = A * np.sum(_gauss_sine(t_in, nu, sigma) ** 2) * dt / Z
    return E_screen / E_mirror


def test_energy_conservation_is_independent_of_frequency():
    """
    The legacy propagator's response scales with 1/nu^2 (a factor 16 between
    2 and 8 GHz). The Kirchhoff propagator must be flat in frequency.

    Absolute level: the ratio exceeds 1 by a sampling-noise floor of about
    80/M (random mirror sampling, M ~ 2700 here) plus ~2 % that remains for
    M -> infinity (scalar Kirchhoff at f/D = 1, energy counted as |E|^2/Z on
    the screen). Measured 1.0505, 1.0514, 1.0516 at 2, 4, 8 GHz; 1.022 at
    M = 43429; extrapolated 1.019.
    """
    ratios = [_focal_plane_energy_ratio(nu) for nu in [2e9, 4e9, 8e9]]
    for ratio in ratios:
        assert 0.97 < ratio < 1.08, ratios
    assert max(ratios) / min(ratios) < 1.01, ratios


def test_calibration_source_energy_bookkeeping():
    """
    calculate_total_energy_from_config must match the energy of the waveform
    that plane_wave_in_far_field actually produces (linear amplitude ramps).
    """
    pwiff = iart.calibration_source.plane_wave_in_far_field
    config = pwiff.make_config()
    nu = config["sine_wave"]["emission_frequency_Hz"]
    dt = 1.0 / (24 * nu)
    geom = pwiff.make_geometry_setup(
        antenna_position_vectors_in_asl_frame_m=np.array([[0.0, 0.0, 0.0]]),
        **config["geometry"],
    )
    pows = pwiff.make_power_setup(**config["power"])
    E = pwiff.plane_wave_in_far_field(
        geometry_setup=geom,
        power_setup=pows,
        sine_wave=config["sine_wave"],
        time_slice_duration_s=dt,
    )
    area_m2 = 1.0
    ene_J = iart.electric_fields.integrate_power_over_time(
        electric_fields=E, channel_effective_area_m2=area_m2
    )[0]
    expected_J = pwiff.calculate_total_energy_from_config(
        config=config, area_m2=area_m2
    )
    np.testing.assert_allclose(ene_J, expected_J, rtol=0.01)
