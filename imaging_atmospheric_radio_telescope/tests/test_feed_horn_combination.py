import imaging_atmospheric_radio_telescope as iart
import numpy as np

DT = 1.0 / 76.56e9  # time slice as for the Ku-band LNB, 6x oversampling
T = 4096


def _telescope(K, N, method):
    return {
        "feed_horn_combination": method,
        "sensor": {"num_feed_horns": K, "num_scatter_centers_per_feed_horn": N},
    }


def _scatter_fields(x):
    """x: (K*N, T, 3)"""
    E = iart.time_series.zeros(
        time_slice_duration_s=DT,
        num_time_slices=x.shape[1],
        num_channels=x.shape[0],
        num_components=3,
        global_start_time_s=0.0,
        dtype="f8",
    )
    E._x[:] = x
    return E


def _combine(x, K, N, method):
    return iart.telescope.camera_screen_scatter_centers_to_feed_horns(
        E_feed_horns_scatters=_scatter_fields(x),
        telescope=_telescope(K, N, method),
    )._x


def _band_energy(y, lo, hi):
    f = np.fft.rfftfreq(y.shape[0], DT)
    Y = np.fft.rfft(y, axis=0)
    m = (f >= lo) & (f < hi)
    return np.sum(np.abs(Y[m]) ** 2)


def test_uniform_field_is_returned_unchanged():
    prng = np.random.default_rng(1)
    K, N = 3, 7
    one = prng.normal(size=(K, 1, T, 3))
    x = np.repeat(one, N, axis=1).reshape(K * N, T, 3)
    for method in ["mean", "eq22"]:
        y = _combine(x, K, N, method)
        np.testing.assert_allclose(y, one[:, 0], rtol=1e-9, atol=1e-12)


def test_mean_is_linear():
    prng = np.random.default_rng(2)
    K, N = 2, 7
    a = prng.normal(size=(K * N, T, 3))
    b = prng.normal(size=(K * N, T, 3))
    ya = _combine(a, K, N, "mean")
    yb = _combine(b, K, N, "mean")
    yab = _combine(2.0 * a - 3.0 * b, K, N, "mean")
    np.testing.assert_allclose(yab, 2.0 * ya - 3.0 * yb, rtol=1e-9, atol=1e-12)


def test_mean_creates_no_new_frequencies_but_eq22_does():
    """
    Sub-fields at 24 GHz and 25 GHz (differently at different points of the
    opening, as in an air-shower image). The pixel field must contain nothing
    at 1 GHz (their difference frequency). Eq. 22 puts energy there.
    """
    K, N = 1, 7
    t = np.arange(T) * DT
    w = np.hanning(T)
    x = np.zeros((K * N, T, 3))
    for n in range(N):
        f = 24e9 if n % 2 == 0 else 25e9
        x[n, :, 0] = w * np.sin(2 * np.pi * f * t + 0.7 * n)
    total = _band_energy(x[:, :, 0].mean(axis=0), 20e9, 30e9)

    y_mean = _combine(x, K, N, "mean")[0, :, 0]
    y_eq22 = _combine(x, K, N, "eq22")[0, :, 0]
    low_mean = _band_energy(y_mean, 0.5e9, 2e9)
    low_eq22 = _band_energy(y_eq22, 0.5e9, 2e9)

    assert low_mean < 1e-12 * total
    assert low_eq22 > 1e-3 * _band_energy(y_eq22, 20e9, 30e9)


def test_incoherent_energy_per_feed_horn_sums_its_points():
    K, N = 4, 7
    e = np.arange(K * N, dtype=float)
    out = iart.telescope.incoherent_energy_per_feed_horn(
        energy_per_scatter_center=e, telescope=_telescope(K, N, "mean")
    )
    np.testing.assert_allclose(out, e.reshape(K, N).sum(axis=1))
