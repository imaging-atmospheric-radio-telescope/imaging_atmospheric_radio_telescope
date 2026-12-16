"""
Huygens-Fresnel (Kirchhoff) propagation of electric fields from the mirror's
scatter centers to points on the camera screen.

Each mirror scatter center m represents a projected aperture area A_SM. In the
time domain, the Kirchhoff diffraction integral for the field at screen point q is

    E(q, t) = sum_m  A_SM * K_qm / (2 pi c r_qm)  *  dE_m/dt (t - r_qm / c)

with r_qm the distance between m and q and K_qm the obliquity factor. In the
frequency domain this is the familiar kernel  A_SM * K / (i lambda r) * exp(-i k r)
(up to the sign convention of the 90 degree phase). There is no free parameter:
energy conservation is a property the result must show, not a factor to fit.

The time delays are applied exactly as phase factors exp(-i omega tau) in the
frequency domain (no interpolation between time slices), and the time
derivative is applied as a factor i*omega.

Approximations
--------------
- The near-field term A_SM K / (2 pi r^2) E is neglected (relative size
  1 / (k r), below 1% for all telescopes considered here).
- The obliquity factor K = (1 + cos chi) / 2 uses, as the local propagation
  direction of the reflected wave, the direction from the mirror's scatter
  center to the mirror's focal point. This is exact for radio light arriving
  parallel to the optical axis and an excellent approximation for light
  arriving within the few-degree field-of-view of the telescopes.
- A_SM is the area projected onto the x-y plane (perpendicular to the optical
  axis). For a paraboloid and light arriving parallel to the optical axis, this
  equals the area perpendicular to the reflected ray.
- Each component of the electric field is propagated independently (no
  polarization rotation by the curved mirror), as in the original
  implementation.
"""

import numpy as np
import scipy.fft


def make_amplitude_weights(
    mirror_positions_m,
    mirror_scatter_center_area_m2,
    screen_positions_m,
    speed_of_light_m_per_s,
    focal_point_m=None,
):
    """
    Returns
    -------
    (weights, distances_m) : arrays of shape (num_screen, num_mirror)
        weights = A_SM * K / (2 pi c r) in units of m * s / m = s
        (they multiply dE/dt).
    """
    P = np.asarray(mirror_positions_m, dtype=float)
    Q = np.asarray(screen_positions_m, dtype=float)
    assert P.ndim == 2 and P.shape[1] == 3
    assert Q.ndim == 2 and Q.shape[1] == 3
    assert mirror_scatter_center_area_m2 > 0.0
    assert speed_of_light_m_per_s > 0.0

    r_vec = Q[:, None, :] - P[None, :, :]
    r = np.linalg.norm(r_vec, axis=2)
    assert np.all(r > 0.0)

    if focal_point_m is None:
        K = np.ones_like(r)
    else:
        F = np.asarray(focal_point_m, dtype=float)
        d = F[None, :] - P
        d /= np.linalg.norm(d, axis=1)[:, None]
        cos_chi = np.einsum("qmi,mi->qm", r_vec, d) / r
        K = 0.5 * (1.0 + cos_chi)

    weights = (
        mirror_scatter_center_area_m2
        * K
        / (2.0 * np.pi * speed_of_light_m_per_s * r)
    )
    return weights, r


def propagate(
    mirror_fields,
    mirror_time_slice_duration_s,
    mirror_global_start_time_s,
    weights,
    distances_m,
    speed_of_light_m_per_s,
    output_global_start_time_s,
    output_num_time_slices,
    max_frequency_Hz=None,
    max_chunk_bytes=64e6,
    reseed_every=64,
):
    """
    Parameters
    ----------
    mirror_fields : array (num_mirror, num_time_slices_in, num_components)
        Electric fields at the mirror's scatter centers.
    weights : array (num_screen, num_mirror)
        From make_amplitude_weights.
    distances_m : array (num_screen, num_mirror)
        From make_amplitude_weights.
    output_global_start_time_s : float
        Absolute time of the first output time slice.
    output_num_time_slices : int
    max_frequency_Hz : float or None
        If given, the output is band limited to frequencies <= this value.
        This only saves compute time; None keeps all frequencies up to Nyquist.

    Returns
    -------
    out : array (num_screen, output_num_time_slices, num_components), float32
    """
    X_t = np.asarray(mirror_fields)
    num_mirror, num_in, num_comp = X_t.shape
    num_screen = weights.shape[0]
    assert weights.shape == (num_screen, num_mirror)
    assert distances_m.shape == (num_screen, num_mirror)
    dt = float(mirror_time_slice_duration_s)
    assert dt > 0.0

    # delays relative to the output window, in seconds
    s = distances_m / speed_of_light_m_per_s - (
        output_global_start_time_s - mirror_global_start_time_s
    )
    # front pad so that all delays are positive within the computation window
    pad = int(np.ceil(max(0.0, -np.min(s)) / dt)) + 2
    s = s + pad * dt
    max_shift = int(np.ceil(np.max(s) / dt)) + 2
    L = max(num_in + max_shift, pad + output_num_time_slices) + 4
    L = scipy.fft.next_fast_len(L, real=True)

    X = scipy.fft.rfft(X_t, n=L, axis=1)  # (M, F, C)
    freqs_Hz = scipy.fft.rfftfreq(L, d=dt)
    num_f = len(freqs_Hz)
    if max_frequency_Hz is None:
        k_stop = num_f
    else:
        k_stop = int(np.searchsorted(freqs_Hz, max_frequency_Hz, side="right"))
    if L % 2 == 0:
        k_stop = min(k_stop, num_f - 1)  # drop Nyquist bin (derivative is ill defined)
    omega = 2.0 * np.pi * freqs_Hz
    d_omega = omega[1]

    X = X[:, :k_stop, :].astype(np.complex64)
    Xk = np.ascontiguousarray(np.transpose(X, (1, 0, 2)))  # (F, M, C)
    del X

    out = np.zeros((num_screen, output_num_time_slices, num_comp), dtype=np.float32)

    chunk = max(1, int(max_chunk_bytes // (8 * num_mirror)))
    for q0 in range(0, num_screen, chunk):
        q1 = min(num_screen, q0 + chunk)
        s_c = s[q0:q1]
        w_c = weights[q0:q1]
        z = np.exp(-1j * d_omega * s_c).astype(np.complex64)
        Y = np.zeros((q1 - q0, num_f, num_comp), dtype=np.complex64)
        W = None
        for k in range(1, k_stop):  # k = 0 is DC, killed by the derivative
            if W is None or (k % reseed_every) == 0:
                W = (w_c * np.exp(-1j * omega[k] * s_c)).astype(np.complex64)
            else:
                W *= z
            Y[:, k, :] = (1j * omega[k]) * (W @ Xk[k])
        y_t = scipy.fft.irfft(Y, n=L, axis=1)
        out[q0:q1] = y_t[:, pad : pad + output_num_time_slices, :]
    return out
