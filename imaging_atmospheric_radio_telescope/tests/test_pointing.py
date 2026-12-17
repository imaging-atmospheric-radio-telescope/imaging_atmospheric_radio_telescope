import imaging_atmospheric_radio_telescope as iart
import numpy as np

tel_mod = iart.telescope


def test_rotation_maps_optical_axis_to_pointing_direction():
    for az, zd in [(0.0, 0.0), (0.3, 0.2), (2.0, 0.6), (-1.0, 1.2)]:
        R = tel_mod.rotation_matrix_from_pointing(az, zd)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-12)
        expected = [np.cos(az) * np.sin(zd), np.sin(az) * np.sin(zd), np.cos(zd)]
        np.testing.assert_allclose(R @ [0, 0, 1], expected, atol=1e-12)


def test_pointing_towards_airshower_looks_against_its_momentum():
    for az, zd in [(0.0, np.deg2rad(20)), (1.0, np.deg2rad(40))]:
        p = tel_mod.pointing_towards_airshower({"azimuth_rad": az, "zenith_rad": zd})
        view = tel_mod.rotation_matrix_from_pointing(p["azimuth_rad"], p["zenith_rad"]) @ [0, 0, 1]
        # CORSIKA momentum of a down-going primary with THETAP=zd, PHIP=az
        momentum = [np.sin(zd) * np.cos(az), np.sin(zd) * np.sin(az), -np.cos(zd)]
        np.testing.assert_allclose(view, -np.asarray(momentum), atol=1e-12)


def _telescope(pointing, position_m=None):
    mirror = {"scatter_center_positions_m": np.array([[1.0, 0, 0], [0, 2.0, 0.5]])}
    sensor = {"feed_horn_positions_m": np.array([[0.0, 0, 10.0]])}
    t = {"mirror": mirror, "sensor": sensor, "pointing": pointing}
    if position_m is not None:
        t["position_m"] = np.asarray(position_m, float)
    return t


def test_zenith_pointing_changes_nothing():
    t = _telescope({"azimuth_rad": 0.0, "zenith_rad": 0.0})
    np.testing.assert_allclose(
        tel_mod.mirror_positions_ground(t), t["mirror"]["scatter_center_positions_m"]
    )


def test_positions_rotate_and_translate():
    zd = np.deg2rad(30)
    t = _telescope({"azimuth_rad": 0.0, "zenith_rad": zd}, position_m=[5, 6, 7])
    cam = tel_mod.sensor_positions_ground(t)[0]
    np.testing.assert_allclose(cam, [5 + 10 * np.sin(zd), 6, 7 + 10 * np.cos(zd)], atol=1e-12)


def test_field_rotation_keeps_energy_and_inverts():
    prng = np.random.default_rng(3)
    E = iart.time_series.zeros(
        time_slice_duration_s=1e-11, num_time_slices=50, num_channels=4,
        num_components=3, global_start_time_s=0.0, dtype="f8",
    )
    E._x[:] = prng.normal(size=E._x.shape)
    t = _telescope({"azimuth_rad": 1.1, "zenith_rad": 0.4})
    Et = tel_mod.rotate_electric_fields_ground_to_telescope(E, t)
    np.testing.assert_allclose(np.sum(Et._x**2), np.sum(E._x**2), rtol=1e-12)
    R = tel_mod.get_rotation_telescope_to_ground(t)
    np.testing.assert_allclose(Et._x @ R.T, E._x, atol=1e-12)
    # a field along the optical axis ends up in the telescope's z-component
    E._x[:] = 0.0
    E._x[:, :, :] = R @ [0, 0, 1]
    Et = tel_mod.rotate_electric_fields_ground_to_telescope(E, t)
    np.testing.assert_allclose(Et._x[0, 0], [0, 0, 1], atol=1e-12)
