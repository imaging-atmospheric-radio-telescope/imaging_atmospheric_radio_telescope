# Copyright 2017 Sebastian A. Mueller
import numpy as np
import scipy
from scipy import spatial
import scipy.spatial.distance
import os
import copy
import binning_utils
from . import utils
from . import signal
from . import time_series
from . import camera
from . import electric_fields
from . import theory
from . import lownoiseblock
from . import huygens


def make_mirror_scatter_center_positions_rectangular(
    random_seed,
    focal_length_m,
    outer_radius_m,
    inner_radius_m,
    scatter_center_areal_density_per_m2,
):
    """
    Returns the randomly drawn positions of scatter-centers on a parabolic
    imaging reflector. The x-, y-positions can be limited in an annulus with
    an inner, and outer radius. The z-position is computed from the
    focal-length.

    Parameters
    ----------
    random_seed : int
        Seed for probe positions.
    focal_length_m : float
        Focal-length of imaging reflector.
    outer_radius_m : float
        Outer radius of aperture's annulus.
    inner_radius_m : float
        Inner radius of aperture's annulus.
    scatter_center_areal_density_per_m2 : float
        Areal density of scatter-centers on imaging reflector.
    """
    assert focal_length_m > 0.0
    assert outer_radius_m > 0.0
    assert inner_radius_m > 0.0
    assert outer_radius_m > inner_radius_m
    assert scatter_center_areal_density_per_m2 > 0.0

    prng = np.random.Generator(np.random.PCG64(random_seed))

    gs = 1.0 / np.sqrt(scatter_center_areal_density_per_m2)
    sr = outer_radius_m + gs
    x_m = []
    y_m = []
    _N = int(np.ceil(2 * sr / gs))
    for xp_m in np.linspace(-sr, sr, _N):
        for yp_m in np.linspace(-sr, sr, _N):
            xf_m = xp_m + prng.uniform(low=-gs / 3, high=gs / 3, size=1)
            yf_m = yp_m + prng.uniform(low=-gs / 3, high=gs / 3, size=1)
            x_m.append(xf_m)
            y_m.append(yf_m)
    x_m = np.array(x_m)
    y_m = np.array(y_m)

    radius_m = np.sqrt(x_m**2 + y_m**2)

    inside_outer = radius_m <= outer_radius_m
    outside_inner = radius_m >= inner_radius_m

    in_annulus = np.logical_and(inside_outer, outside_inner)

    number_probes = in_annulus.sum()

    positions = np.zeros(shape=(number_probes, 3))
    positions[:, 0] = x_m[in_annulus]
    positions[:, 1] = y_m[in_annulus]
    positions[:, 2] = utils.make_parabola_surface_height_m(
        distance_to_optical_axis_m=radius_m[in_annulus],
        focal_length_m=focal_length_m,
    )
    return positions


def make_mirror_scatter_center_positions_fibonacci(
    random_seed,
    focal_length_m,
    outer_radius_m,
    inner_radius_m,
    scatter_center_areal_density_per_m2,
    random_weight=0.5,
):
    """
    Parameters
    ----------
    random_seed : int
        Seed for probe positions.
    focal_length_m : float
        Focal-length of imaging reflector.
    outer_radius_m : float
        Outer radius of aperture's annulus.
    inner_radius_m : float
        Inner radius of aperture's annulus.
    scatter_center_areal_density_per_m2 : float
        Areal density of scatter-centers on imaging reflector.
    """
    assert focal_length_m > 0.0
    assert outer_radius_m > 0.0
    assert inner_radius_m > 0.0
    assert outer_radius_m > inner_radius_m
    assert scatter_center_areal_density_per_m2 > 0.0
    assert random_weight > 0.0

    prng = np.random.Generator(np.random.PCG64(random_seed))
    s_m = 1.0 / np.sqrt(scatter_center_areal_density_per_m2)
    rs_m = s_m * (1 / 2) * random_weight

    A_outer_m2 = np.pi * outer_radius_m**2
    A_inner_m2 = np.pi * inner_radius_m**2
    A_mirror_m2 = A_outer_m2 - A_inner_m2

    size = int(np.ceil(A_outer_m2 * scatter_center_areal_density_per_m2))

    fibo_xyz_m = make_fibonacci_disk_for_imaging_mirror(
        outer_radius_m=outer_radius_m, focal_length_m=focal_length_m, size=size
    )

    xyz_m = []
    r_m = []
    for i in range(fibo_xyz_m.shape[0]):
        dxx, dyy = draw_random_point_in_disk(
            prng=prng, radius_inner=0.0, radius_outer=rs_m
        )
        xx = fibo_xyz_m[i, 0] + dxx
        yy = fibo_xyz_m[i, 1] + dyy
        rr = np.sqrt(xx**2 + yy**2)
        if rr >= inner_radius_m and rr <= outer_radius_m:
            zz = utils.make_parabola_surface_height_m(
                distance_to_optical_axis_m=rr,
                focal_length_m=focal_length_m,
            )
            print(xx, yy, zz)
            xyz_m.append([xx, yy, zz])
    xyz_m = np.array(xyz_m)

    return xyz_m


def draw_random_point_in_disk(prng, radius_inner, radius_outer):
    azimuth = prng.uniform(low=0, high=2 * np.pi)
    u = prng.uniform(low=0, high=1)
    rr = np.sqrt(radius_inner**2 + (radius_outer**2 - radius_inner**2) * u)
    x = rr * np.cos(azimuth)
    y = rr * np.sin(azimuth)
    return x, y


def make_fibonacci_disk_for_imaging_mirror(
    outer_radius_m, focal_length_m, size
):
    f_over_D = focal_length_m / (2.0 * outer_radius_m)

    theta_rad = np.arctan(1 / f_over_D)

    xyz = binning_utils.sphere.fibonacci_space(
        size=size, max_zenith_distance_rad=theta_rad
    )
    r_max = np.max(np.linalg.norm(xyz[:, 0:2], axis=1))

    xyz[:, 2] = 0
    xyz /= r_max
    xyz *= outer_radius_m

    return xyz


def make_mirror_scatter_center_positions_fully_random(
    random_seed,
    focal_length_m,
    outer_radius_m,
    inner_radius_m,
    scatter_center_areal_density_per_m2,
    uniformity=0.5,
):
    assert focal_length_m > 0.0
    assert outer_radius_m > 0.0
    assert inner_radius_m > 0.0
    assert outer_radius_m > inner_radius_m
    assert scatter_center_areal_density_per_m2 > 0.0
    assert 0.0 < uniformity < 0.9

    prng = np.random.Generator(np.random.PCG64(random_seed))

    A_outer_m2 = np.pi * outer_radius_m**2
    A_inner_m2 = np.pi * inner_radius_m**2
    A_mirror_m2 = A_outer_m2 - A_inner_m2

    M = int(np.ceil(A_mirror_m2 * scatter_center_areal_density_per_m2))
    ds = 1.0 / np.sqrt(scatter_center_areal_density_per_m2)
    rs = ds / 2 * (1.0 + uniformity)

    xyz_m = np.zeros(shape=(M, 3))
    m = 0
    while m < M:
        tree = spatial.cKDTree(xyz_m[0:m, :])

        xx, yy = draw_random_point_in_disk(
            prng=prng,
            radius_inner=inner_radius_m,
            radius_outer=outer_radius_m,
        )
        rr = np.sqrt(xx**2 + yy**2)
        zz = utils.make_parabola_surface_height_m(
            distance_to_optical_axis_m=rr,
            focal_length_m=focal_length_m,
        )
        point = np.array([xx, yy, zz])

        neighbors = tree.query_ball_point(x=point, r=rs)
        if len(neighbors) == 0:
            xyz_m[m, :] = point
            m += 1

    return xyz_m


def compute_relative_Huygens_weights_propotional_to_energy(
    telescope_matrix_distances_m,
):
    Area_Huygens = 4 * np.pi * telescope_matrix_distances_m**2
    rel_Area_Huygens = Area_Huygens / np.mean(Area_Huygens)
    rel_weights_Huygens = 1.0 / rel_Area_Huygens
    return rel_weights_Huygens


def make_mirror(
    random_seed,
    focal_length_m,
    outer_radius_m,
    inner_radius_m,
    scatter_center_areal_density_per_m2,
):
    imre = {}
    imre["focal_length_m"] = focal_length_m
    imre["outer_radius_m"] = outer_radius_m
    imre["inner_radius_m"] = inner_radius_m
    imre["diameter_m"] = 2.0 * outer_radius_m
    imre["area_m2"] = np.pi * (outer_radius_m**2 - inner_radius_m**2)
    imre["scatter_center_positions_m"] = (
        make_mirror_scatter_center_positions_fully_random(
            random_seed=random_seed,
            focal_length_m=focal_length_m,
            outer_radius_m=outer_radius_m,
            inner_radius_m=inner_radius_m,
            scatter_center_areal_density_per_m2=scatter_center_areal_density_per_m2,
        )
    )
    imre["num_scatter_centers"] = imre["scatter_center_positions_m"].shape[0]
    imre["scatter_center_area_m2"] = (
        imre["area_m2"] / imre["num_scatter_centers"]
    )
    return imre


UNIT_HEX_U = np.array([1.0, 0.0, 0.0])
UNIT_HEX_V = np.array([0.5, np.sqrt(3) / 2, 0.0])


def make_feed_horn_positions(
    sensor_outer_radius_m,
    sensor_distance_m,
    feed_horn_inner_radius_m,
):
    """
    Returns the positions of feed-horns placed in a disk.

    Parameters
    ----------
    sensor_outer_radius_m : float
        Outer radius of the plane of sensors.
    sensor_distance_m : float
        This sensor's distance from the mirror's principal plane (z-axis).
    feed_horn_inner_radius_m : float
        The inner radius (hexagonal packing) of the feed-horn. This means
        the center of a neighboring feed-horn is 2 * inner radius away.
    """
    assert sensor_outer_radius_m > 0
    assert feed_horn_inner_radius_m > 0

    hex_u_m = 2.0 * feed_horn_inner_radius_m * UNIT_HEX_U
    hex_v_m = 2.0 * feed_horn_inner_radius_m * UNIT_HEX_V

    feed_horn_outer_radius_m = feed_horn_inner_radius_m * (2.0 / np.sqrt(3.0))

    num = int(np.ceil(sensor_outer_radius_m / feed_horn_inner_radius_m))

    positions_m = []
    for u in np.arange(-num, num + 1):
        for v in np.arange(-num, num + 1):
            pos_xy_m = u * hex_u_m + v * hex_v_m
            radius_m = np.linalg.norm(pos_xy_m)
            if radius_m + feed_horn_outer_radius_m < sensor_outer_radius_m:
                positions_m.append(
                    pos_xy_m + np.array([0, 0, sensor_distance_m])
                )
    return np.array(positions_m)


def regular_polygon(n, rotation_rad=0):
    x = []
    y = []
    for phi in np.linspace(0, 2.0 * np.pi, n, endpoint=False):
        x.append(np.cos(phi + rotation_rad))
        y.append(np.sin(phi + rotation_rad))
    return np.array([x, y, np.zeros(n)]).T


def make_sensor(
    sensor_outer_radius_m,
    sensor_distance_m,
    feed_horn_inner_radius_m,
    feed_horn_transmission,
    feed_horn_oversampling_order,
):
    return camera.make_camera(
        sensor_outer_radius_m=sensor_outer_radius_m,
        sensor_distance_m=sensor_distance_m,
        feed_horn_inner_radius_m=feed_horn_inner_radius_m,
        feed_horn_transmission=feed_horn_transmission,
        feed_horn_oversampling_order=feed_horn_oversampling_order,
    )


def _assert_almost_linear_spacing(x, relative_epsilon=1e-6):
    dx = np.gradient(x)
    assert np.std(dx) < relative_epsilon * np.mean(dx)


def make_sensor_in_region_of_interest(
    x_bin_edges_m,
    y_bin_edges_m,
    sensor_distance_m,
    feed_horn_transmission,
):
    _assert_almost_linear_spacing(x_bin_edges_m)
    _assert_almost_linear_spacing(y_bin_edges_m)

    x_bin_width_m = np.mean(np.gradient(x_bin_edges_m))
    y_bin_width_m = np.mean(np.gradient(y_bin_edges_m))
    bin_area_m2 = x_bin_width_m * y_bin_width_m

    xbin = binning_utils.Binning(x_bin_edges_m)
    ybin = binning_utils.Binning(y_bin_edges_m)

    imse = {}
    imse["__type__"] = "region_of_interest"
    imse["region_of_interest"] = {}
    imse["region_of_interest"]["x_bin_edges_m"] = np.array(x_bin_edges_m)
    imse["region_of_interest"]["y_bin_edges_m"] = np.array(y_bin_edges_m)

    imse["feed_horn_positions_m"] = []
    for ix in range(xbin["num"]):
        for iy in range(ybin["num"]):
            _x = xbin["centers"][ix]
            _y = ybin["centers"][iy]
            _z = sensor_distance_m
            imse["feed_horn_positions_m"].append([_x, _y, _z])
    imse["feed_horn_positions_m"] = np.asarray(imse["feed_horn_positions_m"])

    imse["num_feed_horns"] = imse["feed_horn_positions_m"].shape[0]
    imse["feed_horn_transmission"] = feed_horn_transmission
    imse["feed_horn_area_m2"] = bin_area_m2

    imse["num_scatter_centers_per_feed_horn"] = 1
    imse["feed_horn_relative_scatter_center_positions_m"] = np.array(
        [[0, 0, 0]]
    )
    imse["lnb_relative_scatter_center_positions_m"] = np.array([[0, 0, 0]])
    imse["feed_horn_scatter_center_area_m2"] = imse["feed_horn_area_m2"]
    imse["low_noise_block_effective_area_m2"] = imse["feed_horn_area_m2"]

    imse["sensor_distance_m"] = sensor_distance_m
    return imse


def make_matrix(
    mirror,
    sensor,
    speed_of_light_m_per_s,
):
    """
    Estimate the imaging matrix which propagates spherical waves from the
    mirror's probing antennas to the sensor's feed-horns.

    Parameters
    ----------
    mirror : dict
        Positions of the Huygens probes on the imaging mirror.
    sensor : dict
        Positions of the feed horns in the image-sensor.
    speed_of_light_m_per_s : float
        The speed of light between the imaging reflector and the image-sensor.
    """
    assert speed_of_light_m_per_s > 0.0

    distances_m = scipy.spatial.distance_matrix(
        sensor["feed_horn_positions_m"],
        mirror["scatter_center_positions_m"],
    ).astype(np.float32)

    imma = {}
    imma["speed_of_light_m_per_s"] = speed_of_light_m_per_s
    imma["distances_m"] = distances_m
    imma["time_delays_s"] = distances_m / speed_of_light_m_per_s
    return imma


HUYGENS_PROPAGATORS = ["kirchhoff", "legacy"]
FEED_HORN_COMBINATIONS = ["mean", "eq22"]


def make_telescope(
    mirror,
    sensor,
    lnb,
    speed_of_light_m_per_s,
    huygens_propagator="kirchhoff",
    huygens_max_frequency_Hz=None,
    feed_horn_combination="mean",
    position_m=None,
    pointing=None,
):
    """
    Parameters
    ----------
    position_m : array (3,) or None
        Position of the mirror's vertex in the ground frame (x north, y west,
        z up, relative to the observation level). Default: origin.
    pointing : dict or None
        Direction the optical axis points to (towards the sky), as
        {"azimuth_rad", "zenith_rad"} in the ground frame, azimuth from x
        (north) towards y (west). Default: zenith. To look at an air shower,
        use pointing_towards_airshower(primary_particle).
    huygens_propagator : str
        'kirchhoff' (default): Kirchhoff/Huygens-Fresnel kernel
        A_SM K / (2 pi c r) applied to dE/dt with exact delays. No calibration
        factor is needed or allowed.
        'legacy': the original weights
        sqrt(A_SM/A_SF) sqrt(Q/N) sqrt(1/M) sqrt(v) with linearly interpolated
        delays, which needs the fitted mirror_to_camera_energy_scale_factor u.
        Kept only to reproduce earlier results; its energy response scales
        with 1/frequency^2.
    huygens_max_frequency_Hz : float or None
        Only for 'kirchhoff'. Band limit of the propagated fields, to save
        compute time. None keeps all frequencies up to Nyquist.
    feed_horn_combination : str
        How the N electric fields sampled across a pixel's opening become the
        pixel's electric field.
        'mean' (default): the mean of the N field vectors, i.e. the field
        averaged over the pixel's opening. Linear: it creates no frequencies,
        and assumes no particular antenna (all three components are kept).
        'eq22': the original signed-square combination (paper Eq. 20-22).
        It is nonlinear and mixes frequencies when the N fields differ.
        Kept only to reproduce earlier results.
    """
    assert (
        feed_horn_combination in FEED_HORN_COMBINATIONS
    ), f"feed_horn_combination '{feed_horn_combination}' not in {FEED_HORN_COMBINATIONS}"
    assert (
        huygens_propagator in HUYGENS_PROPAGATORS
    ), f"huygens_propagator '{huygens_propagator}' not in {HUYGENS_PROPAGATORS}"
    tele = {}
    tele["huygens_propagator"] = huygens_propagator
    tele["huygens_max_frequency_Hz"] = huygens_max_frequency_Hz
    tele["feed_horn_combination"] = feed_horn_combination
    tele["position_m"] = (
        np.zeros(3) if position_m is None else np.asarray(position_m, dtype=float)
    )
    assert tele["position_m"].shape == (3,)
    if pointing is None:
        pointing = {"azimuth_rad": 0.0, "zenith_rad": 0.0}
    tele["pointing"] = {
        "azimuth_rad": float(pointing["azimuth_rad"]),
        "zenith_rad": float(pointing["zenith_rad"]),
    }
    tele["sensor"] = sensor
    tele["mirror"] = mirror
    tele["lnb"] = lnb
    tele["matrix"] = make_matrix(
        mirror=mirror,
        sensor=sensor,
        speed_of_light_m_per_s=speed_of_light_m_per_s,
    )
    if tele["sensor"]["__type__"] == "camera":
        tele["trigger"] = {}
        tele["trigger"]["pixel_summation"] = find_neighbors(
            positions_xy=tele["sensor"]["feed_horn_positions_m"][:, 0:2],
            max_num_neighbors=7,
            integration_radius=tele["sensor"]["camera"][
                "feed_horn_inner_radius_m"
            ]
            * 2.1,
        )

    tele["airy_half_angle_rad"] = calculate_airy_angle(tele)
    tele["airy_radius_in_focal_plane_m"] = (
        calculate_airy_disk_radius_in_focal_plane(tele)
    )
    return tele


def make_telescope_like_other_but_different_sensor(telescope, sensor):
    return make_telescope(
        mirror=copy.copy(telescope["mirror"]),
        sensor=sensor,
        lnb=copy.copy(telescope["lnb"]),
        speed_of_light_m_per_s=copy.copy(
            telescope["matrix"]["speed_of_light_m_per_s"]
        ),
        huygens_propagator=telescope.get("huygens_propagator", "kirchhoff"),
        huygens_max_frequency_Hz=telescope.get(
            "huygens_max_frequency_Hz", None
        ),
        feed_horn_combination=telescope.get("feed_horn_combination", "mean"),
        position_m=copy.copy(telescope.get("position_m", None)),
        pointing=copy.copy(telescope.get("pointing", None)),
    )


def propagate_electric_field_from_mirror_to_region_of_interest_sensor(
    telescope,
    mirror_electric_fields,
    num_time_slices,
):
    """
    # How to add up the electric fields ?
    #====================================
    Delays of the fields are defined by the distances between the
    scatter-centers on the mirror and the feed-horns in the sensor.

    The electric field amplitude weights are:
        sqrt(1/num_scatter_centers_in_mirror) *
        sqrt(area_mirror_scatter/area_feed_horn)
    """
    E_mirror = mirror_electric_fields
    E_sensor = time_series.zeros(
        time_slice_duration_s=E_mirror.time_slice_duration_s,
        num_time_slices=num_time_slices,
        num_channels=telescope["sensor"]["num_feed_horns"],
        num_components=E_mirror.num_components,
        global_start_time_s=E_mirror.global_start_time_s
        + np.min(telescope["matrix"]["time_delays_s"]),
        si_unit=E_mirror.si_unit,
        dtype=E_mirror.dtype,
    )

    relative_time_delays_s = telescope["matrix"]["time_delays_s"] - np.min(
        telescope["matrix"]["time_delays_s"]
    )

    feed_horn_area_m2 = telescope["sensor"]["feed_horn_area_m2"]
    mirror_scatter_area_m2 = telescope["mirror"]["scatter_center_area_m2"]

    N_scatter = telescope["mirror"]["num_scatter_centers"]

    e_field_scaling = np.sqrt(1.0 / N_scatter) * np.sqrt(
        mirror_scatter_area_m2 / feed_horn_area_m2
    )

    for ise in range(telescope["sensor"]["num_feed_horns"]):
        for imi in range(telescope["mirror"]["num_scatter_centers"]):
            # timing
            # ------
            time_delay_s = relative_time_delays_s[ise, imi]

            slice_delay = int(
                np.round(time_delay_s / E_sensor.time_slice_duration_s)
            )

            # amplitude
            # ---------
            for dim in range(3):
                signal.add_first_to_second_at_int(
                    first=E_mirror[imi, :, dim],
                    second=E_sensor[ise, :, dim],
                    at=slice_delay,
                )

        for dim in range(3):
            E_sensor[ise, :, dim] *= e_field_scaling

    return E_sensor


def get_feed_horn_scatter_center_positions_m(telescope):
    """
    Positions of the camera screen's scatter centers, ordered as
    ifh * num_scatter_centers_per_feed_horn + isu.
    """
    camera = telescope["sensor"]
    fh = np.asarray(camera["feed_horn_positions_m"], dtype=float)
    rel = np.asarray(
        camera["feed_horn_relative_scatter_center_positions_m"], dtype=float
    )
    return (fh[:, None, :] + rel[None, :, :]).reshape(-1, 3)


def propagate_electric_field_from_mirror_to_sensor(
    telescope,
    mirror_electric_fields,
    num_time_slices,
):
    """
    Propagate the electric fields from the mirror's scatter centers to the
    camera screen's scatter centers using telescope["huygens_propagator"].
    """
    method = telescope.get("huygens_propagator", "kirchhoff")
    if method == "kirchhoff":
        return propagate_electric_field_from_mirror_to_sensor_kirchhoff(
            telescope=telescope,
            mirror_electric_fields=mirror_electric_fields,
            num_time_slices=num_time_slices,
        )
    elif method == "legacy":
        return propagate_electric_field_from_mirror_to_sensor_legacy(
            telescope=telescope,
            mirror_electric_fields=mirror_electric_fields,
            num_time_slices=num_time_slices,
        )
    else:
        raise ValueError(f"Unknown huygens_propagator '{method}'.")


def propagate_electric_field_from_mirror_to_sensor_kirchhoff(
    telescope,
    mirror_electric_fields,
    num_time_slices,
):
    """
    Kirchhoff / Huygens-Fresnel propagation, see module huygens.
    The output has the same layout, time window and start time as the legacy
    propagation, but needs no calibration factor.
    """
    camera = telescope["sensor"]
    mirror = telescope["mirror"]
    E_mirror = mirror_electric_fields
    c = telescope["matrix"]["speed_of_light_m_per_s"]
    min_time_delay_s = np.min(telescope["matrix"]["time_delays_s"])

    screen_positions_m = get_feed_horn_scatter_center_positions_m(telescope)
    weights, distances_m = huygens.make_amplitude_weights(
        mirror_positions_m=mirror["scatter_center_positions_m"],
        mirror_scatter_center_area_m2=mirror["scatter_center_area_m2"],
        screen_positions_m=screen_positions_m,
        speed_of_light_m_per_s=c,
        focal_point_m=[0.0, 0.0, mirror["focal_length_m"]],
    )

    E_out = time_series.zeros(
        time_slice_duration_s=E_mirror.time_slice_duration_s,
        num_time_slices=num_time_slices,
        num_channels=screen_positions_m.shape[0],
        num_components=E_mirror.num_components,
        global_start_time_s=E_mirror.global_start_time_s + min_time_delay_s,
        si_unit=E_mirror.si_unit,
        dtype=E_mirror.dtype,
    )
    E_out._x[:] = huygens.propagate(
        mirror_fields=E_mirror._x,
        mirror_time_slice_duration_s=E_mirror.time_slice_duration_s,
        mirror_global_start_time_s=E_mirror.global_start_time_s,
        weights=weights,
        distances_m=distances_m,
        speed_of_light_m_per_s=c,
        output_global_start_time_s=E_out.global_start_time_s,
        output_num_time_slices=num_time_slices,
        max_frequency_Hz=telescope.get("huygens_max_frequency_Hz", None),
    )
    return E_out


def propagate_electric_field_from_mirror_to_sensor_legacy(
    telescope,
    mirror_electric_fields,
    num_time_slices,
):
    """
    Original propagation (Mueller et al. 2027, Eq. 12 and 19).
    Its energy response scales with 1/frequency^2 and needs the fitted
    mirror_to_camera_energy_scale_factor u. Kept to reproduce old results.
    """
    assert (
        0.0
        < telescope["calibration"][
            "point_spread_function_quantile_contained_in_feed_horn"
        ]["watershed"]
        <= 1.0
    )

    camera = telescope["sensor"]
    mirror = telescope["mirror"]

    min_time_delay_s = np.min(telescope["matrix"]["time_delays_s"])

    E_mirror = mirror_electric_fields

    point_spread_function_quantile_contained_in_feed_horn_scatter = (
        telescope["calibration"][
            "point_spread_function_quantile_contained_in_feed_horn"
        ]["watershed"]
        / camera["num_scatter_centers_per_feed_horn"]
    )

    psf_containment_mirror_to_feed_horn_scatter_E_field_scaling = np.sqrt(
        point_spread_function_quantile_contained_in_feed_horn_scatter
    )

    geometric_mirror_to_feed_horn_scatter_E_field_scaling = np.sqrt(
        mirror["scatter_center_area_m2"]
        / camera["feed_horn_scatter_center_area_m2"]
    )

    summation_E_field_scaling = np.sqrt(1.0 / (mirror["num_scatter_centers"]))

    mirror_to_feed_horn_E_field_scaling = (
        geometric_mirror_to_feed_horn_scatter_E_field_scaling
        * psf_containment_mirror_to_feed_horn_scatter_E_field_scaling
        * summation_E_field_scaling
    )

    relative_Huygens_E_field_scaling = np.sqrt(
        compute_relative_Huygens_weights_propotional_to_energy(
            telescope_matrix_distances_m=telescope["matrix"]["distances_m"]
        )
    )

    E_feed_horns_scatters = time_series.zeros(
        time_slice_duration_s=E_mirror.time_slice_duration_s,
        num_time_slices=num_time_slices,
        num_channels=(
            camera["num_feed_horns"]
            * camera["num_scatter_centers_per_feed_horn"]
        ),
        num_components=E_mirror.num_components,
        global_start_time_s=E_mirror.global_start_time_s + min_time_delay_s,
        si_unit=E_mirror.si_unit,
        dtype=E_mirror.dtype,
    )

    for ifh in range(camera["num_feed_horns"]):
        E_feed_horn = time_series.zeros_like(
            other=E_feed_horns_scatters,
            num_channels=camera["num_scatter_centers_per_feed_horn"],
        )

        # from mirror to feed horn
        # ------------------------
        for isu in range(camera["num_scatter_centers_per_feed_horn"]):
            for imi in range(mirror["num_scatter_centers"]):

                # timing
                # ------
                feed_horn_scatter_center_position_vector_m = (
                    camera["feed_horn_positions_m"][ifh]
                    + camera["feed_horn_relative_scatter_center_positions_m"][
                        isu
                    ]
                )
                mirror_to_feed_horn_vector_m = (
                    feed_horn_scatter_center_position_vector_m
                    - mirror["scatter_center_positions_m"][imi]
                )
                mirror_sensor_distance_m = np.linalg.norm(
                    mirror_to_feed_horn_vector_m
                )

                time_delay_s = (
                    mirror_sensor_distance_m
                    / telescope["matrix"]["speed_of_light_m_per_s"]
                )
                relative_time_delay_s = time_delay_s - min_time_delay_s

                slice_delay = (
                    relative_time_delay_s / E_mirror.time_slice_duration_s
                )

                # amplitude
                # ---------
                signal.add_first_to_second_at_float(
                    first=mirror_to_feed_horn_E_field_scaling
                    * relative_Huygens_E_field_scaling[ifh, imi]
                    * E_mirror[imi],
                    second=E_feed_horn[isu],
                    at=slice_delay,
                )

        # copy output
        # -----------
        for isu in range(camera["num_scatter_centers_per_feed_horn"]):
            iii = ifh * camera["num_scatter_centers_per_feed_horn"] + isu
            E_feed_horns_scatters[iii] = E_feed_horn[isu]

    return E_feed_horns_scatters


def camera_screen_scatter_centers_to_feed_horns(
    E_feed_horns_scatters, telescope
):
    """
    Combine the N electric fields sampled across each pixel's opening into
    one electric field per pixel, using telescope["feed_horn_combination"].
    """
    method = telescope.get("feed_horn_combination", "mean")
    if method == "mean":
        return camera_screen_scatter_centers_to_feed_horns_mean(
            E_feed_horns_scatters=E_feed_horns_scatters, telescope=telescope
        )
    elif method == "eq22":
        return camera_screen_scatter_centers_to_feed_horns_eq22(
            E_feed_horns_scatters=E_feed_horns_scatters, telescope=telescope
        )
    else:
        raise ValueError(f"Unknown feed_horn_combination '{method}'.")


def camera_screen_scatter_centers_to_feed_horns_mean(
    E_feed_horns_scatters, telescope
):
    """
    Pixel field = mean of the N field vectors across the pixel's opening
    (all components). Linear and antenna-agnostic: for a field that is the
    same at all N points it returns that field exactly; where the field varies
    across the opening, the parts that are out of phase average out.

    The pixel's energy computed from this field with the pixel area is what
    an ideal, uniformly illuminated aperture of that size would receive. The
    energy arriving on the opening regardless of antenna (an upper bound for
    any antenna) is the sum over the N points, see
    incoherent_energy_per_feed_horn.
    """
    camera = telescope["sensor"]
    K = camera["num_feed_horns"]
    N = camera["num_scatter_centers_per_feed_horn"]
    E_feed_horns = time_series.zeros_like(
        other=E_feed_horns_scatters, num_channels=K
    )
    x = E_feed_horns_scatters._x
    assert x.shape[0] == K * N
    E_feed_horns._x[:] = x.reshape(K, N, x.shape[1], x.shape[2]).mean(axis=1)
    return E_feed_horns


def incoherent_energy_per_feed_horn(energy_per_scatter_center, telescope):
    """
    Sum of the energies at the N points of each pixel's opening: the energy
    arriving on the opening, independent of any antenna model.
    """
    camera = telescope["sensor"]
    K = camera["num_feed_horns"]
    N = camera["num_scatter_centers_per_feed_horn"]
    e = np.asarray(energy_per_scatter_center)
    assert e.shape[0] == K * N
    return e.reshape(K, N).sum(axis=1)


def camera_screen_scatter_centers_to_feed_horns_eq22(
    E_feed_horns_scatters, telescope
):
    """
    Original combination (Mueller et al. 2027, Eq. 20-22): signed squares of
    the N fields, summed, then a signed square root. Nonlinear: when the N
    fields differ it creates sum and difference frequencies (intermodulation).
    Kept only to reproduce earlier results.
    """
    camera = telescope["sensor"]

    E_feed_horns = time_series.zeros_like(
        other=E_feed_horns_scatters, num_channels=camera["num_feed_horns"]
    )

    w = np.sqrt(1.0 / camera["num_scatter_centers_per_feed_horn"])

    for ifh in range(camera["num_feed_horns"]):
        for isu in range(camera["num_scatter_centers_per_feed_horn"]):
            iii = ifh * camera["num_scatter_centers_per_feed_horn"] + isu

            signal.add_first_to_second_at_int(
                first=element_wise_power(
                    x=E_feed_horns_scatters[iii],
                    p=2,
                ),
                second=E_feed_horns[ifh],
                at=0,
            )

        E_feed_horns[ifh] = element_wise_power(
            x=E_feed_horns[ifh],
            p=0.5,
        )

    for ifh in range(camera["num_feed_horns"]):
        E_feed_horns[ifh] *= w

    return E_feed_horns


def element_wise_power(x, p):
    n = np.linalg.norm(x, axis=1)
    assert x.shape[0] == n.shape[0]
    out = np.zeros_like(x)
    for s in range(x.shape[0]):
        if n[s] > 0.0:
            out[s] = x[s] * n[s] ** (p - 1)
    return out


def find_neighbors(positions_xy, max_num_neighbors, integration_radius):
    assert integration_radius > 0.0
    assert max_num_neighbors > 0
    tree = scipy.spatial.cKDTree(data=positions_xy)
    mask = []
    for pos_xy in positions_xy:
        dd, nn = tree.query(
            x=pos_xy,
            k=max_num_neighbors,
            distance_upper_bound=integration_radius,
        )
        nn_out = []
        for i in range(len(nn)):
            if dd[i] < integration_radius:
                nn_out.append(nn[i])
        mask.append(nn_out)
    return mask


def calculate_airy_angle(telescope):
    f_Hz = np.mean(
        lownoiseblock.input_frequency_start_stop_Hz(telescope["lnb"])
    )

    return theory.airy_angle(
        mirror_diameter=2.0 * telescope["mirror"]["outer_radius_m"],
        wavelength=signal.frequency_to_wavelength(f_Hz),
    )


def calculate_airy_disk_radius_in_focal_plane(telescope):
    theta_rad = calculate_airy_angle(telescope=telescope)
    return np.arctan(theta_rad) * telescope["mirror"]["focal_length_m"]


# Pointing of the telescope
# =========================
# Telescope frame: optical axis +z, mirror vertex at the origin (as the mirror
# and camera are built). Ground frame: x magnetic north, y west, z up, origin
# on the observation level, as CORSIKA-CoREAS uses it.


def rotation_matrix_from_pointing(azimuth_rad, zenith_rad):
    """
    Rotation R from the telescope frame to the ground frame:
    R @ [0, 0, 1] is the pointing direction
    [cos(az) sin(zd), sin(az) sin(zd), cos(zd)].
    """
    ca, sa = np.cos(azimuth_rad), np.sin(azimuth_rad)
    cz, sz = np.cos(zenith_rad), np.sin(zenith_rad)
    Ry = np.array([[cz, 0.0, sz], [0.0, 1.0, 0.0], [-sz, 0.0, cz]])
    Rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ Ry


def get_rotation_telescope_to_ground(telescope):
    p = telescope.get("pointing", {"azimuth_rad": 0.0, "zenith_rad": 0.0})
    return rotation_matrix_from_pointing(
        azimuth_rad=p["azimuth_rad"], zenith_rad=p["zenith_rad"]
    )


def pointing_towards_airshower(primary_particle):
    """
    Pointing that looks back at where an air shower comes from.

    CORSIKA's THETAP/PHIP (primary_particle zenith_rad/azimuth_rad) give the
    direction of the primary's momentum, i.e. where it travels to: its
    horizontal direction is (cos PHIP, sin PHIP). The shower comes from the
    opposite direction, azimuth PHIP + pi, at the same zenith.
    """
    return {
        "azimuth_rad": float(
            np.mod(primary_particle["azimuth_rad"] + np.pi, 2.0 * np.pi)
        ),
        "zenith_rad": float(primary_particle["zenith_rad"]),
    }


def mirror_positions_ground(telescope):
    """Mirror scatter centers in the ground frame."""
    R = get_rotation_telescope_to_ground(telescope)
    xyz = telescope["mirror"]["scatter_center_positions_m"]
    return xyz @ R.T + telescope.get("position_m", np.zeros(3))


def sensor_positions_ground(telescope):
    """Feed horn centers in the ground frame."""
    R = get_rotation_telescope_to_ground(telescope)
    xyz = telescope["sensor"]["feed_horn_positions_m"]
    return xyz @ R.T + telescope.get("position_m", np.zeros(3))


def rotate_electric_fields_ground_to_telescope(electric_fields, telescope):
    """
    Returns a copy of the time series with its field vectors expressed in the
    telescope frame: E_telescope = R^T E_ground. Energies are unchanged; the
    x- and y-components become the camera's transverse components.
    """
    R = get_rotation_telescope_to_ground(telescope)
    out = time_series.zeros_like(other=electric_fields)
    x = electric_fields._x
    assert x.shape[2] == 3
    # row vectors: e_tel = e_ground @ R
    out._x[:] = (x.reshape(-1, 3) @ R).reshape(x.shape).astype(x.dtype)
    return out
