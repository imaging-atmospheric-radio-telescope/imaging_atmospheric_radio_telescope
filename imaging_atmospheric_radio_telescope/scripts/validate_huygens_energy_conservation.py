#!/usr/bin/env python3
"""
End-to-end check of energy conservation in the mirror -> feed horn step,
through production.simulate_telescope_response (plane-wave source, Huygens
propagation, Eq. 22 feed-horn combination), for both propagators.

Energy-conservation ratio, as defined in
investigations/point_spread_function/scripts/plot_point_spread_function.py:
energy in the feed horns within 2 Airy radii of the brightest feed horn,
divided by the plane wave's energy over the mirror's area.

The camera is cropped to the central feed horns (on-axis source) to keep the
run short; this does not change the ratio.

ratio_screen (kirchhoff only) is the total energy on a fine grid of the camera
screen (+-4 Airy radii), which tests the propagator alone, without the
7-point feed-horn sampling and the Eq. 22 combination.

Usage:
    python validate_huygens_energy_conservation.py OUT_DIR [--telescopes crome medium_size_telescope ...]
                                                   [--frequencies-GHz 1.5 3 6 10.64 11.7 12.76]
                                                   [--with-legacy]
The legacy propagator is run with u = 1 and Q from Table 3 of the paper, so
1/ratio is the factor u it would need at that frequency.
"""
import argparse
import copy
import json
import os
import tempfile
import numpy as np
import imaging_atmospheric_radio_telescope as iart
import imaging_atmospheric_radio_telescope.investigations.point_spread_function.utils

Q_TABLE3 = {
    "crome": 0.52,
    "medium_size_telescope": 0.81,
    "large_size_telescope": 0.84,
}


def airy_radius_in_focal_plane_m(tel, nu_Hz):
    theta = iart.theory.airy_angle(
        mirror_diameter=2.0 * tel["mirror"]["outer_radius_m"],
        wavelength=iart.signal.frequency_to_wavelength(nu_Hz),
    )
    return np.arctan(theta) * tel["mirror"]["focal_length_m"]


def build(key, propagator, nu_Hz):
    cfg = iart.telescopes.init(key)
    cfg["mirror"].pop("comment", None)
    cfg["sensor"].pop("comment", None)
    # crop the camera: enough for 2 Airy radii at nu (and at the LNB band)
    f = cfg["mirror"]["focal_length_m"]
    D = 2 * cfg["mirror"]["outer_radius_m"]
    lam = iart.signal.frequency_to_wavelength(nu_Hz)
    r_need = 1.5 * 2 * f * np.arctan(
        iart.theory.airy_angle(mirror_diameter=D, wavelength=lam)
    )
    cfg["sensor"]["sensor_outer_radius_m"] = min(
        cfg["sensor"]["sensor_outer_radius_m"],
        max(4.0 * cfg["sensor"]["feed_horn_inner_radius_m"], r_need),
    )
    lnb = iart.lownoiseblock.init(cfg["lnb_key"])
    tel = iart.telescope.make_telescope(
        mirror=iart.telescope.make_mirror(**cfg["mirror"]),
        sensor=iart.telescope.make_sensor(**cfg["sensor"]),
        lnb=lnb,
        speed_of_light_m_per_s=iart.signal.SPEED_OF_LIGHT_M_PER_S,
        huygens_propagator=propagator,
    )
    tel["calibration"] = {
        "point_spread_function_quantile_contained_in_feed_horn": {
            "watershed": Q_TABLE3[key]
        }
    }
    return tel


class _Quiet:
    def __getattr__(self, name):
        return lambda *a, **k: None


_QUIET = _Quiet()


def energy_ratio(tel, nu_Hz, work_dir):
    timing = iart.timing_and_sampling.make_timing_from_lnb(
        lnb=tel["lnb"], **iart.timing_and_sampling.default_config()
    )
    pw = iart.calibration_source.plane_wave_in_far_field.make_config()
    pw["sine_wave"]["emission_frequency_Hz"] = nu_Hz
    source = iart.production.radio_from_plane_wave.make_config()
    source["plane_waves"] = {"onaxis": pw}
    iart.production.simulate_telescope_response(
        out_dir=work_dir,
        source_config=source,
        site=iart.calibration.make_site(),
        telescope=tel,
        timing=timing,
        thermal_noise_random_seed=1,
        readout_random_seed=2,
        camera_lnb_random_seed=3,
        stop_after_section="feed_horns",
        logger=_QUIET,
    )
    ene = np.load(os.path.join(work_dir, "feed_horns", "energy.npy"))
    fh = tel["sensor"]["feed_horn_positions_m"]
    i_max = np.argmax(ene)
    d = np.hypot(fh[:, 0] - fh[i_max, 0], fh[:, 1] - fh[i_max, 1])
    expected = iart.calibration_source.plane_wave_in_far_field.calculate_total_energy_from_config(
        config=pw, area_m2=tel["mirror"]["area_m2"]
    )
    # repo definition: 2 Airy radii at the LNB band's mean frequency
    m_repo = d <= 2 * tel["airy_radius_in_focal_plane_m"]
    # frequency-fair definition: 2 Airy radii at the source frequency
    m_nu = d <= 2 * max(
        tel["airy_radius_in_focal_plane_m"],
        airy_radius_in_focal_plane_m(tel, nu_Hz),
    )
    return (
        float(np.sum(ene[m_repo]) / expected),
        float(np.sum(ene[m_nu]) / expected),
    )


def screen_energy_ratio(tel, nu_Hz, work_dir, num_bins=61, num_airy=4.0):
    """
    Total energy on a fine square grid of the camera screen (region of
    interest, +-num_airy Airy radii at nu) divided by the energy collected
    by the mirror. Independent of the feed-horn sampling and Eq. 22.
    """
    r_airy = max(
        airy_radius_in_focal_plane_m(tel, nu_Hz),
        tel["airy_radius_in_focal_plane_m"],
    )
    roi_rad = 2 * num_airy * r_airy / tel["mirror"]["focal_length_m"]
    roi_tel = iart.investigations.point_spread_function.utils.make_telescope_like_other_but_with_region_of_interest_camera(
        source_azimuth_rad=0.0,
        source_zenith_rad=0.0,
        other_telescope=tel,
        region_of_interest_rad=roi_rad,
        num_bins=num_bins,
    )
    timing = iart.timing_and_sampling.make_timing_from_lnb(
        lnb=tel["lnb"], **iart.timing_and_sampling.default_config()
    )
    pw = iart.calibration_source.plane_wave_in_far_field.make_config()
    pw["sine_wave"]["emission_frequency_Hz"] = nu_Hz
    source = iart.production.radio_from_plane_wave.make_config()
    source["plane_waves"] = {"onaxis": pw}
    iart.production.simulate_telescope_response(
        out_dir=work_dir,
        source_config=source,
        site=iart.calibration.make_site(),
        telescope=roi_tel,
        timing=timing,
        thermal_noise_random_seed=1,
        readout_random_seed=2,
        camera_lnb_random_seed=3,
        stop_after_section="feed_horns",
        logger=_QUIET,
    )
    ene = np.load(os.path.join(work_dir, "feed_horns", "energy.npy"))
    expected = iart.calibration_source.plane_wave_in_far_field.calculate_total_energy_from_config(
        config=pw, area_m2=tel["mirror"]["area_m2"]
    )
    # Incoherent floor from sampling the mirror with M discrete points:
    # sum_q dA sum_m |A_SM K / (lambda r)|^2 / A_mirror. A continuous mirror has none.
    w, _ = iart.huygens.make_amplitude_weights(
        mirror_positions_m=tel["mirror"]["scatter_center_positions_m"],
        mirror_scatter_center_area_m2=tel["mirror"]["scatter_center_area_m2"],
        screen_positions_m=iart.telescope.get_feed_horn_scatter_center_positions_m(
            roi_tel
        ),
        speed_of_light_m_per_s=iart.signal.SPEED_OF_LIGHT_M_PER_S,
        focal_point_m=[0.0, 0.0, tel["mirror"]["focal_length_m"]],
    )
    omega = 2 * np.pi * nu_Hz
    floor = (
        roi_tel["sensor"]["feed_horn_area_m2"]
        * np.sum((w * omega) ** 2)
        / tel["mirror"]["area_m2"]
    )
    return float(np.sum(ene) / expected), float(floor)


def geometric_obliquity_overcount(tel):
    """
    <1/cos(theta)> over the mirror's projected area, theta being the angle of
    the reflected ray to the optical axis at the focus. Energy counted as
    |E|^2/Z on a screen perpendicular to the axis exceeds the power through
    it by up to this factor (geometric-optics estimate).
    """
    P = tel["mirror"]["scatter_center_positions_m"]
    rho = np.hypot(P[:, 0], P[:, 1])
    theta = 2 * np.arctan(rho / (2 * tel["mirror"]["focal_length_m"]))
    return float(np.mean(1 / np.cos(theta)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument(
        "--telescopes",
        nargs="+",
        default=["crome", "medium_size_telescope", "large_size_telescope"],
    )
    ap.add_argument("--frequencies-GHz", nargs="+", type=float, default=None)
    ap.add_argument("--with-legacy", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    rows = []
    for key in args.telescopes:
        lnb = iart.lownoiseblock.init(iart.telescopes.init(key)["lnb_key"])
        lo, hi = iart.lownoiseblock.input_frequency_start_stop_Hz(lnb)
        if args.frequencies_GHz is None:
            nus = list(np.linspace(lo, hi, 3)) + [lo / 2, lo / 4]
        else:
            nus = [1e9 * f for f in args.frequencies_GHz]
        props = ["kirchhoff"] + (["legacy"] if args.with_legacy else [])
        for prop in props:
            for nu in sorted(nus):
                tel = build(key, prop, nu)
                with tempfile.TemporaryDirectory() as tmp:
                    r_repo, r_nu = energy_ratio(tel, nu, os.path.join(tmp, "run"))
                r_screen = r_floor = float("nan")
                if prop == "kirchhoff":
                    with tempfile.TemporaryDirectory() as tmp:
                        r_screen, r_floor = screen_energy_ratio(
                            tel, nu, os.path.join(tmp, "run")
                        )
                row = dict(
                    telescope=key,
                    propagator=prop,
                    nu_GHz=nu / 1e9,
                    ratio_screen=r_screen,
                    ratio_screen_sampling_floor=r_floor,
                    ratio_screen_minus_floor=r_screen - r_floor,
                    geometric_obliquity_overcount=geometric_obliquity_overcount(tel),
                    num_mirror_scatter_centers=int(tel["mirror"]["num_scatter_centers"]),
                    ratio_repo_mask=r_repo,
                    ratio_nu_mask=r_nu,
                    num_feed_horns=int(tel["sensor"]["num_feed_horns"]),
                )
                print(json.dumps(row), flush=True)
                rows.append(row)
    with open(os.path.join(args.out_dir, "energy_conservation.json"), "wt") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
