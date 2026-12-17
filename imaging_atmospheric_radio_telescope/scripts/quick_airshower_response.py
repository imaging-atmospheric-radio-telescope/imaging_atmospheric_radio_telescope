#!/usr/bin/env python3
"""
Quick air-shower run: CORSIKA-CoREAS fields on the mirror, Huygens propagation
to the feed horns, camera images in frequency bands.

No PSF-investigation directory or calibration file is needed: the telescope is
built directly from its config, with the 'kirchhoff' propagator by default.

Example (1 TeV gamma, vertical, telescope ~112 m from the core, Large telescope):
    python quick_airshower_response.py ~/iart_runs/gamma_1TeV

    python quick_airshower_response.py OUT_DIR --particle proton --energy-TeV 10 \\
        --core-north-m 100 --core-west-m 50 --telescope medium_size_telescope

    # also rerun only the telescope step with the old propagator (u from Table 4)
    python quick_airshower_response.py OUT_DIR --compare-legacy

Outputs in OUT_DIR:
    kirchhoff/            simulate_telescope_response output (mirror/, feed_horns/)
    legacy/               (with --compare-legacy) same mirror fields, old propagator
    summary.json          energies per band, peak horn, settings
    camera_bands.png      camera images per frequency band (and legacy row)
"""
import argparse
import json
import os
import shutil
import time
import numpy as np
import imaging_atmospheric_radio_telescope as iart
import imaging_atmospheric_radio_telescope.investigations.airshower_response as ashr

BANDS_GHZ = [(1, 2), (2, 4), (4, 8), (8, 12)]
LEGACY_U = {"crome": 4.7, "medium_size_telescope": 5.8, "large_size_telescope": 6.7}
LEGACY_Q = {"crome": 0.52, "medium_size_telescope": 0.81, "large_size_telescope": 0.84}


def build_telescope(key, propagator, pointing=None, position_m=None):
    cfg = iart.telescopes.init(key)
    cfg["mirror"].pop("comment", None)
    cfg["sensor"].pop("comment", None)
    tel = iart.telescope.make_telescope(
        mirror=iart.telescope.make_mirror(**cfg["mirror"]),
        sensor=iart.telescope.make_sensor(**cfg["sensor"]),
        lnb=iart.lownoiseblock.init(cfg["lnb_key"]),
        speed_of_light_m_per_s=iart.signal.SPEED_OF_LIGHT_M_PER_S,
        huygens_propagator=propagator,
        pointing=pointing,
        position_m=position_m,
    )
    if propagator == "legacy":
        # Q of Table 3; only the legacy weights use it
        tel["calibration"] = {
            "point_spread_function_quantile_contained_in_feed_horn": {
                "watershed": LEGACY_Q[key]
            }
        }
    return tel


def run(out_dir, source_config, site, telescope, timing, scale_factor):
    t0 = time.time()
    iart.production.simulate_telescope_response(
        out_dir=out_dir,
        source_config=source_config,
        site=site,
        telescope=telescope,
        timing=timing,
        thermal_noise_random_seed=1,
        readout_random_seed=2,
        camera_lnb_random_seed=3,
        mirror_to_camera_energy_scale_factor=scale_factor,
        stop_after_section="feed_horns",
        save_feed_horns_electric_fields=True,
    )
    return time.time() - t0


def band_energies_eV(out_dir, telescope):
    fh = iart.time_series.read(os.path.join(out_dir, "feed_horns", "electric_fields.tar"))
    out = {}
    for lo, hi in BANDS_GHZ:
        out[f"{lo}-{hi} GHz"] = ashr.compute_energy_freqband(
            E=fh._x.astype(float),
            dt=fh.time_slice_duration_s,
            antenna_effective_area_m2=telescope["sensor"]["feed_horn_area_m2"],
            f_band=(lo * 1e9, hi * 1e9),
        )
    return out


def plot(path, telescope, rows, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LogNorm

    cam = telescope["sensor"]
    verts = cam["camera"]["feed_horn_edge_vertices_m"]
    polys = [verts[e][:, 0:2] for e in cam["camera"]["feed_horn_edge_mapping"]]
    n_rows, n_cols = len(rows), len(BANDS_GHZ)
    fig, axs = plt.subplots(
        n_rows, n_cols, figsize=(3.4 * n_cols, 3.2 * n_rows), squeeze=False
    )
    for r, (row_name, energies) in enumerate(rows):
        for c, band in enumerate(energies):
            ax = axs[r, c]
            e = energies[band]
            vmax = max(np.max(e), 1e-300)
            pc = PolyCollection(
                polys, array=np.clip(e, vmax * 1e-3, None), cmap="viridis",
                norm=LogNorm(vmin=vmax * 1e-3, vmax=vmax), edgecolors="none",
            )
            ax.add_collection(pc)
            ax.set_aspect("equal")
            ax.autoscale_view()
            ax.set_title(f"{row_name}: {band}", fontsize=9)
            ax.set_xlabel("x / m", fontsize=8)
            ax.set_ylabel("y / m", fontsize=8)
            cb = fig.colorbar(pc, ax=ax, fraction=0.046, pad=0.02)
            cb.set_label("energy per feed horn / eV", fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--particle", default="gamma")
    ap.add_argument("--energy-TeV", type=float, default=1.0)
    ap.add_argument("--zenith-deg", type=float, default=0.0)
    ap.add_argument("--azimuth-deg", type=float, default=0.0)
    ap.add_argument("--core-north-m", type=float, default=100.0)
    ap.add_argument("--core-west-m", type=float, default=50.0)
    ap.add_argument("--event-id", type=int, default=1)
    ap.add_argument("--telescope", default="large_size_telescope")
    ap.add_argument("--site", default="karlsruhe")
    ap.add_argument("--compare-legacy", action="store_true")
    ap.add_argument(
        "--pointing", choices=["shower", "zenith"], default="shower",
        help="'shower': point the optical axis back along the shower's arrival "
        "direction (default); 'zenith': straight up, as the published code.",
    )
    ap.add_argument(
        "--mirror-height-m", type=float, default=0.0,
        help="Height of the mirror vertex above the observation level.",
    )
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    source = iart.production.radio_from_airshower.make_config()
    source["event_id"] = args.event_id
    source["primary_particle"] = {
        "key": args.particle,
        "azimuth_rad": np.deg2rad(args.azimuth_deg),
        "zenith_rad": np.deg2rad(args.zenith_deg),
        "core_north_m": args.core_north_m,
        "core_west_m": args.core_west_m,
        "energy_GeV": 1e3 * args.energy_TeV,
    }
    site = iart.sites.init(args.site)

    pointing = (
        iart.telescope.pointing_towards_airshower(source["primary_particle"])
        if args.pointing == "shower"
        else {"azimuth_rad": 0.0, "zenith_rad": 0.0}
    )
    position_m = np.array([0.0, 0.0, args.mirror_height_m])
    tel = build_telescope(args.telescope, "kirchhoff", pointing, position_m)
    z_ground = iart.telescope.mirror_positions_ground(tel)[:, 2]
    print(f"pointing azimuth {np.rad2deg(pointing['azimuth_rad']):.1f} deg, "
          f"zenith {np.rad2deg(pointing['zenith_rad']):.1f} deg; mirror points "
          f"from {z_ground.min():.2f} m to {z_ground.max():.2f} m above the observation level")
    timing = iart.timing_and_sampling.make_timing_from_lnb(
        lnb=tel["lnb"], **iart.timing_and_sampling.default_config()
    )
    r_core = np.hypot(args.core_north_m, args.core_west_m)
    print(f"{args.particle} {args.energy_TeV} TeV, zenith {args.zenith_deg} deg, "
          f"telescope {args.telescope} at {r_core:.1f} m from the core")

    summary = {"args": vars(args), "distance_to_core_m": r_core,
               "pointing": pointing, "runs": {}}
    rows = []

    kdir = os.path.join(out_dir, "kirchhoff")
    dt_k = run(kdir, source, site, tel, timing, 1.0)
    e_k = band_energies_eV(kdir, tel)
    rows.append(("kirchhoff", e_k))
    summary["runs"]["kirchhoff"] = {"runtime_s_incl_corsika": dt_k}

    if args.compare_legacy:
        ldir = os.path.join(out_dir, "legacy")
        if not os.path.exists(os.path.join(ldir, "mirror")):
            os.makedirs(ldir, exist_ok=True)
            shutil.copytree(os.path.join(kdir, "mirror"), os.path.join(ldir, "mirror"))
        tel_l = build_telescope(args.telescope, "legacy", pointing, position_m)
        dt_l = run(ldir, source, site, tel_l, timing, LEGACY_U[args.telescope])
        e_l = band_energies_eV(ldir, tel_l)
        rows.append((f"legacy (u={LEGACY_U[args.telescope]})", e_l))
        summary["runs"]["legacy"] = {"runtime_s": dt_l}

    for name, energies in rows:
        key = "legacy" if name.startswith("legacy") else "kirchhoff"
        summary["runs"][key]["bands"] = {
            band: {
                "total_eV": float(np.sum(e)),
                "max_feed_horn_eV": float(np.max(e)),
                "argmax_feed_horn": int(np.argmax(e)),
            }
            for band, e in energies.items()
        }
    if args.compare_legacy:
        summary["legacy_over_kirchhoff_total_energy"] = {
            band: summary["runs"]["legacy"]["bands"][band]["total_eV"]
            / summary["runs"]["kirchhoff"]["bands"][band]["total_eV"]
            for band in e_k
        }

    with open(os.path.join(out_dir, "summary.json"), "wt") as f:
        json.dump(summary, f, indent=2)
    title = (f"{args.particle} {args.energy_TeV:g} TeV, {args.telescope}, "
             f"{r_core:.0f} m from core, zenith {args.zenith_deg:g} deg, "
             f"pointing: {args.pointing}")
    plot(os.path.join(out_dir, "camera_bands.png"), tel, rows, title)

    print(json.dumps(summary["runs"], indent=1))
    if args.compare_legacy:
        print("legacy / kirchhoff total energy:", json.dumps(summary["legacy_over_kirchhoff_total_energy"]))
    print(f"wrote {out_dir}/summary.json and camera_bands.png")


if __name__ == "__main__":
    main()
