# Huygens propagator fix (branch `fix/kirchhoff-huygens-propagator`)

## What was wrong

The mirror -> camera propagation (`telescope.propagate_electric_field_from_mirror_to_sensor`,
paper Eq. 12 and 19) summed the mirror fields with weights

    sqrt(A_SM/A_SF) * sqrt(Q/N) * sqrt(1/M) * sqrt(v_mn)

times the fitted factor sqrt(u). The Huygens-Fresnel (Kirchhoff) kernel is
A_SM K / (lambda r), i.e. A_SM K / (2 pi c r) applied to dE/dt in the time
domain. The missing 1/lambda makes the energy response scale as 1/nu^2. The
fitted u (Table 4) compensates this only at the calibration frequency:

* inside the LNB band the needed u varies by about +-25 %
  (Medium: 3.93 / 4.83 / 5.68 at 10.64 / 11.70 / 12.76 GHz),
* outside it the error grows as (nu_cal/nu)^2: with u = 6.7 applied, the
  Large telescope's camera energy is too high by about 25x at 3 GHz and
  about 100x at 1.5 GHz.

In addition, `calculate_total_energy_from_config` counted the energy of the
linear amplitude ramps of the calibration pulse as P*T/2 instead of P*T/3,
overstating the expected energy (and u) by 5.9 %.

## What changed

* `huygens.py` (new): Kirchhoff propagation, weight A_SM K / (2 pi c r) on
  dE/dt, delays applied exactly in the frequency domain (no linear
  interpolation between time slices, which lost 11-14 % of the coherent power
  in the Ku band), obliquity K = (1 + cos chi)/2.
* `telescope.make_telescope(..., huygens_propagator="kirchhoff")`. The old code
  is kept as `huygens_propagator="legacy"` to reproduce published results.
  Telescope JSON configs may set `"huygens_propagator"` and
  `"huygens_max_frequency_Hz"` (band limit, saves compute time).
* `production.simulate_telescope_response` raises a `ValueError` if a
  `mirror_to_camera_energy_scale_factor != 1` is passed with `kirchhoff`.
* `calibration.resolve_mirror_to_camera_energy_scale_factor(telescope, path)`
  returns 1.0 for `kirchhoff`, and the fitted u for `legacy`. Used by
  `stars.py`, `defocus.py`, `multis.py`, `scripts/run_telescope_response.py`.
* `calibration_source/plane_wave_in_far_field.py`: ramp energy P*T/3.
* Tests: `tests/test_huygens.py` (exact delayed derivative for one path;
  frequency-independent energy conservation; calibration-pulse energy
  bookkeeping).
* `scripts/validate_huygens_energy_conservation.py`: end-to-end check through
  `simulate_telescope_response` for both propagators.

## Validation (on-axis plane wave, end to end)

`ratio_screen`: total energy on a fine screen grid (+-4 Airy radii) / energy on
the mirror. `floor`: incoherent energy from sampling the mirror with M points
(computed from the weights; a continuous mirror has none).

| telescope | frequencies | ratio_screen | floor | legacy u needed |
|---|---|---|---|---|
| Medium | 3, 6, 10.64, 11.70, 12.76 GHz | 0.991-0.999 | 0.069-0.082 | 0.36, 1.35, 3.93, 4.83, 5.68 |
| Large | 3, 10.64, 11.70, 12.76 GHz | 0.967-0.972 | 0.035-0.041 | 0.39, 4.38, 5.21, 6.24 |
| Crome | 1.5, 3.4, 3.8, 4.2 GHz | 1.358-1.402 | 0.060-0.074 | (3.34, 4.28, 5.65 in band) |

The legacy column is 1 / (energy ratio with u = 1) at the feed horns; the paper's
fitted values are 5.8 (Medium) and 6.7 (Large). The remaining gap to Table 4 is
not explained here (candidates: the code's own watershed Q vs. Table 3, the
off-axis linear-fit intercept, the 5.9 % ramp-energy error).

Runtime, full Large camera (12061 screen points, 1952 mirror points, 2948 time
slices), 2-core cloud VM: 1.9 min, or 0.7 min with
`huygens_max_frequency_Hz = 13e9`. Table 7 of the paper: 12 min for the
legacy propagation.

## Known limitations (not fixed here)

* Crome (f/D = 0.36): screen energy minus floor is 1.30, flat in frequency.
  Counting energy as |E|^2/Z on a screen perpendicular to the axis overcounts
  oblique rays (geometric bound <1/cos theta> = 1.84 for Crome, 1.07 for
  Medium), and scalar Kirchhoff is least accurate for such steep rays.
* Sampling floor: every screen point receives incoherent energy of order
  (energy on mirror)/M (paper Sec. 5.6). It is now computable from the weights.
* Feed-horn combination (Eq. 20-22) is unchanged: it sums |E| E of the N
  sub-points (incoherent) instead of their coherent overlap with the horn's
  mode. A modelling decision, left for a separate change.
* The feed-horn level energy ratio (`plot_point_spread_function.py`) uses a
  mask of 2 Airy radii at the LNB band's mean frequency, so off-band it does
  not measure energy conservation.
* `Q` is still computed by `calibration.make_calibration` (a useful PSF
  diagnostic) but no longer enters the propagation.

## Pixel electric field (feed-horn combination)

The N electric fields sampled across a pixel's opening were combined with the
signed-square rule of paper Eq. 20-22. That rule is nonlinear: whenever the N
fields differ (any air shower), it creates sum and difference frequencies. With
CoREAS traces at 13 ps sampling (62 % of the energy above 20 GHz), the mixing
products land in the low bands. For a 1 TeV gamma (Large telescope, 112 m from
the core) it put 7.4x (1-2 GHz), 4.2x (2-4 GHz), 2.8x (4-8 GHz), 1.3x (8-12 GHz)
too much energy into the pixels and lowered the 1-2 GHz image contrast
(peak/median) from 479 to 58.

Now, without assuming an antenna (`feed_horn_combination="mean"`, default):

* `feed_horns/electric_fields.tar`: the pixel's electric field = mean of the N
  field vectors over its opening, all three components. Linear, creates no
  frequencies; a field that is the same over the opening is returned exactly.
* `feed_horns/energy.npy`: energy of that field over the pixel area.
* `feed_horns/energy_incoherent.npy` (new): sum of the energies at the N points,
  i.e. the energy arriving on the opening, an upper bound for any antenna.
* `feed_horns/scatter.electric_fields.tar` (with
  `save_feed_horns_scatter_electric_fields=True`): the N raw fields per pixel,
  to apply any antenna model later.

`feed_horn_combination="eq22"` reproduces the old rule. Tests:
`tests/test_feed_horn_combination.py`.

Note: 7 points per pixel are about one wavelength apart at 12 GHz (Large
telescope). Whether that samples the field over the opening well enough can be
checked with the sensor's `feed_horn_oversampling_order`.
