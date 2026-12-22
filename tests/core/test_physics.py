"""Unit tests for ``frheed.core.physics``."""

from __future__ import annotations

import math

import pytest

from frheed.core.physics import (
    camera_constant,
    electron_wavelength_angstrom,
    electron_wavevector_inv_angstrom,
    in_plane_strain,
    lattice_mismatch,
    lattice_spacing_from_streaks,
    refracted_angle_deg,
    strain_relaxation,
    surface_correlation_length_angstrom,
    ternary_composition_from_rates,
)


@pytest.mark.parametrize(
    ("voltage_kv", "expected_rel", "expected_nonrel", "expected_k"),
    [
        (10.0, 0.12205, 0.12264, 51.482),
        (12.0, 0.11131, 0.11196, 56.450),
        (15.0, 0.09941, 0.10014, 63.205),
        (20.0, 0.08589, 0.08672, 73.158),
        (25.0, 0.07663, 0.07757, 81.989),
        (30.0, 0.06979, 0.07081, 90.029),
    ],
)
def test_electron_wavelength_and_wavevector_codata_anchors(
    voltage_kv: float,
    expected_rel: float,
    expected_nonrel: float,
    expected_k: float,
) -> None:
    lam_rel = electron_wavelength_angstrom(voltage_kv, relativistic=True)
    lam_nonrel = electron_wavelength_angstrom(voltage_kv, relativistic=False)
    k_rel = electron_wavevector_inv_angstrom(voltage_kv, relativistic=True)

    assert lam_rel == pytest.approx(expected_rel, abs=1e-5)
    assert lam_nonrel == pytest.approx(expected_nonrel, abs=1e-5)
    assert k_rel == pytest.approx(expected_k, abs=1e-3)
    assert lam_nonrel > lam_rel


@pytest.mark.parametrize("bad_v", [0.0, -15.0, float("nan"), float("inf")])
def test_electron_wavelength_rejects_invalid_voltage(bad_v: float) -> None:
    with pytest.raises(ValueError, match="voltage_kv"):
        electron_wavelength_angstrom(bad_v)


def test_refracted_angle_matches_small_angle_and_limits() -> None:
    # Zero inner potential => no refraction
    assert refracted_angle_deg(1.5, 15.0, 0.0) == pytest.approx(1.5, abs=1e-12)

    # GaAs V0 = 14.5 eV at 15 kV, theta_i = 1.5 deg
    theta_int = refracted_angle_deg(1.5, 15.0, 14.5)
    small_angle = math.degrees(math.sqrt(math.radians(1.5) ** 2 + 14.5 / 15000.0))
    assert theta_int > 1.5
    assert theta_int == pytest.approx(small_angle, rel=1e-3)

    # Zero grazing incidence still refracts to finite critical internal angle
    critical = refracted_angle_deg(0.0, 15.0, 14.5)
    assert critical == pytest.approx(math.degrees(math.sqrt(14.5 / 15000.0)), rel=1e-3)

    with pytest.raises(ValueError, match="incidence_deg"):
        refracted_angle_deg(-1.0, 15.0, 14.5)
    with pytest.raises(ValueError, match="incidence_deg"):
        refracted_angle_deg(95.0, 15.0, 14.5)
    with pytest.raises(ValueError, match="inner_potential_ev"):
        refracted_angle_deg(1.5, 15.0, -5.0)


def test_camera_constant_and_lattice_spacing_roundtrip() -> None:
    # GaAs(001) [110] row spacing d_perp = 3.99749 A, measured S = 120 px
    k_const = camera_constant(120.0, 3.99749)
    assert k_const == pytest.approx(479.6988)
    assert lattice_spacing_from_streaks(120.0, k_const) == pytest.approx(3.99749)

    # Larger lattice constant (InAs) produces smaller streak spacing
    d_inas = lattice_spacing_from_streaks(112.0, k_const)
    assert d_inas > 3.99749

    with pytest.raises(ValueError, match="streak_spacing_px"):
        camera_constant(0.0, 4.0)
    with pytest.raises(ValueError, match="streak_spacing_px"):
        lattice_spacing_from_streaks(-10.0, k_const)


def test_strain_mismatch_and_relaxation() -> None:
    a_sub = 5.65330  # GaAs
    a_bulk = 6.0583  # InAs

    mismatch = lattice_mismatch(a_bulk, a_sub)
    assert mismatch == pytest.approx((a_bulk - a_sub) / a_sub)
    assert mismatch > 0.07

    # Pseudomorphic (a_parallel == a_sub): compressive strain, R = 0
    assert in_plane_strain(a_sub, a_bulk) < 0.0
    assert strain_relaxation(a_sub, a_sub, a_bulk) == pytest.approx(0.0)

    # Fully relaxed (a_parallel == a_bulk): zero strain, R = 1
    assert in_plane_strain(a_bulk, a_bulk) == pytest.approx(0.0)
    assert strain_relaxation(a_bulk, a_sub, a_bulk) == pytest.approx(1.0)

    # Half-relaxed film: R = 0.5
    a_mid = 0.5 * (a_sub + a_bulk)
    assert strain_relaxation(a_mid, a_sub, a_bulk) == pytest.approx(0.5)

    # Undefined for lattice-matched (zero mismatch)
    with pytest.raises(ValueError, match="zero mismatch"):
        strain_relaxation(a_sub, a_sub, a_sub)


def test_surface_correlation_length_and_deconvolution() -> None:
    k_const = 480.0  # px * A
    # No instrumental broadening: xi = K / FWHM
    assert surface_correlation_length_angstrom(5.0, k_const, 0.0) == pytest.approx(96.0)
    # 3-4-5 right triangle deconvolution: sqrt(5^2 - 3^2) = 4 -> xi = 120 A
    assert surface_correlation_length_angstrom(5.0, k_const, 3.0) == pytest.approx(120.0)

    with pytest.raises(ValueError, match="instrument_fwhm_px"):
        surface_correlation_length_angstrom(3.0, k_const, 3.0)
    with pytest.raises(ValueError, match="instrument_fwhm_px"):
        surface_correlation_length_angstrom(2.5, k_const, 3.0)


def test_ternary_composition_from_rates() -> None:
    # Al_0.3 Ga_0.7 As: R_GaAs = 0.7 ML/s, R_AlGaAs = 1.0 ML/s -> x = 0.3
    assert ternary_composition_from_rates(1.0, 0.7) == pytest.approx(0.3)
    assert ternary_composition_from_rates(1.0, 1.0) == pytest.approx(0.0)
    assert ternary_composition_from_rates(1.0, 0.0) == pytest.approx(1.0)

    with pytest.raises(ValueError, match="cannot exceed"):
        ternary_composition_from_rates(0.7, 1.0)
    with pytest.raises(ValueError, match="r_alloy"):
        ternary_composition_from_rates(0.0, 0.0)
