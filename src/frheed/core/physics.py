"""RHEED electron optics, diffraction geometry, strain, and growth-rate physics.

Physical constants follow CODATA 2018/2022 exact SI definitions.
"""

import math

# Exact CODATA 2018/2022 physical constants (SI units)
PLANCK_CONSTANT_J_S: float = 6.62607015e-34
ELECTRON_MASS_KG: float = 9.1093837015e-31
ELEMENTARY_CHARGE_C: float = 1.602176634e-19
SPEED_OF_LIGHT_M_S: float = 299_792_458.0
ANGSTROM_PER_METER: float = 1.0e10

# Absolute tolerance (Angstroms) for detecting zero lattice mismatch between film and substrate
_ZERO_MISMATCH_TOL_ANGSTROM: float = 1e-12


def _validate_positive_finite(value: float, name: str) -> float:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return value


def _validate_nonnegative_finite(value: float, name: str) -> float:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a non-negative finite number, got {value!r}")
    return value


def electron_wavelength_angstrom(voltage_kv: float, *, relativistic: bool = True) -> float:
    """Compute the de Broglie wavelength of electrons accelerated through ``voltage_kv``.

    Uses the relativistic formula by default:

        lambda = h / sqrt(2 * m0 * e * V * (1 + e * V / (2 * m0 * c^2)))

    Args:
        voltage_kv: Accelerating voltage in kilovolts (must be > 0).
        relativistic: If True (default), include the relativistic kinetic-energy correction.

    Returns:
        Electron wavelength in Angstroms.

    Raises:
        ValueError: If ``voltage_kv`` is non-positive or non-finite.
    """
    v_kv = _validate_positive_finite(voltage_kv, "voltage_kv")
    v_volts = v_kv * 1.0e3
    denom = 2.0 * ELECTRON_MASS_KG * ELEMENTARY_CHARGE_C * v_volts
    if relativistic:
        rel_factor = 1.0 + (ELEMENTARY_CHARGE_C * v_volts) / (
            2.0 * ELECTRON_MASS_KG * SPEED_OF_LIGHT_M_S**2
        )
        denom *= rel_factor
    wavelength_m = PLANCK_CONSTANT_J_S / math.sqrt(denom)
    return wavelength_m * ANGSTROM_PER_METER


def electron_wavevector_inv_angstrom(voltage_kv: float, *, relativistic: bool = True) -> float:
    """Compute the electron wavevector magnitude ``k = 2 * pi / lambda`` in inverse Angstroms.

    Args:
        voltage_kv: Accelerating voltage in kilovolts (must be > 0).
        relativistic: If True (default), include the relativistic kinetic-energy correction.

    Returns:
        Electron wavevector magnitude ``k`` in inverse Angstroms (A^-1).

    Raises:
        ValueError: If ``voltage_kv`` is non-positive or non-finite.
    """
    wavelength = electron_wavelength_angstrom(voltage_kv, relativistic=relativistic)
    return 2.0 * math.pi / wavelength


def refracted_angle_deg(
    incidence_deg: float,
    voltage_kv: float,
    inner_potential_ev: float,
) -> float:
    """Compute the internal grazing angle after refraction by the crystal mean inner potential.

    Applies Snell's law for electron refraction at a planar surface with refractive index
    ``n = sqrt(1 + V0 / V)``:

        sin(theta_int) = sqrt((sin^2(theta_i) + V0 / V) / (1 + V0 / V))

    For small grazing angles (``theta_i <= 5 deg``), this agrees with the small-angle form
    ``sqrt(theta_i^2 + V0 / V)`` to better than 0.05% while remaining exact up to 90 deg.

    Args:
        incidence_deg: External grazing incidence angle in degrees (``0 <= angle <= 90``).
        voltage_kv: Electron gun accelerating voltage in kilovolts (``> 0``).
        inner_potential_ev: Crystal mean inner potential ``V0`` in electron-volts (``>= 0``).

    Returns:
        Refracted internal grazing angle in degrees.

    Raises:
        ValueError: If any argument is non-finite or outside its valid physical range.
    """
    inc = _validate_nonnegative_finite(incidence_deg, "incidence_deg")
    if inc > 90:
        raise ValueError(f"incidence_deg must be in [0, 90], got {incidence_deg!r}")
    v_kv = _validate_positive_finite(voltage_kv, "voltage_kv")
    v0 = _validate_nonnegative_finite(inner_potential_ev, "inner_potential_ev")

    theta_rad = math.radians(inc)
    v_ev = v_kv * 1.0e3
    ratio = v0 / v_ev
    sin_int_sq = (math.sin(theta_rad) ** 2 + ratio) / (1.0 + ratio)
    sin_int = math.sqrt(min(1.0, max(0.0, sin_int_sq)))
    return math.degrees(math.asin(sin_int))


def camera_constant(streak_spacing_px: float, row_spacing_angstrom: float) -> float:
    """Calibrate the RHEED camera constant ``K`` in ``px * Angstrom``.

    In small-angle RHEED geometry, electrons of wavelength ``lambda`` (Angstroms) diffract
    from periodic surface atomic rows separated by real-space distance ``d_perp``
    (Angstroms) perpendicular to the incident beam, producing adjacent integer-order
    diffraction streaks separated by ``S`` (pixels) on the detector at effective
    sample-to-screen distance ``L`` (scaled into camera pixels by the lens magnification):

        S / L = lambda / d_perp   =>   K = L * lambda = S * d_perp

    Because ``L`` and optical magnification are fixed for a given chamber and camera setup
    and ``lambda`` is fixed for a given electron-gun accelerating voltage, calibrating ``K``
    once on a known reference substrate (e.g. GaAs(001) along ``[110]`` where
    ``d_perp = a / sqrt(2)``) lets subsequent measurements convert any observed streak
    spacing ``S`` directly into real-space surface lattice spacing via
    ``d_perp = K / S`` (see ``lattice_spacing_from_streaks``) for in-plane strain and
    relaxation tracking during MBE growth.

    Args:
        streak_spacing_px: Measured spacing ``S`` between adjacent integer-order streaks
            on the camera sensor in pixels (``> 0``).
        row_spacing_angstrom: Known real-space surface atomic row spacing ``d_perp``
            perpendicular to the electron beam in Angstroms (``> 0``).

    Returns:
        Calibrated camera constant ``K = S * d_perp`` in ``px * Angstrom``.

    Raises:
        ValueError: If either argument is non-positive or non-finite.
    """
    spacing = _validate_positive_finite(streak_spacing_px, "streak_spacing_px")
    row_d = _validate_positive_finite(row_spacing_angstrom, "row_spacing_angstrom")
    return spacing * row_d


def lattice_spacing_from_streaks(
    streak_spacing_px: float,
    camera_constant_px_angstrom: float,
) -> float:
    """Convert a measured diffraction streak spacing to real-space row spacing ``d_perp = K / S``.

    Args:
        streak_spacing_px: Measured integer-order streak spacing ``S`` in pixels (``> 0``).
        camera_constant_px_angstrom: Calibrated camera constant ``K`` in ``px * Angstrom``
            (``> 0``), obtained from ``camera_constant``.

    Returns:
        Real-space surface atomic row spacing ``d_perp`` in Angstroms.

    Raises:
        ValueError: If either argument is non-positive or non-finite.
    """
    spacing = _validate_positive_finite(streak_spacing_px, "streak_spacing_px")
    k_const = _validate_positive_finite(camera_constant_px_angstrom, "camera_constant_px_angstrom")
    return k_const / spacing


def in_plane_strain(a_parallel: float, a_bulk: float) -> float:
    """Compute dimensionless in-plane strain ``(a_parallel - a_bulk) / a_bulk``.

    Args:
        a_parallel: Measured in-plane lattice spacing of the epitaxial film in Angstroms (``> 0``).
        a_bulk: Unstrained bulk reference lattice spacing of the film in Angstroms (``> 0``).

    Returns:
        Dimensionless in-plane strain (positive for tensile, negative for compressive).

    Raises:
        ValueError: If either argument is non-positive or non-finite.
    """
    a_par = _validate_positive_finite(a_parallel, "a_parallel")
    a_ref = _validate_positive_finite(a_bulk, "a_bulk")
    return (a_par - a_ref) / a_ref


def lattice_mismatch(a_film: float, a_sub: float) -> float:
    """Compute dimensionless lattice mismatch ``(a_film - a_sub) / a_sub``.

    Args:
        a_film: Relaxed bulk lattice constant of the epitaxial film in Angstroms (``> 0``).
        a_sub: Bulk lattice constant of the substrate in Angstroms (``> 0``).

    Returns:
        Dimensionless lattice mismatch ``f = (a_film - a_sub) / a_sub``.

    Raises:
        ValueError: If either argument is non-positive or non-finite.
    """
    a_f = _validate_positive_finite(a_film, "a_film")
    a_s = _validate_positive_finite(a_sub, "a_sub")
    return (a_f - a_s) / a_s


def strain_relaxation(a_parallel: float, a_sub: float, a_bulk: float) -> float:
    """Compute epitaxial strain relaxation ``R = (a_parallel - a_sub) / (a_bulk - a_sub)``.

    ``R = 0`` corresponds to a fully strained (pseudomorphic) film and ``R = 1``
    corresponds to a fully relaxed film.

    Args:
        a_parallel: Measured in-plane lattice constant of the film in Angstroms (``> 0``).
        a_sub: Substrate lattice constant in Angstroms (``> 0``).
        a_bulk: Unstrained bulk lattice constant of the film in Angstroms (``> 0``).

    Returns:
        Dimensionless strain relaxation fraction ``R``.

    Raises:
        ValueError: If parameters are non-positive, non-finite, or ``a_bulk == a_sub``.
    """
    a_par = _validate_positive_finite(a_parallel, "a_parallel")
    a_s = _validate_positive_finite(a_sub, "a_sub")
    a_b = _validate_positive_finite(a_bulk, "a_bulk")
    denom = a_b - a_s
    if math.isclose(denom, 0, rel_tol=0, abs_tol=_ZERO_MISMATCH_TOL_ANGSTROM):
        raise ValueError("strain_relaxation is undefined when a_bulk equals a_sub (zero mismatch)")
    return (a_par - a_s) / denom


def surface_correlation_length_angstrom(
    fwhm_px: float,
    camera_constant_px_angstrom: float,
    instrument_fwhm_px: float = 0.0,
) -> float:
    """Estimate lateral surface correlation / terrace coherence length from streak FWHM.

    Deconvolves Gaussian instrumental broadening in quadrature:

        fwhm_surf = sqrt(fwhm_px^2 - instrument_fwhm_px^2)
        xi = K / fwhm_surf

    Args:
        fwhm_px: Measured lateral streak FWHM in pixels (``> instrument_fwhm_px``).
        camera_constant_px_angstrom: Calibrated camera constant ``K`` in ``px * Angstrom``
            (``> 0``).
        instrument_fwhm_px: Instrumental broadening FWHM in pixels (``>= 0``).

    Returns:
        Surface correlation length ``xi`` in Angstroms.

    Raises:
        ValueError: If parameters are invalid or ``fwhm_px <= instrument_fwhm_px``.
    """
    fwhm = _validate_positive_finite(fwhm_px, "fwhm_px")
    k_const = _validate_positive_finite(camera_constant_px_angstrom, "camera_constant_px_angstrom")
    inst = _validate_nonnegative_finite(instrument_fwhm_px, "instrument_fwhm_px")
    if fwhm <= inst:
        raise ValueError(
            f"Measured fwhm_px ({fwhm}) must exceed instrument_fwhm_px ({inst}) to deconvolve"
        )
    surf_fwhm = math.sqrt(fwhm**2 - inst**2)
    return k_const / surf_fwhm


def ternary_composition_from_rates(r_alloy: float, r_binary_b: float) -> float:
    """Compute ternary alloy mole fraction ``x`` for ``A_x B_(1-x) C`` from RHEED growth rates.

    Uses growth-rate additivity ``R_ABC = R_AC + R_BC`` so ``x = (R_ABC - R_BC) / R_ABC``.

    Args:
        r_alloy: Measured ternary alloy growth rate ``R_ABC`` in ML/s (``> 0``).
        r_binary_b: Measured binary reference growth rate ``R_BC`` in ML/s
            (``0 <= R_BC <= R_ABC``).

    Returns:
        Dimensionless mole fraction ``x`` of component A in ``[0, 1]``.

    Raises:
        ValueError: If rates are non-finite, out of bounds, or ``r_binary_b > r_alloy``.
    """
    r_abc = _validate_positive_finite(r_alloy, "r_alloy")
    r_bc = _validate_nonnegative_finite(r_binary_b, "r_binary_b")
    if r_bc > r_abc:
        raise ValueError(
            f"Binary growth rate r_binary_b ({r_bc}) cannot exceed alloy rate r_alloy ({r_abc})"
        )
    return (r_abc - r_bc) / r_abc
