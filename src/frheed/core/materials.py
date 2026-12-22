"""Crystallographic material library and epitaxial lattice calculations.

Reference constants (300 K) are sourced from:
- Adachi, S. (2017). Springer Handbook of Electronic and Photonic Materials, Table 30.1.
- Vurgaftman, Meyer, & Ram-Mohan (2001). J. Appl. Phys. 89, 5815.
- Ichimiya & Cohen (2004). Reflection High-Energy Electron Diffraction.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass


class CrystalStructure(enum.Enum):
    """Supported crystal lattice structures for MBE materials."""

    ZINC_BLENDE = "Zinc blende"
    WURTZITE = "Wurtzite"
    DIAMOND = "Diamond"
    FCC = "FCC"
    BCC = "BCC"
    PEROVSKITE = "Perovskite"


@dataclass(frozen=True, slots=True)
class Material:
    """Immutable crystallographic and electron-optics constants for a material at 300 K."""

    name: str
    structure: CrystalStructure
    a_angstrom: float
    c_angstrom: float | None = None
    cte_per_k: float | None = None
    inner_potential_ev: float | None = None


MATERIAL_LIBRARY: dict[str, Material] = {
    # III-V Zinc Blende compounds (including the 6.1 A family)
    "AlN (ZB)": Material(
        name="AlN (ZB)",
        structure=CrystalStructure.ZINC_BLENDE,
        a_angstrom=4.380,
    ),
    "GaN (ZB)": Material(
        name="GaN (ZB)",
        structure=CrystalStructure.ZINC_BLENDE,
        a_angstrom=4.520,
    ),
    "InN (ZB)": Material(
        name="InN (ZB)",
        structure=CrystalStructure.ZINC_BLENDE,
        a_angstrom=4.986,
    ),
    "GaP": Material(
        name="GaP",
        structure=CrystalStructure.ZINC_BLENDE,
        a_angstrom=5.4508,
        cte_per_k=4.65e-6,
        inner_potential_ev=14.5,
    ),
    "AlP": Material(
        name="AlP",
        structure=CrystalStructure.ZINC_BLENDE,
        a_angstrom=5.4635,
        cte_per_k=4.5e-6,
    ),
    "GaAs": Material(
        name="GaAs",
        structure=CrystalStructure.ZINC_BLENDE,
        a_angstrom=5.65330,
        cte_per_k=5.73e-6,
        inner_potential_ev=14.4,
    ),
    "AlAs": Material(
        name="AlAs",
        structure=CrystalStructure.ZINC_BLENDE,
        a_angstrom=5.66139,
        cte_per_k=5.20e-6,
        inner_potential_ev=13.0,
    ),
    "InP": Material(
        name="InP",
        structure=CrystalStructure.ZINC_BLENDE,
        a_angstrom=5.8690,
        cte_per_k=4.60e-6,
        inner_potential_ev=14.0,
    ),
    "InAs": Material(
        name="InAs",
        structure=CrystalStructure.ZINC_BLENDE,
        a_angstrom=6.0583,
        cte_per_k=4.52e-6,
        inner_potential_ev=14.5,
    ),
    "GaSb": Material(
        name="GaSb",
        structure=CrystalStructure.ZINC_BLENDE,
        a_angstrom=6.09593,
        cte_per_k=7.75e-6,
        inner_potential_ev=14.5,
    ),
    "AlSb": Material(
        name="AlSb",
        structure=CrystalStructure.ZINC_BLENDE,
        a_angstrom=6.1355,
        cte_per_k=4.2e-6,
    ),
    "InSb": Material(
        name="InSb",
        structure=CrystalStructure.ZINC_BLENDE,
        a_angstrom=6.47937,
        cte_per_k=5.37e-6,
        inner_potential_ev=14.5,
    ),
    # III-V Wurtzite compounds
    "AlN": Material(
        name="AlN",
        structure=CrystalStructure.WURTZITE,
        a_angstrom=3.112,
        c_angstrom=4.982,
        cte_per_k=4.2e-6,
    ),
    "GaN": Material(
        name="GaN",
        structure=CrystalStructure.WURTZITE,
        a_angstrom=3.1896,
        c_angstrom=5.1855,
        cte_per_k=5.59e-6,
    ),
    "InN": Material(
        name="InN",
        structure=CrystalStructure.WURTZITE,
        a_angstrom=3.548,
        c_angstrom=5.760,
        cte_per_k=3.8e-6,
    ),
    # Group IV, metals/superconductors, and complex oxides
    "Si": Material(
        name="Si",
        structure=CrystalStructure.DIAMOND,
        a_angstrom=5.43102,
        cte_per_k=2.6e-6,
        inner_potential_ev=12.0,
    ),
    "Ge": Material(
        name="Ge",
        structure=CrystalStructure.DIAMOND,
        a_angstrom=5.6579,
        cte_per_k=5.9e-6,
        inner_potential_ev=14.5,
    ),
    "Al": Material(
        name="Al",
        structure=CrystalStructure.FCC,
        a_angstrom=4.0495,
        cte_per_k=23.1e-6,
        inner_potential_ev=13.0,
    ),
    "Nb": Material(
        name="Nb",
        structure=CrystalStructure.BCC,
        a_angstrom=3.3004,
        cte_per_k=7.3e-6,
    ),
    "SrTiO3": Material(
        name="SrTiO3",
        structure=CrystalStructure.PEROVSKITE,
        a_angstrom=3.905,
        cte_per_k=9.4e-6,
        inner_potential_ev=15.0,
    ),
}

_MATERIAL_ALIASES: dict[str, str] = {
    "AlN (WZ)": "AlN",
    "GaN (WZ)": "GaN",
    "InN (WZ)": "InN",
    "α-GaN": "GaN",
    "ß-GaN": "GaN (ZB)",
    "β-GaN": "GaN (ZB)",
    "STO": "SrTiO3",
}


def get_material(name: str) -> Material:
    """Look up a material from ``MATERIAL_LIBRARY`` by canonical name or common alias."""
    key = _MATERIAL_ALIASES.get(name, name)
    if key not in MATERIAL_LIBRARY:
        raise KeyError(f"Unknown material {name!r}; available: {sorted(MATERIAL_LIBRARY)}")
    return MATERIAL_LIBRARY[key]


def _normalize_plane(plane: str) -> str:
    cleaned = plane.strip().replace(" ", "")
    if cleaned.startswith("(") and cleaned.endswith(")"):
        cleaned = cleaned[1:-1]
    if cleaned.startswith("{") and cleaned.endswith("}"):
        cleaned = cleaned[1:-1]
    return f"({cleaned})"


def _normalize_azimuth(azimuth: str) -> str:
    cleaned = azimuth.strip().replace(" ", "")
    # Normalize Unicode minus and overbar notations (e.g. 1\u0304 -> -1)
    cleaned = cleaned.replace("\u2212", "-").replace("\u2013", "-")
    result_chars: list[str] = []
    for ch in cleaned:
        if ch == "\u0304" and result_chars:
            prev = result_chars.pop()
            result_chars.append("-")
            result_chars.append(prev)
        else:
            result_chars.append(ch)
    cleaned = "".join(result_chars)
    if (cleaned.startswith("[") and cleaned.endswith("]")) or (
        cleaned.startswith("<") and cleaned.endswith(">")
    ):
        cleaned = cleaned[1:-1]
    return f"[{cleaned}]"


def lattice_constant_at_temp(
    material: Material,
    temp_k: float,
    ref_temp_k: float = 300.0,
) -> float:
    """Estimate the lattice constant ``a(T)`` in Angstroms using linear thermal expansion.

        a(T) = a(T_ref) * (1 + alpha * (T - T_ref))

    If ``material.cte_per_k`` is None, returns ``material.a_angstrom`` unchanged.
    """
    if not math.isfinite(temp_k) or temp_k < 0.0:
        raise ValueError(f"temp_k must be a non-negative finite temperature, got {temp_k!r}")
    if not math.isfinite(ref_temp_k) or ref_temp_k < 0.0:
        raise ValueError(f"ref_temp_k must be non-negative and finite, got {ref_temp_k!r}")
    if material.cte_per_k is None:
        return material.a_angstrom
    return material.a_angstrom * (1.0 + material.cte_per_k * (temp_k - ref_temp_k))


def monolayer_height_angstrom(material: Material, plane: str = "(001)") -> float:
    """Return the thickness of 1 monolayer (ML) in Angstroms for a growth plane.

    Conventions:
    - Zinc Blende: ``(001)`` -> ``a / 2``; ``(111)`` -> ``a / sqrt(3)``;
      ``(110)`` -> ``a / (2 * sqrt(2))``.
    - Wurtzite: ``(0001)`` (or 3-index ``(001)``) -> ``c / 2``.
    - Diamond: ``(001)`` -> ``a / 4``; ``(111)`` -> ``a / sqrt(3)``.
    - FCC: ``(001)`` -> ``a / 2``; ``(111)`` -> ``a / sqrt(3)``.
    - BCC: ``(001)`` -> ``a / 2``; ``(110)`` -> ``a / sqrt(2)``.
    - Perovskite: ``(001)`` -> ``a`` (1 unit cell).
    """
    norm_plane = _normalize_plane(plane)
    a = material.a_angstrom
    struct = material.structure

    if struct is CrystalStructure.ZINC_BLENDE:
        if norm_plane == "(001)":
            return a / 2.0
        if norm_plane == "(111)":
            return a / math.sqrt(3.0)
        if norm_plane == "(110)":
            return a / (2.0 * math.sqrt(2.0))
    elif struct is CrystalStructure.WURTZITE:
        if norm_plane in ("(0001)", "(001)"):
            if material.c_angstrom is None:
                raise ValueError(f"Wurtzite material {material.name!r} is missing c_angstrom")
            return material.c_angstrom / 2.0
    elif struct is CrystalStructure.DIAMOND:
        if norm_plane == "(001)":
            return a / 4.0
        if norm_plane == "(111)":
            return a / math.sqrt(3.0)
    elif struct is CrystalStructure.FCC:
        if norm_plane == "(001)":
            return a / 2.0
        if norm_plane == "(111)":
            return a / math.sqrt(3.0)
    elif struct is CrystalStructure.BCC:
        if norm_plane == "(001)":
            return a / 2.0
        if norm_plane == "(110)":
            return a / math.sqrt(2.0)
    elif struct is CrystalStructure.PEROVSKITE and norm_plane == "(001)":
        return a

    raise ValueError(
        f"Unsupported plane {plane!r} for crystal structure {struct.value!r} ({material.name})"
    )


def surface_row_spacing_angstrom(
    material: Material,
    plane: str,
    azimuth: str,
) -> float:
    """Return the real-space surface row spacing ``d_perp`` perpendicular to the electron beam.

    Because screen streak spacing satisfies ``S = L * lambda / d_perp``:
    - For Zinc Blende / Diamond / FCC ``(001)``:
      ``d_perp([110]) = a / sqrt(2)`` and ``d_perp([100]) = a / 2``
      (streak spacing ratio ``S_[100] / S_[110] = sqrt(2)``).
    - For Wurtzite ``(0001)``:
      ``d_perp([11-20]) = (sqrt(3) / 2) * a`` and ``d_perp([1-100]) = a / 2``
      (streak spacing ratio ``S_[1-100] / S_[11-20] = sqrt(3)``).
    """
    norm_plane = _normalize_plane(plane)
    norm_az = _normalize_azimuth(azimuth)
    a = material.a_angstrom
    struct = material.structure

    if struct in (CrystalStructure.ZINC_BLENDE, CrystalStructure.DIAMOND, CrystalStructure.FCC):
        if norm_plane == "(001)":
            if norm_az in ("[110]", "[-110]", "[1-10]", "[-1-10]"):
                return a / math.sqrt(2.0)
            if norm_az in ("[100]", "[010]", "[-100]", "[0-10]"):
                return a / 2.0
    elif struct is CrystalStructure.WURTZITE:
        if norm_plane in ("(0001)", "(001)"):
            if norm_az in ("[11-20]", "[-1-120]", "[1-210]", "[-2110]", "[2-1-10]", "[-12-10]"):
                return (math.sqrt(3.0) / 2.0) * a
            if norm_az in ("[1-100]", "[-1100]", "[10-10]", "[-1010]", "[01-10]", "[0-110]"):
                return a / 2.0
    elif struct in (CrystalStructure.PEROVSKITE, CrystalStructure.BCC) and norm_plane == "(001)":
        if norm_az in ("[100]", "[010]", "[-100]", "[0-10]"):
            return a
        if norm_az in ("[110]", "[-110]", "[1-10]", "[-1-10]"):
            return a / math.sqrt(2.0)

    raise ValueError(
        f"Unsupported (plane={plane!r}, azimuth={azimuth!r}) for {material.name} ({struct.value})"
    )


def vegard_lattice_constant(mat_a: Material, mat_b: Material, x: float) -> float:
    """Compute the linear Vegard's Law lattice constant ``a(x) = x * a_A + (1 - x) * a_B``.

    Args:
        mat_a: Endpoint material A (composition x = 1).
        mat_b: Endpoint material B (composition x = 0).
        x: Mole fraction of material A in [0, 1].

    Returns:
        Interpolated lattice constant ``a`` in Angstroms.
    """
    if not math.isfinite(x) or not (0.0 <= x <= 1.0):
        raise ValueError(f"Composition x must be finite and in [0, 1], got {x!r}")
    if mat_a.structure is not mat_b.structure:
        raise ValueError(
            f"Cannot apply Vegard's law across mismatched structures: "
            f"{mat_a.structure.value!r} vs {mat_b.structure.value!r}"
        )
    return x * mat_a.a_angstrom + (1.0 - x) * mat_b.a_angstrom
