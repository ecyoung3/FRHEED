"""Crystallographic material library and epitaxial lattice calculations.

Reference constants (300 K) are sourced from:
- Adachi, S. (2017). Springer Handbook of Electronic and Photonic Materials, Table 30.1.
- Vurgaftman, Meyer, & Ram-Mohan (2001). J. Appl. Phys. 89, 5815.
- Ichimiya & Cohen (2004). Reflection High-Energy Electron Diffraction.
"""

import dataclasses
import enum
import math
import re
from typing import Self

_MILLER_INDEX_TOKEN_RE = re.compile(r"-?\d")


class CrystalStructure(enum.Enum):
    """Supported crystal lattice structures for MBE materials.

    Attributes:
        ZINC_BLENDE: Cubic zinc blende (sphalerite) lattice.
        WURTZITE: Hexagonal wurtzite lattice.
        DIAMOND: Cubic diamond lattice.
        FCC: Face-centered cubic lattice.
        BCC: Body-centered cubic lattice.
        PEROVSKITE: Cubic perovskite oxide lattice.
    """

    ZINC_BLENDE = "Zinc blende"
    WURTZITE = "Wurtzite"
    DIAMOND = "Diamond"
    FCC = "FCC"
    BCC = "BCC"
    PEROVSKITE = "Perovskite"


@dataclasses.dataclass(frozen=True, slots=True)
class CrystalPlane:
    """Miller ``(hkl)`` or Miller-Bravais ``(hkil)`` crystallographic plane.

    Attributes:
        h: First Miller index.
        k: Second Miller index.
        l: Third Miller index (c-axis index in 4-index hexagonal notation).
        i: Optional redundant hexagonal index satisfying ``i == -(h + k)``, or ``None``
            for 3-index cubic notation.
    """

    h: int
    k: int
    l: int  # noqa: E741 - standard Miller index notation (h, k, l)
    i: int | None = None

    def __post_init__(self) -> None:
        """Validate that the plane indices are non-zero and Miller-Bravais consistent."""
        if self.h == 0 and self.k == 0 and self.l == 0:
            raise ValueError("CrystalPlane indices cannot all be zero")
        if self.i is not None and self.i != -(self.h + self.k):
            raise ValueError(
                f"Invalid Miller-Bravais indices ({self.h}, {self.k}, {self.i}, {self.l}): "
                f"expected i = -(h + k) = {-(self.h + self.k)}"
            )

    @classmethod
    def parse(cls, plane: str) -> Self:
        """Parse a crystallographic plane string such as ``'(001)'``, ``'{111}'``, or ``'(0001)'``.

        Args:
            plane: Plane notation with optional ``()`` or ``{}`` delimiters, spaces,
                Unicode minus signs, or combining overbars.

        Returns:
            Parsed ``CrystalPlane`` instance.

        Raises:
            ValueError: If ``plane`` cannot be parsed into 3 or 4 integer Miller indices.
        """
        cleaned = _normalize_index_string(plane)
        if (cleaned.startswith("(") and cleaned.endswith(")")) or (
            cleaned.startswith("{") and cleaned.endswith("}")
        ):
            cleaned = cleaned[1:-1]

        if "," in cleaned:
            raw_tokens = [tok for tok in cleaned.split(",") if tok]
            try:
                indices = [int(tok) for tok in raw_tokens]
            except ValueError as exc:
                raise ValueError(f"Invalid crystal plane specification: {plane!r}") from exc
        else:
            tokens = _MILLER_INDEX_TOKEN_RE.findall(cleaned)
            if "".join(tokens) != cleaned:
                raise ValueError(f"Invalid crystal plane specification: {plane!r}")
            indices = [int(tok) for tok in tokens]

        if len(indices) == 3:
            return cls(h=indices[0], k=indices[1], l=indices[2])
        if len(indices) == 4:
            return cls(h=indices[0], k=indices[1], l=indices[3], i=indices[2])
        raise ValueError(f"Expected 3 or 4 Miller indices in {plane!r}, got {len(indices)}")

    def as_three_index(self) -> tuple[int, int, int]:
        """Return the ``(h, k, l)`` three-index tuple."""
        return (self.h, self.k, self.l)

    def __str__(self) -> str:
        """Format the plane as a parenthesized Miller or Miller-Bravais string."""
        if self.i is not None:
            return f"({self.h}{self.k}{self.i}{self.l})"
        return f"({self.h}{self.k}{self.l})"


@dataclasses.dataclass(frozen=True, slots=True)
class Material:
    """Immutable crystallographic and electron-optics constants for a material at 300 K.

    Attributes:
        name: Canonical material identifier (e.g. ``"GaAs"``, ``"GaN"``, ``"SrTiO3"``).
        structure: Crystal lattice structure.
        a_angstrom: Basal/cubic lattice parameter ``a`` at 300 K in Angstroms.
        c_angstrom: Out-of-plane lattice parameter ``c`` at 300 K in Angstroms for
            non-cubic structures (e.g. Wurtzite), or ``None``.
        cte_per_k: Linear thermal expansion coefficient ``alpha`` near 300 K in ``K^-1``,
            or ``None`` if unavailable.
        inner_potential_ev: Mean inner potential ``V0`` in electron-volts, or ``None``.
    """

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
    """Look up a material from ``MATERIAL_LIBRARY`` by canonical name or common alias.

    Args:
        name: Canonical material name (e.g. ``"GaAs"``) or alias (e.g. ``"STO"``).

    Returns:
        Matching ``Material`` entry.

    Raises:
        KeyError: If ``name`` is not present in ``MATERIAL_LIBRARY`` or ``_MATERIAL_ALIASES``.
    """
    key = _MATERIAL_ALIASES.get(name, name)
    if key not in MATERIAL_LIBRARY:
        raise KeyError(f"Unknown material {name!r}; available: {sorted(MATERIAL_LIBRARY)}")
    return MATERIAL_LIBRARY[key]


def _normalize_index_string(text: str) -> str:
    """Strip whitespace and convert Unicode minus signs and combining overbars to ASCII ``-``."""
    cleaned = text.strip().replace(" ", "").replace("\u2212", "-").replace("\u2013", "-")
    result_chars: list[str] = []
    for ch in cleaned:
        if ch == "\u0304" and result_chars:
            prev = result_chars.pop()
            result_chars.append("-")
            result_chars.append(prev)
        else:
            result_chars.append(ch)
    return "".join(result_chars)


def _normalize_azimuth(azimuth: str) -> str:
    cleaned = _normalize_index_string(azimuth)
    if (cleaned.startswith("[") and cleaned.endswith("]")) or (
        cleaned.startswith("<") and cleaned.endswith(">")
    ):
        cleaned = cleaned[1:-1]
    return f"[{cleaned}]"


def _coerce_plane(plane: CrystalPlane | str) -> CrystalPlane:
    return plane if isinstance(plane, CrystalPlane) else CrystalPlane.parse(plane)


def lattice_constant_at_temp(
    material: Material,
    temp_k: float,
    ref_temp_k: float = 300.0,
) -> float:
    """Estimate the lattice constant ``a(T)`` in Angstroms using linear thermal expansion.

    Evaluates the first-order relation:

        a(T) = a(T_ref) * (1 + alpha * (T - T_ref))

    Validity:
        Appropriate as a first-order estimate across typical MBE growth temperatures
        (~300-900 K), where ``alpha(T)`` varies gradually above the Debye temperature and
        linear expansion matches empirical curves within ~0.05-0.1% (well within typical
        RHEED calibration accuracy). It is **not** accurate at cryogenic temperatures
        (``T < 200 K``, where ``alpha(T) -> 0`` and diamond/zinc-blende semiconductors can
        exhibit slight negative CTE) and slightly underestimates expansion above ~900 K.

    Args:
        material: Target material from ``MATERIAL_LIBRARY``.
        temp_k: Substrate/film temperature in Kelvin (``>= 0``).
        ref_temp_k: Reference temperature of ``material.a_angstrom`` in Kelvin (default 300 K).

    Returns:
        Estimated lattice constant ``a(T)`` in Angstroms. If ``material.cte_per_k`` is
        ``None``, returns ``material.a_angstrom`` unchanged.

    Raises:
        ValueError: If ``temp_k`` or ``ref_temp_k`` is negative or non-finite.
    """
    if not math.isfinite(temp_k) or temp_k < 0:
        raise ValueError(f"temp_k must be a non-negative finite temperature, got {temp_k!r}")
    if not math.isfinite(ref_temp_k) or ref_temp_k < 0:
        raise ValueError(f"ref_temp_k must be non-negative and finite, got {ref_temp_k!r}")
    if material.cte_per_k is None:
        return material.a_angstrom
    return material.a_angstrom * (1.0 + material.cte_per_k * (temp_k - ref_temp_k))


def monolayer_height_angstrom(
    material: Material,
    plane: CrystalPlane | str = CrystalPlane(0, 0, 1),
) -> float:
    """Return the thickness of 1 monolayer (ML) in Angstroms for a growth plane.

    Conventions:
    - Zinc Blende: ``(001)`` -> ``a / 2``; ``(111)`` -> ``a / sqrt(3)``;
      ``(110)`` -> ``a / (2 * sqrt(2))``.
    - Wurtzite: ``(0001)`` (or 3-index ``(001)``) -> ``c / 2``.
    - Diamond: ``(001)`` -> ``a / 4``; ``(111)`` -> ``a / sqrt(3)``.
    - FCC: ``(001)`` -> ``a / 2``; ``(111)`` -> ``a / sqrt(3)``.
    - BCC: ``(001)`` -> ``a / 2``; ``(110)`` -> ``a / sqrt(2)``.
    - Perovskite: ``(001)`` -> ``a`` (1 unit cell).

    Args:
        material: Target material.
        plane: Growth surface plane as a ``CrystalPlane`` or string (e.g. ``"(001)"``).

    Returns:
        Single-monolayer step height in Angstroms.

    Raises:
        ValueError: If ``plane`` is invalid, unsupported for ``material.structure``, or
            required ``c_angstrom`` is missing.
    """
    parsed_plane = _coerce_plane(plane)
    hkl = parsed_plane.as_three_index()
    a = material.a_angstrom
    struct = material.structure

    if struct is CrystalStructure.ZINC_BLENDE:
        if hkl == (0, 0, 1):
            return a / 2.0
        if hkl == (1, 1, 1):
            return a / math.sqrt(3.0)
        if hkl == (1, 1, 0):
            return a / (2.0 * math.sqrt(2.0))
    elif struct is CrystalStructure.WURTZITE:
        if hkl == (0, 0, 1):
            if material.c_angstrom is None:
                raise ValueError(f"Wurtzite material {material.name!r} is missing c_angstrom")
            return material.c_angstrom / 2.0
    elif struct is CrystalStructure.DIAMOND:
        if hkl == (0, 0, 1):
            return a / 4.0
        if hkl == (1, 1, 1):
            return a / math.sqrt(3.0)
    elif struct is CrystalStructure.FCC:
        if hkl == (0, 0, 1):
            return a / 2.0
        if hkl == (1, 1, 1):
            return a / math.sqrt(3.0)
    elif struct is CrystalStructure.BCC:
        if hkl == (0, 0, 1):
            return a / 2.0
        if hkl == (1, 1, 0):
            return a / math.sqrt(2.0)
    elif struct is CrystalStructure.PEROVSKITE and hkl == (0, 0, 1):
        return a

    raise ValueError(
        f"Unsupported plane {plane!r} for crystal structure {struct.value!r} ({material.name})"
    )


def surface_row_spacing_angstrom(
    material: Material,
    plane: CrystalPlane | str,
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

    Args:
        material: Target material.
        plane: Surface growth plane as a ``CrystalPlane`` or string (e.g. ``"(001)"``).
        azimuth: Incident electron-beam crystallographic direction (e.g. ``"[110]"``).

    Returns:
        Surface atomic row spacing ``d_perp`` in Angstroms.

    Raises:
        ValueError: If the ``(plane, azimuth)`` combination is invalid or unsupported for
            ``material.structure``.
    """
    parsed_plane = _coerce_plane(plane)
    hkl = parsed_plane.as_three_index()
    norm_az = _normalize_azimuth(azimuth)
    a = material.a_angstrom
    struct = material.structure

    if struct in (CrystalStructure.ZINC_BLENDE, CrystalStructure.DIAMOND, CrystalStructure.FCC):
        if hkl == (0, 0, 1):
            if norm_az in ("[110]", "[-110]", "[1-10]", "[-1-10]"):
                return a / math.sqrt(2.0)
            if norm_az in ("[100]", "[010]", "[-100]", "[0-10]"):
                return a / 2.0
    elif struct is CrystalStructure.WURTZITE:
        if hkl == (0, 0, 1):
            if norm_az in ("[11-20]", "[-1-120]", "[1-210]", "[-2110]", "[2-1-10]", "[-12-10]"):
                return (math.sqrt(3.0) / 2.0) * a
            if norm_az in ("[1-100]", "[-1100]", "[10-10]", "[-1010]", "[01-10]", "[0-110]"):
                return a / 2.0
    elif struct in (CrystalStructure.PEROVSKITE, CrystalStructure.BCC) and hkl == (0, 0, 1):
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
        mat_a: Endpoint material A (composition ``x = 1``).
        mat_b: Endpoint material B (composition ``x = 0``).
        x: Mole fraction of material A in ``[0, 1]``.

    Returns:
        Interpolated lattice constant ``a`` in Angstroms.

    Raises:
        ValueError: If ``x`` is outside ``[0, 1]``, non-finite, or the endpoint materials
            have different crystal structures.
    """
    if not math.isfinite(x) or not (0 <= x <= 1):
        raise ValueError(f"Composition x must be finite and in [0, 1], got {x!r}")
    if mat_a.structure is not mat_b.structure:
        raise ValueError(
            f"Cannot apply Vegard's law across mismatched structures: "
            f"{mat_a.structure.value!r} vs {mat_b.structure.value!r}"
        )
    return x * mat_a.a_angstrom + (1.0 - x) * mat_b.a_angstrom
