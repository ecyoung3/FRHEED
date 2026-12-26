"""Unit tests for ``frheed.core.materials``."""

import math

import pytest

from frheed.core import materials


def test_material_library_completeness_and_constants() -> None:
    required = [
        "AlN",
        "GaN",
        "InN",
        "AlN (ZB)",
        "GaN (ZB)",
        "InN (ZB)",
        "GaP",
        "AlP",
        "GaAs",
        "AlAs",
        "InP",
        "InAs",
        "GaSb",
        "AlSb",
        "InSb",
        "Si",
        "Ge",
        "Al",
        "Nb",
        "SrTiO3",
    ]
    for name in required:
        assert name in materials.MATERIAL_LIBRARY

    assert materials.MATERIAL_LIBRARY["GaAs"].a_angstrom == pytest.approx(5.65330)
    assert materials.MATERIAL_LIBRARY["GaN"].structure is materials.CrystalStructure.WURTZITE
    assert materials.MATERIAL_LIBRARY["GaN"].c_angstrom == pytest.approx(5.1855)
    assert materials.MATERIAL_LIBRARY["Si"].structure is materials.CrystalStructure.DIAMOND
    assert materials.MATERIAL_LIBRARY["SrTiO3"].structure is materials.CrystalStructure.PEROVSKITE


@pytest.mark.parametrize(
    ("raw", "expected", "expected_three", "expected_str"),
    [
        ("(001)", materials.CrystalPlane(0, 0, 1), (0, 0, 1), "(001)"),
        ("{111}", materials.CrystalPlane(1, 1, 1), (1, 1, 1), "(111)"),
        ("(0001)", materials.CrystalPlane(0, 0, 1, i=0), (0, 0, 1), "(0001)"),
        ("(11\u03040)", materials.CrystalPlane(1, -1, 0), (1, -1, 0), "(1-10)"),
    ],
)
def test_crystal_plane_parse(
    raw: str,
    expected: materials.CrystalPlane,
    expected_three: tuple[int, int, int],
    expected_str: str,
) -> None:
    parsed = materials.CrystalPlane.parse(raw)
    assert parsed == expected
    assert parsed.as_three_index() == expected_three
    assert str(parsed) == expected_str


@pytest.mark.parametrize(
    ("args", "kwargs", "match"),
    [
        ((0, 0, 0), {}, "all be zero"),
        ((1, 1, 0), {"i": 0}, "Miller-Bravais"),
    ],
)
def test_crystal_plane_constructor_validation(
    args: tuple[int, int, int],
    kwargs: dict[str, int],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        materials.CrystalPlane(*args, **kwargs)


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ("(abc)", "Invalid crystal plane"),
        ("(12)", "Expected 3 or 4 Miller indices"),
        ("(000)", "all be zero"),
    ],
)
def test_crystal_plane_parse_invalid(raw: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        materials.CrystalPlane.parse(raw)


@pytest.mark.parametrize(
    ("alias", "canonical"),
    [
        ("GaN (WZ)", "GaN"),
        ("α-GaN", "GaN"),
        ("ß-GaN", "GaN (ZB)"),
        ("STO", "SrTiO3"),
    ],
)
def test_get_material_aliases(alias: str, canonical: str) -> None:
    assert materials.get_material(alias) is materials.MATERIAL_LIBRARY[canonical]


def test_get_material_unknown() -> None:
    with pytest.raises(KeyError):
        materials.get_material("Unobtainium")


def test_lattice_constant_thermal_expansion() -> None:
    gaas = materials.MATERIAL_LIBRARY["GaAs"]
    assert materials.lattice_constant_at_temp(gaas, 300.0) == pytest.approx(5.65330)

    a_900 = materials.lattice_constant_at_temp(gaas, 900.0)
    expected = 5.65330 * (1.0 + 5.73e-6 * 600.0)
    assert a_900 == pytest.approx(expected)
    assert a_900 > gaas.a_angstrom

    aln_zb = materials.MATERIAL_LIBRARY["AlN (ZB)"]
    assert materials.lattice_constant_at_temp(aln_zb, 800.0) == pytest.approx(aln_zb.a_angstrom)

    with pytest.raises(ValueError, match="temp_k"):
        materials.lattice_constant_at_temp(gaas, -10.0)


@pytest.mark.parametrize(
    ("material_name", "plane", "expected", "abs_tol"),
    [
        ("GaAs", materials.CrystalPlane(0, 0, 1), 2.82665, 1e-6),
        ("InAs", "(001)", 3.02915, 1e-4),
        ("GaAs", "(111)", 5.65330 / math.sqrt(3.0), 1e-6),
        ("GaN", "(0001)", 2.59275, 1e-4),
        ("Si", "(001)", 1.357755, 1e-4),
        ("Si", "(111)", 3.1356, 1e-4),
        ("Al", "(001)", 2.02475, 1e-4),
        ("Nb", "(110)", 2.3337, 1e-4),
        ("SrTiO3", "(001)", 3.905, 1e-6),
    ],
)
def test_monolayer_height_reference_values(
    material_name: str,
    plane: materials.CrystalPlane | str,
    expected: float,
    abs_tol: float,
) -> None:
    mat = materials.MATERIAL_LIBRARY[material_name]
    assert materials.monolayer_height_angstrom(mat, plane) == pytest.approx(expected, abs=abs_tol)


def test_monolayer_height_unsupported_plane() -> None:
    with pytest.raises(ValueError, match="Unsupported plane"):
        materials.monolayer_height_angstrom(materials.MATERIAL_LIBRARY["GaAs"], "(213)")


def test_surface_row_spacing_azimuthal_ratios() -> None:
    gaas = materials.MATERIAL_LIBRARY["GaAs"]
    d_110 = materials.surface_row_spacing_angstrom(gaas, materials.CrystalPlane(0, 0, 1), "[110]")
    d_100 = materials.surface_row_spacing_angstrom(gaas, "(001)", "[100]")
    assert d_110 == pytest.approx(3.99749, abs=1e-5)
    assert d_100 == pytest.approx(2.82665, abs=1e-5)
    assert d_110 / d_100 == pytest.approx(math.sqrt(2.0), rel=1e-12)
    assert materials.surface_row_spacing_angstrom(gaas, "(001)", "[-110]") == pytest.approx(d_110)

    gan = materials.MATERIAL_LIBRARY["GaN"]
    d_1120 = materials.surface_row_spacing_angstrom(gan, "(0001)", "[11-20]")
    d_1100 = materials.surface_row_spacing_angstrom(gan, "(0001)", "[1-100]")
    assert d_1120 == pytest.approx(2.7623, abs=1e-4)
    assert d_1100 == pytest.approx(1.5948, abs=1e-4)
    assert d_1120 / d_1100 == pytest.approx(math.sqrt(3.0), rel=1e-12)

    assert materials.surface_row_spacing_angstrom(gan, "(0001)", "[112\u03040]") == pytest.approx(
        d_1120
    )
    assert materials.surface_row_spacing_angstrom(gan, "(0001)", "[11\u030400]") == pytest.approx(
        d_1100
    )

    sto = materials.MATERIAL_LIBRARY["SrTiO3"]
    assert materials.surface_row_spacing_angstrom(sto, "(001)", "[100]") == pytest.approx(3.905)
    assert materials.surface_row_spacing_angstrom(sto, "(001)", "[110]") == pytest.approx(
        3.905 / math.sqrt(2.0)
    )

    with pytest.raises(ValueError, match="Unsupported"):
        materials.surface_row_spacing_angstrom(gaas, "(001)", "[123]")


def test_vegard_lattice_constant() -> None:
    inas = materials.MATERIAL_LIBRARY["InAs"]
    gaas = materials.MATERIAL_LIBRARY["GaAs"]
    inp = materials.MATERIAL_LIBRARY["InP"]

    assert materials.vegard_lattice_constant(inas, gaas, 1.0) == pytest.approx(inas.a_angstrom)
    assert materials.vegard_lattice_constant(inas, gaas, 0.0) == pytest.approx(gaas.a_angstrom)

    a_ingaas = materials.vegard_lattice_constant(inas, gaas, 0.532)
    assert a_ingaas == pytest.approx(inp.a_angstrom, abs=1e-3)

    with pytest.raises(ValueError, match="Composition x"):
        materials.vegard_lattice_constant(inas, gaas, -0.1)
    with pytest.raises(ValueError, match="Composition x"):
        materials.vegard_lattice_constant(inas, gaas, 1.1)
    with pytest.raises(ValueError, match="mismatched structures"):
        materials.vegard_lattice_constant(materials.MATERIAL_LIBRARY["GaN"], gaas, 0.5)
