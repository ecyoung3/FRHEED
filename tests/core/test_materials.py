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


def test_crystal_plane_parsing_and_validation() -> None:
    p001 = materials.CrystalPlane.parse("(001)")
    assert p001 == materials.CrystalPlane(0, 0, 1)
    assert str(p001) == "(001)"

    p111 = materials.CrystalPlane.parse("{111}")
    assert p111 == materials.CrystalPlane(1, 1, 1)

    p0001 = materials.CrystalPlane.parse("(0001)")
    assert p0001 == materials.CrystalPlane(0, 0, 1, i=0)
    assert p0001.as_three_index() == (0, 0, 1)
    assert str(p0001) == "(0001)"

    p_bar = materials.CrystalPlane.parse("(11\u03040)")
    assert p_bar == materials.CrystalPlane(1, -1, 0)

    with pytest.raises(ValueError, match="all be zero"):
        materials.CrystalPlane(0, 0, 0)
    with pytest.raises(ValueError, match="Miller-Bravais"):
        materials.CrystalPlane(1, 1, 0, i=0)
    with pytest.raises(ValueError, match="Invalid crystal plane"):
        materials.CrystalPlane.parse("(abc)")


def test_get_material_aliases_and_unknown() -> None:
    assert materials.get_material("GaN (WZ)") is materials.MATERIAL_LIBRARY["GaN"]
    assert materials.get_material("α-GaN") is materials.MATERIAL_LIBRARY["GaN"]
    assert materials.get_material("ß-GaN") is materials.MATERIAL_LIBRARY["GaN (ZB)"]
    assert materials.get_material("STO") is materials.MATERIAL_LIBRARY["SrTiO3"]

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


def test_monolayer_height_reference_values() -> None:
    lib = materials.MATERIAL_LIBRARY
    assert materials.monolayer_height_angstrom(
        lib["GaAs"], materials.CrystalPlane(0, 0, 1)
    ) == pytest.approx(2.82665)
    assert materials.monolayer_height_angstrom(lib["InAs"], "(001)") == pytest.approx(
        3.02915, abs=1e-4
    )
    assert materials.monolayer_height_angstrom(lib["GaAs"], "(111)") == pytest.approx(
        5.65330 / math.sqrt(3.0)
    )
    assert materials.monolayer_height_angstrom(lib["GaN"], "(0001)") == pytest.approx(
        2.59275, abs=1e-4
    )
    assert materials.monolayer_height_angstrom(lib["Si"], "(001)") == pytest.approx(
        1.357755, abs=1e-4
    )
    assert materials.monolayer_height_angstrom(lib["Si"], "(111)") == pytest.approx(
        3.1356, abs=1e-4
    )
    assert materials.monolayer_height_angstrom(lib["Al"], "(001)") == pytest.approx(
        2.02475, abs=1e-4
    )
    assert materials.monolayer_height_angstrom(lib["Nb"], "(110)") == pytest.approx(
        2.3337, abs=1e-4
    )
    assert materials.monolayer_height_angstrom(lib["SrTiO3"], "(001)") == pytest.approx(3.905)

    with pytest.raises(ValueError, match="Unsupported plane"):
        materials.monolayer_height_angstrom(lib["GaAs"], "(213)")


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
