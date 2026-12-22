"""Unit tests for ``frheed.core.materials``."""

from __future__ import annotations

import math

import pytest

from frheed.core.materials import (
    MATERIAL_LIBRARY,
    CrystalStructure,
    get_material,
    lattice_constant_at_temp,
    monolayer_height_angstrom,
    surface_row_spacing_angstrom,
    vegard_lattice_constant,
)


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
        assert name in MATERIAL_LIBRARY

    assert MATERIAL_LIBRARY["GaAs"].a_angstrom == pytest.approx(5.65330)
    assert MATERIAL_LIBRARY["GaN"].structure is CrystalStructure.WURTZITE
    assert MATERIAL_LIBRARY["GaN"].c_angstrom == pytest.approx(5.1855)
    assert MATERIAL_LIBRARY["Si"].structure is CrystalStructure.DIAMOND
    assert MATERIAL_LIBRARY["SrTiO3"].structure is CrystalStructure.PEROVSKITE


def test_get_material_aliases_and_unknown() -> None:
    assert get_material("GaN (WZ)") is MATERIAL_LIBRARY["GaN"]
    assert get_material("α-GaN") is MATERIAL_LIBRARY["GaN"]
    assert get_material("ß-GaN") is MATERIAL_LIBRARY["GaN (ZB)"]
    assert get_material("STO") is MATERIAL_LIBRARY["SrTiO3"]

    with pytest.raises(KeyError):
        get_material("Unobtainium")


def test_lattice_constant_thermal_expansion() -> None:
    gaas = MATERIAL_LIBRARY["GaAs"]
    assert lattice_constant_at_temp(gaas, 300.0) == pytest.approx(5.65330)

    # At 900 K (~627 C), GaAs expands by alpha * 600 K ~= +0.3438%
    a_900 = lattice_constant_at_temp(gaas, 900.0)
    expected = 5.65330 * (1.0 + 5.73e-6 * 600.0)
    assert a_900 == pytest.approx(expected)
    assert a_900 > gaas.a_angstrom

    # Material with unknown CTE returns room-temperature value unchanged
    aln_zb = MATERIAL_LIBRARY["AlN (ZB)"]
    assert lattice_constant_at_temp(aln_zb, 800.0) == pytest.approx(aln_zb.a_angstrom)

    with pytest.raises(ValueError, match="temp_k"):
        lattice_constant_at_temp(gaas, -10.0)


def test_monolayer_height_reference_values() -> None:
    assert monolayer_height_angstrom(MATERIAL_LIBRARY["GaAs"], "(001)") == pytest.approx(2.82665)
    assert monolayer_height_angstrom(MATERIAL_LIBRARY["InAs"], "(001)") == pytest.approx(
        3.02915, abs=1e-4
    )
    assert monolayer_height_angstrom(MATERIAL_LIBRARY["GaAs"], "(111)") == pytest.approx(
        5.65330 / math.sqrt(3.0)
    )
    assert monolayer_height_angstrom(MATERIAL_LIBRARY["GaN"], "(0001)") == pytest.approx(
        2.59275, abs=1e-4
    )
    assert monolayer_height_angstrom(MATERIAL_LIBRARY["Si"], "(001)") == pytest.approx(
        1.357755, abs=1e-4
    )
    assert monolayer_height_angstrom(MATERIAL_LIBRARY["Si"], "(111)") == pytest.approx(
        3.1356, abs=1e-4
    )
    assert monolayer_height_angstrom(MATERIAL_LIBRARY["Al"], "(001)") == pytest.approx(
        2.02475, abs=1e-4
    )
    assert monolayer_height_angstrom(MATERIAL_LIBRARY["Nb"], "(110)") == pytest.approx(
        2.3337, abs=1e-4
    )
    assert monolayer_height_angstrom(MATERIAL_LIBRARY["SrTiO3"], "(001)") == pytest.approx(3.905)

    with pytest.raises(ValueError, match="Unsupported plane"):
        monolayer_height_angstrom(MATERIAL_LIBRARY["GaAs"], "(213)")


def test_surface_row_spacing_azimuthal_ratios() -> None:
    # Zinc Blende (001): d_perp([110]) / d_perp([100]) = sqrt(2) => S_[100] / S_[110] = sqrt(2)
    gaas = MATERIAL_LIBRARY["GaAs"]
    d_110 = surface_row_spacing_angstrom(gaas, "(001)", "[110]")
    d_100 = surface_row_spacing_angstrom(gaas, "(001)", "[100]")
    assert d_110 == pytest.approx(3.99749, abs=1e-5)
    assert d_100 == pytest.approx(2.82665, abs=1e-5)
    assert d_110 / d_100 == pytest.approx(math.sqrt(2.0), rel=1e-12)
    # Equivalent [-110] azimuth
    assert surface_row_spacing_angstrom(gaas, "(001)", "[-110]") == pytest.approx(d_110)

    # Wurtzite (0001): d_perp([11-20]) / d_perp([1-100]) = sqrt(3) => S_[1-100]/S_[11-20] = sqrt(3)
    gan = MATERIAL_LIBRARY["GaN"]
    d_1120 = surface_row_spacing_angstrom(gan, "(0001)", "[11-20]")
    d_1100 = surface_row_spacing_angstrom(gan, "(0001)", "[1-100]")
    assert d_1120 == pytest.approx(2.7623, abs=1e-4)
    assert d_1100 == pytest.approx(1.5948, abs=1e-4)
    assert d_1120 / d_1100 == pytest.approx(math.sqrt(3.0), rel=1e-12)

    # Unicode overbar notation support
    assert surface_row_spacing_angstrom(gan, "(0001)", "[112\u03040]") == pytest.approx(d_1120)
    assert surface_row_spacing_angstrom(gan, "(0001)", "[11\u030400]") == pytest.approx(d_1100)

    # Perovskite (001)
    sto = MATERIAL_LIBRARY["SrTiO3"]
    assert surface_row_spacing_angstrom(sto, "(001)", "[100]") == pytest.approx(3.905)
    assert surface_row_spacing_angstrom(sto, "(001)", "[110]") == pytest.approx(
        3.905 / math.sqrt(2.0)
    )

    with pytest.raises(ValueError, match="Unsupported"):
        surface_row_spacing_angstrom(gaas, "(001)", "[123]")


def test_vegard_lattice_constant() -> None:
    inas = MATERIAL_LIBRARY["InAs"]
    gaas = MATERIAL_LIBRARY["GaAs"]
    inp = MATERIAL_LIBRARY["InP"]

    # Endpoints
    assert vegard_lattice_constant(inas, gaas, 1.0) == pytest.approx(inas.a_angstrom)
    assert vegard_lattice_constant(inas, gaas, 0.0) == pytest.approx(gaas.a_angstrom)

    # In_0.532 Ga_0.468 As is lattice-matched to InP (5.869 A)
    a_ingaas = vegard_lattice_constant(inas, gaas, 0.532)
    assert a_ingaas == pytest.approx(inp.a_angstrom, abs=1e-3)

    with pytest.raises(ValueError, match="Composition x"):
        vegard_lattice_constant(inas, gaas, -0.1)
    with pytest.raises(ValueError, match="Composition x"):
        vegard_lattice_constant(inas, gaas, 1.1)
    with pytest.raises(ValueError, match="mismatched structures"):
        vegard_lattice_constant(MATERIAL_LIBRARY["GaN"], gaas, 0.5)
