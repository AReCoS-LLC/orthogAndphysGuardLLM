# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Comprehensive offline tests for Universal Knowledge Sources (SI Prefixes, CODATA, UCUM, QUDT, Wikidata, TheorIA, Packs)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

from orthog_physguard import (
    ATOMIC_UNITS,
    GOVERNING_LAWS,
    SI_PREFIXES,
    VariableSpec,
    convert_value,
    dispatch_api_request,
    handle_mcp_message,
    parse_unit,
    resolve_unit,
    verify_engineering_answer,
    verify_governing_law,
)
from orthog_physguard.__main__ import main as cli_main
from orthog_physguard.sources import (
    CODATA_SYMBOL_ALIASES,
    CodataRegistry,
    KnowledgeHub,
    OfflineModeError,
    QudtRegistry,
    SourceCache,
    UcumRegistry,
    latex_equation_to_algebraic,
    load_knowledge_pack,
    parse_isq_dimension,
    parse_qudt_dimension_vector,
    parse_qudt_units_ttl,
    parse_theoria_entry,
    parse_ucum_essence_xml,
    parse_wikidata_entity_to_law,
)
from orthog_physguard.sources.cache import fetch_url_bytes
from orthog_physguard.units import RationalDimVec

HAS_SYMPY = importlib.util.find_spec("sympy") is not None


class TestBipmSiPrefixAlgebra(unittest.TestCase):
    def test_all_24_bipm_si_prefixes_and_unicode_normalization(self) -> None:
        self.assertEqual(len(SI_PREFIXES), 24)
        self.assertAlmostEqual(convert_value(1.0, "nm", "m"), 1e-9, places=18)
        self.assertAlmostEqual(convert_value(1.0, "um", "mm"), 1e-3, places=15)
        self.assertAlmostEqual(convert_value(1.0, "μm", "m"), 1e-6, places=15)
        self.assertAlmostEqual(convert_value(1.0, "GW", "MW"), 1000.0, places=9)
        self.assertAlmostEqual(convert_value(1.0, "hPa", "Pa"), 100.0, places=9)
        self.assertAlmostEqual(convert_value(1.0, "MeV", "J"), 1.602176634e-13, places=24)
        self.assertAlmostEqual(convert_value(1.0, "uC", "coulomb"), 1e-6, places=15)
        self.assertAlmostEqual(convert_value(1.0, "mT", "T"), 1e-3, places=15)
        self.assertAlmostEqual(convert_value(1.0, "kΩ", "Ohm"), 1000.0, places=9)
        self.assertAlmostEqual(convert_value(1.0, "Å", "nm"), 0.1, places=15)
        self.assertAlmostEqual(convert_value(1.0, "dam", "m"), 10.0, places=12)
        self.assertAlmostEqual(convert_value(1.0, "Qm", "Rm"), 1000.0, places=6)
        self.assertAlmostEqual(convert_value(1.0, "qm", "rm"), 1e-3, places=15)

        ur = resolve_unit("nm")
        self.assertEqual(ur.source, "bipm_si_prefix")
        self.assertEqual(ur.source_id, "n+m")

    def test_collision_safety_preserves_atomic_core_precedence(self) -> None:
        # 'C' is BIPM SI coulomb (Celsius is degC / °C only);
        # 'F' is BIPM SI farad (Fahrenheit is degF / °F only);
        # 'dC'/'dF'/'dK' remain intervals (NOT deci-C/deci-K!)
        self.assertFalse(parse_unit("C").is_affine_temp)
        self.assertEqual(parse_unit("C").dims, RationalDimVec.from_ints(0, 0, 1, 0, 1, 0, 0))
        self.assertAlmostEqual(convert_value(1e6, "uC", "C"), 1.0, places=12)
        self.assertTrue(parse_unit("degC").is_affine_temp)
        self.assertTrue(parse_unit("°C").is_affine_temp)
        self.assertFalse(parse_unit("F").is_affine_temp)
        self.assertEqual(parse_unit("F").dims, RationalDimVec.from_ints(-1, -2, 4, 0, 2, 0, 0))
        self.assertAlmostEqual(convert_value(1000.0, "mF", "F"), 1.0, places=12)
        self.assertTrue(parse_unit("degF").is_affine_temp)
        self.assertTrue(parse_unit("°F").is_affine_temp)
        self.assertAlmostEqual(convert_value(1.0, "dK", "K"), 1.0, places=12)
        self.assertAlmostEqual(convert_value(1.0, "dC", "K"), 1.0, places=12)
        self.assertAlmostEqual(convert_value(9.0, "dF", "K"), 5.0, places=12)
        self.assertAlmostEqual(convert_value(1.0, "min", "s"), 60.0, places=12)
        self.assertEqual(parse_unit("cd").dims, RationalDimVec.from_ints(0, 0, 0, 0, 0, 0, 1))
        self.assertAlmostEqual(parse_unit("u").si_scale, 1.66053906892e-27, places=36)
        # P0-5: US Customary BTU/lbf/lbm MUST NOT receive BIPM SI prefixes (prevents 1000x MBTU HVAC bug!)
        with self.assertRaises(ValueError):
            parse_unit("MBTU")
        with self.assertRaises(ValueError):
            parse_unit("MBtu")
        self.assertAlmostEqual(convert_value(1.0, "kBTU", "BTU"), 1000.0, places=9)
        self.assertAlmostEqual(convert_value(1.0, "MMBTU", "BTU"), 1e6, places=6)
        # P1-5: Gs is BIPM gigasecond (1e9 s), while Gauss is 1e-4 T
        self.assertAlmostEqual(convert_value(1.0, "Gs", "s"), 1e9, places=3)
        self.assertAlmostEqual(convert_value(1.0, "Gauss", "T"), 1e-4, places=12)
        # P2-4: compound Unicode degree rate °/s -> deg/s, plus °R -> R and °K -> K
        self.assertAlmostEqual(convert_value(180.0, "°/s", "rad/s"), math.pi, places=10)
        self.assertAlmostEqual(convert_value(491.67, "°R", "K"), 273.15, places=6)
        self.assertAlmostEqual(convert_value(300.0, "°K", "K"), 300.0, places=9)
        with self.assertRaises(ValueError) as dot_ctx:
            parse_unit("m..s")
        self.assertNotIn("could not convert string to float", str(dot_ctx.exception))


class TestNistCodata2022(unittest.TestCase):
    def test_bundled_offline_codata_snapshot_complete_and_exact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cr = CodataRegistry(SourceCache(Path(tmp)))
            self.assertTrue(cr.ensure_loaded(allow_online=False))
            self.assertEqual(cr.count, 355)
            for alias in CODATA_SYMBOL_ALIASES:
                c = cr.lookup(alias, allow_online=False)
                self.assertIsNotNone(c, f"CODATA alias '{alias}' failed to resolve offline")
            c_light = cr.lookup("c")
            assert c_light is not None
            self.assertEqual(c_light.value, 299792458.0)
            self.assertTrue(c_light.exact)
            self.assertEqual(c_light.dims, RationalDimVec.from_ints(0, 1, -1, 0, 0, 0, 0))

            eps0 = cr.lookup("eps_0")
            assert eps0 is not None
            self.assertAlmostEqual(eps0.si_value, 8.8541878188e-12, places=20)
            self.assertEqual(eps0.dims, RationalDimVec.from_ints(-1, -3, 4, 0, 2, 0, 0))

            sigma = cr.lookup("sigma_SB")
            assert sigma is not None
            self.assertAlmostEqual(sigma.si_value, 5.670374419e-8, places=15)
            self.assertEqual(sigma.dims, RationalDimVec.from_ints(1, 0, -3, -4, 0, 0, 0))

            # P0-2: Previously corrupted E_h, MeV/c, and (GeV/c^2)^-2 constants MUST have exact non-zero SI dims!
            ev_eh = cr.lookup("electron volt-hartree relationship")
            assert ev_eh is not None
            self.assertEqual(ev_eh.dims, RationalDimVec.from_ints(1, 2, -2, 0, 0, 0, 0))
            self.assertAlmostEqual(ev_eh.si_value, 1.602176634e-19, places=28)

            mom_mevc = cr.lookup("natural unit of momentum in MeV/c")
            assert mom_mevc is not None
            self.assertEqual(mom_mevc.dims, RationalDimVec.from_ints(1, 1, -1, 0, 0, 0, 0))

            g_hbarc = cr.lookup("Newtonian constant of gravitation over h-bar c")
            assert g_hbarc is not None
            self.assertEqual(g_hbarc.dims, RationalDimVec.from_ints(-2, 0, 0, 0, 0, 0, 0))
            self.assertTrue(math.isclose(g_hbarc.si_value, 2.1111e15, rel_tol=1e-3))

            # P0-2 & P1-1: P_std is 100000 Pa; T_0_C must NOT alias pressure; short unit strings must NOT pollute!
            p_std = cr.lookup("P_std")
            assert p_std is not None
            self.assertEqual(p_std.value, 100000.0)
            self.assertIsNone(cr.lookup("T_0_C"))
            for non_const in ("m", "Pa", "bar", "W", "R", "C", "H", "g"):
                self.assertIsNone(cr.lookup(non_const), f"Short query '{non_const}' falsely matched a CODATA constant!")


class TestUcumAndQudtParsers(unittest.TestCase):
    def test_ucum_xml_recursive_compiler_and_nonlinear_refusal(self) -> None:
        sample_xml = b"""<?xml version="1.0" encoding="ascii"?>
<root xmlns="http://unitsofmeasure.org/ucum-essence" version="2.3">
  <prefix Code="k" CODE="K"><name>kilo</name><value value="1e3"/></prefix>
  <prefix Code="m" CODE="M"><name>milli</name><value value="1e-3"/></prefix>
  <prefix Code="u" CODE="U"><name>micro</name><value value="1e-6"/></prefix>
  <prefix Code="d" CODE="D"><name>deci</name><value value="1e-1"/></prefix>
  <base-unit Code="m" CODE="M" dim="L"><name>meter</name><property>length</property></base-unit>
  <base-unit Code="s" CODE="S" dim="T"><name>second</name><property>time</property></base-unit>
  <base-unit Code="g" CODE="G" dim="M"><name>gram</name><property>mass</property></base-unit>
  <base-unit Code="K" CODE="K" dim="C"><name>kelvin</name><property>temperature</property></base-unit>
  <base-unit Code="C" CODE="C" dim="Q"><name>coulomb</name><property>charge</property></base-unit>
  <base-unit Code="rad" CODE="RAD" dim="A"><name>radian</name><property>angle</property></base-unit>
  <base-unit Code="cd" CODE="CD" dim="F"><name>candela</name><property>luminosity</property></base-unit>
  <unit Code="L" isMetric="yes"><name>liter</name><property>volume</property><value Unit="dm3" value="1"/></unit>
  <unit Code="mol" isMetric="yes"><name>mole</name><property>amount</property><value Unit="1" value="6.02214076e23"/></unit>
  <unit Code="N" isMetric="yes"><name>newton</name><property>force</property><value Unit="kg.m/s2" value="1"/></unit>
  <unit Code="J" isMetric="yes"><name>joule</name><property>energy</property><value Unit="N.m" value="1"/></unit>
  <unit Code="h" isMetric="no"><name>hour</name><property>time</property><value Unit="s" value="3600"/></unit>
  <unit Code="[Btu_IT]" isMetric="no"><name>British thermal unit IT</name><property>energy</property><value Unit="J" value="1055.05585262"/></unit>
  <unit Code="Cel" isMetric="yes" isSpecial="yes"><name>degree Celsius</name><property>temperature</property><value Unit="K" value="1"/></unit>
  <unit Code="B" isMetric="yes" isSpecial="yes"><name>bel</name><property>level</property><value Unit="1" value="1"/></unit>
  <unit Code="[IU]" isMetric="yes" isArbitrary="yes"><name>international unit</name><property>arbitrary</property><value Unit="1" value="1"/></unit>
</root>"""
        ver, prefixes, compiled = parse_ucum_essence_xml(sample_xml)
        self.assertEqual(ver, "2.3")
        self.assertEqual(prefixes["k"], 1000.0)
        self.assertEqual(compiled["mol"].dims_exponents, ("0", "0", "0", "0", "0", "1", "0"))
        self.assertEqual(compiled["N"].dims_exponents, ("1", "1", "-2", "0", "0", "0", "0"))
        self.assertAlmostEqual(compiled["[Btu_IT]"].si_scale, 1055.05585262, places=6)
        self.assertTrue(compiled["Cel"].is_affine_temp)
        self.assertTrue(compiled["B"].non_linear)
        # P1-2: isArbitrary="yes" units MUST be flagged non_linear/incommensurable!
        self.assertTrue(compiled["[IU]"].non_linear)

        with tempfile.TemporaryDirectory() as tmp:
            sc = SourceCache(Path(tmp))
            sc.put_json("ucum", "ucum_essence_compiled", {
                "version": ver, "prefixes": prefixes, "units": [r.to_dict() for r in compiled.values()],
            })
            ur = UcumRegistry(sc)
            btuh = ur.resolve("[Btu_IT]/h")
            assert btuh is not None
            self.assertEqual(btuh.unit_spec.dims, RationalDimVec.from_ints(1, 2, -3, 0, 0, 0, 0))
            self.assertAlmostEqual(btuh.unit_spec.si_scale, 1055.05585262 / 3600.0, places=8)

            # P1-2: Parenthesized exponents `(m/s)2` and `10*3/uL` work cleanly
            vel2 = ur.resolve("(m/s)2")
            assert vel2 is not None
            self.assertEqual(vel2.unit_spec.dims, RationalDimVec.from_ints(0, 2, -2, 0, 0, 0, 0))
            cnt = ur.resolve("10*3/uL")
            assert cnt is not None
            self.assertEqual(cnt.unit_spec.dims, RationalDimVec.from_ints(0, -3, 0, 0, 0, 0, 0))
            self.assertAlmostEqual(cnt.unit_spec.si_scale, 1e12, places=2)

            # Non-linear dB, English 'bel', and arbitrary '[IU]' MUST raise ValueError!
            for bad_u in ("dB", "bel", "[IU]"):
                with self.assertRaises(ValueError, msg=f"Expected refusal for UCUM '{bad_u}'"):
                    ur.resolve(bad_u)

    def test_qudt_dimension_vector_bijection_affine_pre_offset_and_filters(self) -> None:
        d_htc = parse_qudt_dimension_vector("qkdv:A0E0L0I0M1H-1T-3D0")
        self.assertEqual(d_htc, RationalDimVec.from_ints(1, 0, -3, -1, 0, 0, 0))
        d_gas = parse_qudt_dimension_vector("qkdv:A-1E0L2I0M1H-1T-2D0")
        self.assertEqual(d_gas, RationalDimVec.from_ints(1, 2, -2, -1, 0, -1, 0))

        sample_ttl = """
unit:DARCY
  a qudt:DerivedUnit, qudt:Unit ;
  dcterms:description "Not qkdv:A0E0L1I0M0H0T0D0 prose reference." ;
  qudt:conversionMultiplierSN 9.869233E-13 ;
  qudt:hasDimensionVector qkdv:A0E0L2I0M0H0T0D0 ;
  qudt:hasQuantityKind quantitykind:Permeability, quantitykind:Area ;
  qudt:symbol "D" ;
  rdfs:label "Darcy"@en .

unit:DEBYE
  a qudt:Unit ;
  qudt:conversionMultiplierSN 3.335641E-30 ;
  qudt:hasDimensionVector qkdv:A0E1L1I0M0H0T1D0 ;
  qudt:symbol "D" ;
  rdfs:label "Debye"@en .

unit:DEG_F
  a qudt:Unit ;
  qudt:conversionMultiplierSN 5.555555555555556E-1 ;
  qudt:conversionOffsetSN 4.5967E2 ;
  qudt:hasDimensionVector qkdv:A0E0L0I0M0H1T0D0 ;
  rdfs:label "Degree Fahrenheit"@en .

unit:MilliDEG_C
  a qudt:Unit ;
  qudt:conversionMultiplierSN 1.0E-3 ;
  qudt:conversionOffsetSN 2.7315E5 ;
  qudt:hasDimensionVector qkdv:A0E0L0I0M0H1T0D0 ;
  rdfs:label "Millidegree Celsius"@en .

unit:PHON
  a qudt:LogarithmicUnit, qudt:Unit ;
  qudt:conversionMultiplierSN 1.0E0 ;
  qudt:hasDimensionVector qkdv:A0E0L0I0M0H0T0D1 ;
  rdfs:label "Phon"@en .

unit:CCY_USD
  a qudt:CurrencyUnit, qudt:Unit ;
  qudt:conversionMultiplierSN 1.0E0 ;
  qudt:hasDimensionVector qkdv:A0E0L0I0M0H0T0D1 ;
  rdfs:label "US Dollar"@en .

unit:OLD_DEPRECATED
  a qudt:Unit ;
  qudt:deprecated true ;
  qudt:conversionMultiplierSN 1.0E0 ;
  qudt:hasDimensionVector qkdv:A0E0L1I0M0H0T0D0 ;
  rdfs:label "Deprecated"@en .

unit:INLINE_M
  a qudt:Unit ; qudt:hasDimensionVector qkdv:A0E0L1I0M0H0T0D0 ; qudt:conversionMultiplierSN 1.0E0 ; rdfs:label "Inline Meter"@en .
"""
        recs = parse_qudt_units_ttl(sample_ttl)
        ids = {r.qudt_id for r in recs}
        self.assertEqual(ids, {"DARCY", "DEBYE", "DEG_F", "MilliDEG_C", "INLINE_M"})
        darcy = next(r for r in recs if r.qudt_id == "DARCY")
        # P2-3: comma-separated quantityKinds both captured!
        self.assertEqual(set(darcy.quantity_kinds), {"Area", "Permeability"})

        with tempfile.TemporaryDirectory() as tmp:
            sc = SourceCache(Path(tmp))
            sc.put_json("qudt", "qudt_units_all", {"units": [r.to_dict() for r in recs]})
            qr = QudtRegistry(sc)
            # P0-1: exact QUDT pre-offset affine temperature conversion!
            deg_f = qr.resolve("DEG_F")
            assert deg_f is not None
            self.assertAlmostEqual(deg_f.unit_spec.to_si(32.0), 273.15, places=6)
            self.assertAlmostEqual(deg_f.unit_spec.to_si(212.0), 373.15, places=6)
            mdeg_c = qr.resolve("MilliDEG_C")
            assert mdeg_c is not None
            self.assertAlmostEqual(mdeg_c.unit_spec.to_si(0.0), 273.15, places=6)
            self.assertAlmostEqual(mdeg_c.unit_spec.to_si(1000.0), 274.15, places=6)
            # P1-3: Cross-dimension colliding symbol 'D' (DARCY vs DEBYE) MUST NOT silently pick one!
            self.assertIsNone(qr.resolve("D"))
            self.assertIsNotNone(qr.resolve("DARCY"))
            self.assertIsNone(qr.resolve("PHON"))
            self.assertIsNone(qr.resolve("CCY_USD"))
            self.assertIsNone(qr.resolve("OLD_DEPRECATED"))


class TestLatexNormalizerAndWikidataSelfCheck(unittest.TestCase):
    def test_scientific_latex_equations_and_honest_refusals(self) -> None:
        r_coul = latex_equation_to_algebraic(
            r"F = \frac{1}{4 \pi \varepsilon_0} \frac{q_1 q_2}{r^2}",
            known_latex_symbols=["F", "q_1", "q_2", "r"],
        )
        self.assertTrue(r_coul.supported)
        self.assertIn("eps_0", r_coul.equation)
        self.assertIn("q_1 * q_2", r_coul.equation)

        # P0-4 #2: Exact TeX single-token unbraced subscripts (never merge m_1m_2, k_BT, v_0t, q_1q_2!)
        r_grav = latex_equation_to_algebraic(r"F = G \frac{m_1m_2}{r^2}")
        self.assertTrue(r_grav.supported)
        self.assertIn("m_1 * m_2", r_grav.equation)
        r_boltz = latex_equation_to_algebraic(r"E = \frac{3}{2} k_BT")
        self.assertTrue(r_boltz.supported)
        self.assertIn("k_B * T", r_boltz.equation)
        r_kin = latex_equation_to_algebraic(r"x = v_0t + \frac{1}{2}at^2")
        self.assertTrue(r_kin.supported)
        self.assertIn("v_0 * t", r_kin.equation)

        # P0-4 #1 case-sensitive ODE: algebraic Re = D*v/(d*nu) MUST be accepted!
        r_re = latex_equation_to_algebraic(r"\mathrm{Re} = \frac{D v}{d \nu}")
        self.assertTrue(r_re.supported, r_re.unsupported_reason)

        # P0-4 #3: \log_2 x^2 -> (ln(x^2) / ln(2)), NOT (ln(x)/ln(2))^2!
        r_log = latex_equation_to_algebraic(r"y = \log_2 x^2")
        self.assertTrue(r_log.supported)
        self.assertIn("ln(x^2)", r_log.equation)

        # P0-4 #5: \sin 2\theta -> sin(2 * theta)
        r_rng = latex_equation_to_algebraic(r"R = \frac{v_0^2}{g} \sin 2\theta")
        self.assertTrue(r_rng.supported)
        self.assertIn("sin(2 * theta)", r_rng.equation)

        # P1-4: superscript-before-subscript v^2_1 -> v_1^2 and \Delta\lambda -> Delta_lambda
        r_sup = latex_equation_to_algebraic(r"v^2_2 = v^2_1 + 2 a \Delta\lambda")
        self.assertTrue(r_sup.supported)
        self.assertIn("v_1^2", r_sup.equation)
        self.assertIn("Delta_lambda", r_sup.equation)

        r_snell = latex_equation_to_algebraic(
            r"\frac{\sin\theta_1}{\sin\theta_2} = \frac{v_1}{v_2} = \frac{\lambda_1}{\lambda_2} = \frac{n_2}{n_1}"
        )
        self.assertTrue(r_snell.supported)
        self.assertEqual(len(r_snell.alternate_equations), 5)

        r_vdw = latex_equation_to_algebraic(r"\left(p + \frac{a'}{v^2}\right)\left(v-b'\right) = kT")
        self.assertTrue(r_vdw.supported)
        self.assertIn("a_prime", r_vdw.equation)
        self.assertIn("k * T", r_vdw.equation)

        r_nernst = latex_equation_to_algebraic(
            r"E_{\mathrm{cell}}=E_{\mathrm{cell}}^\ominus-\frac{RT}{zF}\ln Q_\mathrm{r}"
        )
        self.assertTrue(r_nernst.supported)
        self.assertIn("E_cell_std", r_nernst.equation)
        self.assertIn("ln(Q_r)", r_nernst.equation)

        r_shannon = latex_equation_to_algebraic(r"C = B \log_2 \left( 1 + \frac{S}{N} \right)")
        self.assertTrue(r_shannon.supported)
        self.assertIn("ln(2)", r_shannon.equation)

        # Legacy TeX font switches ({\rm g}) + infix \over fraction (Newton's universal gravitation on Wikidata!)
        r_ng = latex_equation_to_algebraic(r"F_{\rm g} = G {m_1 m_2 \over r^2}", known_latex_symbols=[r"F_{\rm g}", "G", "m", "r"])
        self.assertTrue(r_ng.supported, r_ng.unsupported_reason)
        self.assertIn("F_g", r_ng.equation)
        self.assertIn("m_1 * m_2", r_ng.equation)

        # \Delta followed by subscripted/standard-state symbol, braced exponent, TeX single-token rules & {\it m v}
        r_dh = latex_equation_to_algebraic(r"\Delta H_{\mathrm{vap}} = Q / n")
        self.assertTrue(r_dh.supported)
        self.assertEqual(r_dh.equation, "Delta_H_vap = Q / n")
        r_dg = latex_equation_to_algebraic(r"\Delta G^\ominus = - R T \ln K")
        self.assertTrue(r_dg.supported)
        self.assertEqual(r_dg.equation, "Delta_G_std = - R * T * ln(K)")
        r_dlam = latex_equation_to_algebraic(r"k = A e^{-\Delta \lambda}")
        self.assertTrue(r_dlam.supported)
        self.assertEqual(r_dlam.equation, "k = A * e^(- Delta_lambda)")
        r_dth = latex_equation_to_algebraic(r"E = {\Delta \theta}")
        self.assertTrue(r_dth.supported)
        self.assertEqual(r_dth.equation, "E = (Delta_theta)")
        r_dvet = latex_equation_to_algebraic(r"y = \Delta v_et")
        self.assertTrue(r_dvet.supported)
        self.assertEqual(r_dvet.equation, "y = Delta_v_e * t")
        r_dt12 = latex_equation_to_algebraic(r"y = \Delta T_1T_2")
        self.assertTrue(r_dt12.supported)
        self.assertEqual(r_dt12.equation, "y = Delta_T_1 * T_2")
        r_dtsup = latex_equation_to_algebraic(r"y = \Delta T^2_1")
        self.assertTrue(r_dtsup.supported)
        self.assertEqual(r_dtsup.equation, "y = Delta_T_1^2")
        # \left(a \over b\right)^2 MUST preserve outer parentheses -> (a/b)^2, NOT a/b^2!
        r_lov = latex_equation_to_algebraic(r"y = \left( a \over b \right)^2")
        self.assertTrue(r_lov.supported)
        self.assertEqual(r_lov.equation, "y = (((a) / (b)))^2")
        # \equiv before \over and {\it m v} preserving math-italic product & subscripted ratio d_1/d_2
        r_eqv = latex_equation_to_algebraic(r"p \equiv F \over A")
        self.assertTrue(r_eqv.supported)
        self.assertEqual(r_eqv.equation, "p = ((F) / (A))")
        r_it = latex_equation_to_algebraic(r"F = {\it m v}")
        self.assertTrue(r_it.supported)
        self.assertEqual(r_it.equation, "F = (m * v)")
        r_dratio = latex_equation_to_algebraic(r"r = \frac{d_1}{d_2}")
        self.assertTrue(r_dratio.supported)

        # Strict honest refusals of ODEs (incl. parenthesized/braced/infix \over/\left...\right), PDEs, integrals,
        # vectors ({\bf F}), double \over, \Delta(x+y), inverse trig, ambiguous \cos \omega t, raw |...|, Unicode ≤, and LHS V(r)!
        for bad_tex in (
            r"F = \frac{dp}{dt}",
            r"F = {dp \over dt}",
            r"F = {{\rm d}p \over {\rm d}t}",
            r"F = {{\mathrm d} p \over {\mathrm d} t}",
            r"F = \frac{{\rm d}{\it p}}{{\rm d}{\it t}}",
            r"F = \frac{{\rm d}^2 {\it x}}{{\rm d} {\it t}^2}",
            r"F = \frac{d{p}}{d{t}}",
            r"F = \left( dp \over dt \right)",
            r"F = m \left( dv \over dt \right)",
            r"F = \frac{d(mv)}{dt}",
            r"F = {d(mv) \over dt}",
            r"F = \frac{d p_{x}}{dt}",
            r"F = {d p_{\rm x} \over dt}",
            r"F = \frac{d^2 x_{1}}{dt^2}",
            r"y = a \over b \over c",
            r"y = \Delta(x + y)",
            r"y = \Delta{x + y}",
            r"{\bf F} = m {\bf a}",
            r"F = \frac{\mathrm{d}p}{\mathrm{d}t}",
            r"F = \frac{d}{dt}(m v)",
            r"F = \frac{\mathrm{d}}{\mathrm{d}t}(m v)",
            r"\frac{\partial T}{\partial t} = \alpha \nabla^2 T",
            r"W = \int F dx",
            r"\vec{F} = q \vec{v} \times \vec{B}",
            r"E = \sum_i E_i",
            r"F \propto \frac{1}{r^2}",
            r"\theta = \sin^{-1}(x)",
            r"x = A \cos \omega t",
            r"F = \frac{|q_1 q_2|}{r^2}",
            r"a ≤ b",
            r"V(r) = -\frac{G M}{r}",
            r"B(\nu, T) = \frac{2 h \nu^3}{c^2}",
        ):
            res = latex_equation_to_algebraic(bad_tex)
            self.assertFalse(res.supported, f"Expected honest refusal for '{bad_tex}', got {res}")

    def test_isq_p4020_parser_and_wikidata_dimensional_self_verification(self) -> None:
        self.assertEqual(
            parse_isq_dimension(r"\mathsf{L} \mathsf{M} \mathsf{T}^{-2}"),
            RationalDimVec.from_ints(1, 1, -2, 0, 0, 0, 0),
        )
        self.assertEqual(
            parse_isq_dimension(r"\mathsf{L}^{2} \mathsf{M} \mathsf{T}^{-2} \mathsf{\Theta}^{-1} \mathsf{N}^{-1}"),
            RationalDimVec.from_ints(1, 2, -2, -1, 0, -1, 0),
        )
        self.assertEqual(parse_isq_dimension(r"\mathsf{1}"), RationalDimVec.dimensionless())

        q_entities = {
            "Q_F": {"labels": {"en": {"value": "force"}}, "claims": {"P4020": [{"mainsnak": {"datavalue": {"value": r"\mathsf{L} \mathsf{M} \mathsf{T}^{-2}"}}}]}},
            "Q_q": {"labels": {"en": {"value": "electric charge"}}, "claims": {"P4020": [{"mainsnak": {"datavalue": {"value": r"\mathsf{T} \mathsf{I}"}}}]}},
            "Q_r": {"labels": {"en": {"value": "distance"}}, "claims": {"P4020": [{"mainsnak": {"datavalue": {"value": r"\mathsf{L}"}}}]}},
            "Q_t": {"labels": {"en": {"value": "time"}}, "claims": {"P4020": [{"mainsnak": {"datavalue": {"value": r"\mathsf{T}"}}}]}},
            "Q_E": {"labels": {"en": {"value": "energy"}}, "claims": {"P4020": [{"mainsnak": {"datavalue": {"value": r"\mathsf{L}^2 \mathsf{M} \mathsf{T}^{-2}"}}}]}},
            "Q_m": {"labels": {"en": {"value": "mass"}}, "claims": {"P4020": [{"mainsnak": {"datavalue": {"value": r"\mathsf{M}"}}}]}},
            "Q_g": {"labels": {"en": {"value": "acceleration"}}, "claims": {"P4020": [{"mainsnak": {"datavalue": {"value": r"\mathsf{L} \mathsf{T}^{-2}"}}}]}},
            "Q_c": {"labels": {"en": {"value": "speed of light"}}, "claims": {"P4020": [{"mainsnak": {"datavalue": {"value": r"\mathsf{L} \mathsf{T}^{-1}"}}}]}},
            "Q_alpha": {"labels": {"en": {"value": "fine-structure constant"}}, "claims": {"P4020": [{"mainsnak": {"datavalue": {"value": r"\mathsf{1}"}}}]}},
        }
        good_entity = {
            "lastrevid": 12345,
            "labels": {"en": {"value": "Coulomb's law"}},
            "descriptions": {"en": {"value": "electrostatic force law"}},
            "claims": {
                "P2534": [
                    {"rank": "deprecated", "mainsnak": {"datavalue": {"value": r"F = \frac{q_1 q_2}{r^2}"}}},
                    {"rank": "preferred", "mainsnak": {"datavalue": {"value": r"F = \frac{1}{4 \pi \varepsilon_0} \frac{q_1 q_2}{r^2}"}}},
                ],
                "P7235": [
                    {"mainsnak": {"datavalue": {"value": "F"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_F"}}}]}},
                    {"mainsnak": {"datavalue": {"value": "q_1"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_q"}}}]}},
                    {"mainsnak": {"datavalue": {"value": "q_2"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_q"}}}]}},
                    {"mainsnak": {"datavalue": {"value": "r"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_r"}}}]}},
                ],
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            hub = KnowledgeHub(Path(tmp))
            hub.codata.ensure_loaded(allow_online=False)
            cand_ok = parse_wikidata_entity_to_law("Q83152", good_entity, quantity_entities=q_entities, codata=hub.codata)
            assert cand_ok is not None
            self.assertTrue(cand_ok.supported)
            self.assertEqual(cand_ok.dimensional_self_check, "passed")
            self.assertEqual(cand_ok.trust_tier, "external_dimensionally_verified")

            # P0-6 #1: Broken alternate equation in chained equality MUST fail 7D SI self-check!
            bad_chain = {
                "lastrevid": 1,
                "labels": {"en": {"value": "Bad chain"}},
                "claims": {
                    "P2534": [{"mainsnak": {"datavalue": {"value": "x_1 = x_2 = t_1"}}}],
                    "P7235": [
                        {"mainsnak": {"datavalue": {"value": "x_1"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_r"}}}]}},
                        {"mainsnak": {"datavalue": {"value": "x_2"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_r"}}}]}},
                        {"mainsnak": {"datavalue": {"value": "t_1"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_t"}}}]}},
                    ],
                },
            }
            cand_chain = parse_wikidata_entity_to_law("Q888", bad_chain, quantity_entities=q_entities, codata=hub.codata)
            assert cand_chain is not None
            self.assertEqual(cand_chain.dimensional_self_check, "failed")
            self.assertEqual(cand_chain.trust_tier, "external_dimension_mismatch_rejected")

            # P0-6 #2: Elementary charge 'e' [T I] in fine-structure constant MUST pass 7D SI self-check!
            alpha_ent = {
                "lastrevid": 2,
                "labels": {"en": {"value": "Fine-structure constant"}},
                "claims": {
                    "P2534": [{"mainsnak": {"datavalue": {"value": r"\alpha = \frac{e^2}{4 \pi \varepsilon_0 \hbar c}"}}}],
                    "P7235": [
                        {"mainsnak": {"datavalue": {"value": r"\alpha"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_alpha"}}}]}},
                        {"mainsnak": {"datavalue": {"value": "e"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_q"}}}]}},
                        {"mainsnak": {"datavalue": {"value": "c"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_c"}}}]}},
                    ],
                },
            }
            cand_alpha = parse_wikidata_entity_to_law("Q_ALPHA", alpha_ent, quantity_entities=q_entities, codata=hub.codata)
            assert cand_alpha is not None
            self.assertEqual(cand_alpha.dimensional_self_check, "passed")

            # P0-6 #3: Potential energy U = m g h with missing P4020 on h MUST stay 'unverified' (NEVER guessed as Planck h!)
            pe_ent = {
                "lastrevid": 3,
                "labels": {"en": {"value": "Potential energy"}},
                "claims": {
                    "P2534": [{"mainsnak": {"datavalue": {"value": r"U = m g h"}}}],
                    "P7235": [
                        {"mainsnak": {"datavalue": {"value": "U"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_E"}}}]}},
                        {"mainsnak": {"datavalue": {"value": "m"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_m"}}}]}},
                        {"mainsnak": {"datavalue": {"value": "g"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_g"}}}]}},
                    ],
                },
            }
            cand_pe = parse_wikidata_entity_to_law("Q_PE", pe_ent, quantity_entities=q_entities, codata=hub.codata)
            assert cand_pe is not None
            self.assertEqual(cand_pe.dimensional_self_check, "unverified")

            hub.cache.put_json("wikidata_laws", "Q83152", cand_ok.to_dict())
            if HAS_SYMPY:
                ok_res = verify_governing_law(
                    "F * r^2 = q_1 * q_2 / (4 * pi * eps_0)",
                    "Q83152",
                    allow_external_lookup=False,
                    knowledge_hub=hub,
                )
                self.assertEqual(ok_res.status, "passed")
                self.assertEqual(ok_res.law_source, "wikidata")
                self.assertEqual(ok_res.law_dimensional_self_check, "passed")

                bad_res = verify_governing_law(
                    "F = q_1 * q_2 / (eps_0 * r^2)",
                    "Q83152",
                    allow_external_lookup=False,
                    knowledge_hub=hub,
                )
                self.assertEqual(bad_res.status, "failed")
                self.assertEqual(bad_res.defect_type, "constant_factor")

            # Adversarial CGS/vandalized entity -> MUST FAIL 7D SI self-check and be REFUSED!
            bad_entity = {
                "lastrevid": 999,
                "labels": {"en": {"value": "Broken CGS Coulomb"}},
                "claims": {
                    "P2534": [{"mainsnak": {"datavalue": {"value": r"F = \frac{q_1 q_2}{r^2}"}}}],
                    "P7235": good_entity["claims"]["P7235"],
                },
            }
            cand_bad = parse_wikidata_entity_to_law("Q999999", bad_entity, quantity_entities=q_entities, codata=hub.codata)
            assert cand_bad is not None
            self.assertEqual(cand_bad.dimensional_self_check, "failed")
            self.assertEqual(cand_bad.trust_tier, "external_dimension_mismatch_rejected")
            hub.cache.put_json("wikidata_laws", "Q999999", cand_bad.to_dict())

            refused = verify_governing_law("F = q_1 * q_2 / r^2", "Q999999", knowledge_hub=hub)
            self.assertEqual(refused.status, "unverified")
            self.assertEqual(refused.defect_type, "external_source_dimension_error")

            # Multi-P2534 ranking: when Formula #1 is CGS (fails 7D SI) and Formula #2 is SI (passes 7D SI),
            # MUST select the SI-verified formula instead of early-breaking on Formula #1!
            multi_p2534_ent = {
                "lastrevid": 555,
                "labels": {"en": {"value": "Multi-form Coulomb"}},
                "claims": {
                    "P2534": [
                        {"rank": "normal", "mainsnak": {"datavalue": {"value": r"F = \frac{q_1 q_2}{r^2}"}}},
                        {"rank": "normal", "mainsnak": {"datavalue": {"value": r"F = \frac{1}{4 \pi \varepsilon_0} \frac{q_1 q_2}{r^2}"}}},
                    ],
                    "P7235": good_entity["claims"]["P7235"],
                },
            }
            cand_multi = parse_wikidata_entity_to_law("Q555555", multi_p2534_ent, quantity_entities=q_entities, codata=hub.codata)
            assert cand_multi is not None
            self.assertEqual(cand_multi.dimensional_self_check, "passed")
            self.assertIn("eps_0", cand_multi.canonical_equation)

            # 1-hop ontology dimension resolution (P279 subclass, P8111/P7825 UCUM, P1181 dimensionless, safe index m -> m_1, m_2)
            hop_q_entities = {
                **q_entities,
                "Q_VEL": {"labels": {"en": {"value": "velocity"}}, "claims": {"P4020": [{"mainsnak": {"datavalue": {"value": r"\mathsf{L} \mathsf{T}^{-1}"}}}]}},
                "Q_EXH_VEL": {"labels": {"en": {"value": "exhaust velocity"}}, "claims": {"P279": [{"mainsnak": {"datavalue": {"value": {"id": "Q_VEL"}}}}]}},
                "Q_UNIT_G": {"labels": {"en": {"value": "m3/(kg s2)"}}, "claims": {"P7825": [{"mainsnak": {"datavalue": {"value": "m3/(kg.s2)"}}}]}},
                "Q_G_CONST": {
                    "labels": {"en": {"value": "Newtonian gravitational constant"}},
                    "claims": {
                        "P31": [{"mainsnak": {"datavalue": {"value": {"id": "Q173227"}}}}],
                        "P8111": [{"mainsnak": {"datavalue": {"value": {"id": "Q_UNIT_G"}}}}],
                    },
                },
                "Q_DIMLESS_CONST": {
                    "labels": {"en": {"value": "fine-structure constant"}},
                    "claims": {
                        "P31": [{"mainsnak": {"datavalue": {"value": {"id": "Q173227"}}}}, {"mainsnak": {"datavalue": {"value": {"id": "Q1193095"}}}}],
                        "P1181": [{"mainsnak": {"datavalue": {"value": {"amount": "+0.0072973525693", "unit": "1"}}}}],
                    },
                },
                "Q_B_FIELD": {"labels": {"en": {"value": "magnetic flux density"}}, "claims": {"P4020": [{"mainsnak": {"datavalue": {"value": r"\mathsf{M} \mathsf{T}^{-2} \mathsf{I}^{-1}"}}}]}},
                "Q_H_FIELD": {"labels": {"en": {"value": "magnetic field strength"}}, "claims": {"P4020": [{"mainsnak": {"datavalue": {"value": r"\mathsf{L}^{-1} \mathsf{I}"}}}]}},
                "Q_MU_REL": {"labels": {"en": {"value": "relative permeability"}}, "claims": {"P4020": [{"mainsnak": {"datavalue": {"value": r"\mathsf{1}"}}}]}},
                "Q_G_NO_UNIT_P1181": {
                    "labels": {"en": {"value": "gravitational constant test"}},
                    "claims": {
                        "P31": [{"mainsnak": {"datavalue": {"value": {"id": "Q173227"}}}}],
                        "P1181": [{"mainsnak": {"datavalue": {"value": {"amount": "+6.67430e-11", "unit": "1"}}}}],
                        "P8111": [{"mainsnak": {"datavalue": {"value": {"id": "Q_UNIT_G"}}}}],
                    },
                },
                "Q_UNIT_BAD": {"labels": {"en": {"value": "unparseable"}}, "claims": {"P7825": [{"mainsnak": {"datavalue": {"value": "MeV/c2"}}}]}},
                "Q_UNIT_EV": {"labels": {"en": {"value": "electronvolt"}}, "claims": {"P7825": [{"mainsnak": {"datavalue": {"value": "eV"}}}]}},
                "Q_CONFLICT_P111": {
                    "labels": {"en": {"value": "conflicting quantity"}},
                    "claims": {
                        "P111": [
                            {"mainsnak": {"datavalue": {"value": {"id": "Q_r"}}}},
                            {"mainsnak": {"datavalue": {"value": {"id": "Q_m"}}}},
                        ],
                        "P279": [{"mainsnak": {"datavalue": {"value": {"id": "Q_r"}}}}],
                    },
                },
                "Q_PARTIAL_P8111": {
                    "labels": {"en": {"value": "partial unit quantity"}},
                    "claims": {
                        "P8111": [
                            {"mainsnak": {"datavalue": {"value": {"id": "Q_UNIT_BAD"}}}},
                            {"mainsnak": {"datavalue": {"value": {"id": "Q_UNIT_EV"}}}},
                        ],
                    },
                },
            }
            from orthog_physguard.sources.latex_parser import normalize_latex_symbol
            # P2: normalize_latex_symbol returns "" cleanly on compound \Delta(...) instead of crashing
            self.assertEqual(normalize_latex_symbol(r"\Delta(x+y)"), "")
            self.assertEqual(normalize_latex_symbol(r"\Delta{a+b}"), "")

            from orthog_physguard.sources.wikidata import _resolve_quantity_entity_dims, _ucum_p7825_to_dims
            # P0-5 & P1: Strict UCUM P7825 parsing MUST NOT collide with HVAC ATOMIC_UNITS (R, dC, dF, kt, ft) or UCUM 'at'!
            self.assertIsNone(_ucum_p7825_to_dims("R"))
            self.assertEqual(_ucum_p7825_to_dims("at"), RationalDimVec.from_ints(1, -1, -2, 0, 0, 0, 0))
            self.assertEqual(_ucum_p7825_to_dims("dC"), RationalDimVec.from_ints(0, 0, 1, 0, 1, 0, 0))
            self.assertEqual(_ucum_p7825_to_dims("dF"), RationalDimVec.from_ints(-1, -2, 4, 0, 2, 0, 0))
            self.assertEqual(_ucum_p7825_to_dims("kt"), RationalDimVec.from_ints(1, 0, 0, 0, 0, 0, 0))
            self.assertEqual(_ucum_p7825_to_dims("ft"), RationalDimVec.from_ints(1, 0, 0, 0, 0, 0, 0))
            self.assertEqual(_ucum_p7825_to_dims("/s"), RationalDimVec.from_ints(0, 0, -1, 0, 0, 0, 0))
            self.assertEqual(_ucum_p7825_to_dims("10*-3/L"), RationalDimVec.from_ints(0, -3, 0, 0, 0, 0, 0))
            # P0-6 & P1-1: Bare P1181 unit='1' NEVER overrides P8111; conflicting P111 & partial P8111 fail closed!
            self.assertEqual(
                _resolve_quantity_entity_dims(hop_q_entities["Q_G_NO_UNIT_P1181"], hop_q_entities, codata=hub.codata),
                RationalDimVec.from_ints(-1, 3, -2, 0, 0, 0, 0),
            )
            self.assertIsNone(_resolve_quantity_entity_dims(hop_q_entities["Q_CONFLICT_P111"], hop_q_entities, codata=hub.codata))
            self.assertIsNone(_resolve_quantity_entity_dims(hop_q_entities["Q_PARTIAL_P8111"], hop_q_entities, codata=hub.codata))

            # P0-7: B = mu * mu_0 * H MUST NOT inherit dimensionless mu onto vacuum constant mu_0!
            mag_ent = {
                "lastrevid": 781,
                "labels": {"en": {"value": "Magnetic flux density in linear medium"}},
                "claims": {
                    "P2534": [{"mainsnak": {"datavalue": {"value": r"B = \mu \mu_0 H"}}}],
                    "P7235": [
                        {"mainsnak": {"datavalue": {"value": "B"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_B_FIELD"}}}]}},
                        {"mainsnak": {"datavalue": {"value": r"\mu"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_MU_REL"}}}]}},
                        {"mainsnak": {"datavalue": {"value": "H"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_H_FIELD"}}}]}},
                    ],
                },
            }
            cand_mag = parse_wikidata_entity_to_law("Q781", mag_ent, quantity_entities=hop_q_entities, codata=hub.codata)
            assert cand_mag is not None
            self.assertEqual(cand_mag.dimensional_self_check, "passed")
            # Newton universal gravitation: {\rm g}, \over, 1-hop G via P8111->P7825, safe m -> m_1, m_2
            grav_ent = {
                "lastrevid": 777,
                "labels": {"en": {"value": "Newton's law of universal gravitation"}},
                "claims": {
                    "P2534": [{"mainsnak": {"datavalue": {"value": r"F_{\rm g} = G {m_1 m_2 \over r^2}"}}}],
                    "P7235": [
                        {"mainsnak": {"datavalue": {"value": r"F_{\rm g}"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_F"}}}]}},
                        {"mainsnak": {"datavalue": {"value": "G"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_G_CONST"}}}]}},
                        {"mainsnak": {"datavalue": {"value": "m"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_m"}}}]}},
                        {"mainsnak": {"datavalue": {"value": "r"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_r"}}}]}},
                    ],
                },
            }
            cand_grav = parse_wikidata_entity_to_law("Q134465", grav_ent, quantity_entities=hop_q_entities, codata=hub.codata)
            assert cand_grav is not None
            self.assertTrue(cand_grav.supported)
            self.assertEqual(cand_grav.dimensional_self_check, "passed")

            # Tsiolkovsky 1-hop P279 exhaust velocity -> velocity
            rocket_ent = {
                "lastrevid": 778,
                "labels": {"en": {"value": "Tsiolkovsky rocket equation"}},
                "claims": {
                    "P2534": [{"mainsnak": {"datavalue": {"value": r"\Delta v = v_{\mathrm e} \ln \frac{m_0}{m_{\mathrm f}}"}}}],
                    "P7235": [
                        {"mainsnak": {"datavalue": {"value": r"\Delta v"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_VEL"}}}]}},
                        {"mainsnak": {"datavalue": {"value": r"v_{\mathrm e}"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_EXH_VEL"}}}]}},
                        {"mainsnak": {"datavalue": {"value": "m_0"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_m"}}}]}},
                        {"mainsnak": {"datavalue": {"value": r"m_{\mathrm f}"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_m"}}}]}},
                    ],
                },
            }
            cand_rocket = parse_wikidata_entity_to_law("Q834199", rocket_ent, quantity_entities=hop_q_entities, codata=hub.codata)
            assert cand_rocket is not None
            self.assertEqual(cand_rocket.dimensional_self_check, "passed")

            # Safe index inheritance MUST NEVER bleed mass 'm' onto mass-flow rate 'm_dot'!
            rate_ent = {
                "lastrevid": 779,
                "labels": {"en": {"value": "Rate guard test"}},
                "claims": {
                    "P2534": [{"mainsnak": {"datavalue": {"value": r"m = \dot{m} t"}}}],
                    "P7235": [
                        {"mainsnak": {"datavalue": {"value": "m"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_m"}}}]}},
                        {"mainsnak": {"datavalue": {"value": "t"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_t"}}}]}},
                    ],
                },
            }
            cand_rate = parse_wikidata_entity_to_law("Q779", rate_ent, quantity_entities=hop_q_entities, codata=hub.codata)
            assert cand_rate is not None
            self.assertEqual(cand_rate.dimensional_self_check, "unverified")

            # Chained equality with verified primary + unverified trailing alternate excludes unverified alternate
            chain_partial = {
                "lastrevid": 780,
                "labels": {"en": {"value": "Fine-structure partial chain"}},
                "claims": {
                    "P2534": [{"mainsnak": {"datavalue": {"value": r"\alpha = \frac{1}{4\pi\varepsilon_0}\frac{e^2}{\hbar c} = \frac{k_e e^2}{\hbar c}"}}}],
                    "P7235": [
                        {"mainsnak": {"datavalue": {"value": r"\alpha"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_DIMLESS_CONST"}}}]}},
                        {"mainsnak": {"datavalue": {"value": "e"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_q"}}}]}},
                        {"mainsnak": {"datavalue": {"value": "c"}}, "qualifiers": {"P9758": [{"datavalue": {"value": {"id": "Q_c"}}}]}},
                    ],
                },
            }
            cand_cp = parse_wikidata_entity_to_law("Q5997", chain_partial, quantity_entities=hop_q_entities, codata=hub.codata)
            assert cand_cp is not None
            self.assertEqual(cand_cp.dimensional_self_check, "passed")
            self.assertEqual(cand_cp.alternate_equations, ())
            self.assertNotIn("k_e", cand_cp.canonical_symbols)
            self.assertFalse(any("remains unverified" in n for n in cand_cp.dimensional_self_check_notes))

        # P0-3: verify_engineering_answer MUST NOT emit VERIFIED when requested governing_law is unverified!
        rep_unv_law = verify_engineering_answer(
            "F = m * a",
            {"F": VariableSpec("N", 10.0), "m": VariableSpec("kg", 2.0), "a": VariableSpec("m/s^2", 5.0)},
            domain="mechanics_structures",
            governing_law="nonexistent_external_law_xyz",
        )
        self.assertEqual(rep_unv_law.checks["governing_law"].status, "unverified")
        self.assertEqual(rep_unv_law.status, "DIMENSIONALLY_CONSISTENT_UNVERIFIED")

    def test_theoria_parser_accepts_algebraic_and_refuses_differential(self) -> None:
        for bad_eq in ("(d vec L)/(dt) = vec tau", "F = d/dt (m * v)"):
            cand_ode = parse_theoria_entry({
                "result_id": "ode_test", "result_name": "ODE", "result_equations": [{"equation": bad_eq}], "domain": "mechanics",
            })
            assert cand_ode is not None
            self.assertFalse(cand_ode.supported, f"Expected refusal for TheorIA '{bad_eq}'")

        # P1-7: Case-sensitive ODE check accepts D_pipe/D_ref and normalizes space juxtaposition 'm c^2' -> 'm * c^2'
        cand_alg = parse_theoria_entry({
            "result_id": "relativistic_rest_energy",
            "result_name": "Mass-Energy Equivalence",
            "result_equations": [{"equation": "E_0 = m c^2"}],
            "domain": "relativity",
        })
        assert cand_alg is not None
        self.assertTrue(cand_alg.supported)
        self.assertEqual(cand_alg.canonical_equation, "E_0 = m * c^2")

        cand_ratio = parse_theoria_entry({
            "result_id": "diameter_ratio",
            "result_name": "Diameter Ratio",
            "result_equations": [{"equation": "r = D_pipe / D_ref"}],
            "domain": "fluids",
        })
        assert cand_ratio is not None
        self.assertTrue(cand_ratio.supported)


class TestCustomPacksCacheOfflineAndSurfaces(unittest.TestCase):
    def test_custom_json_knowledge_pack_registers_units_and_laws_and_validates(self) -> None:
        # P1-9: Reject non-positive/NaN si_scale and unencrypted http:// URLs!
        with self.assertRaises(ValueError):
            load_knowledge_pack({"units": [{"symbol": "bad0", "dims": [0, 1, 0, 0, 0, 0, 0], "si_scale": 0.0}]}, register=False)
        with self.assertRaises(ValueError):
            load_knowledge_pack({"units": [{"symbol": "badneg", "dims": [0, 1, 0, 0, 0, 0, 0], "si_scale": -2.0}]}, register=False)
        with self.assertRaises(ValueError):
            load_knowledge_pack({"units": [{"symbol": "badnan", "dims": [0, 1, 0, 0, 0, 0, 0], "si_scale": float("nan")}]}, register=False)
        with self.assertRaises(ValueError):
            load_knowledge_pack("http://insecure.example.org/pack.json", register=False)

        pack = {
            "schema_version": "1.0",
            "pack_name": "test_aerospace_pack",
            "source_url": "https://example.org/aero-pack.json",
            "units": [
                {"symbol": "lbf_sec", "dims": [1, 1, -1, 0, 0, 0, 0], "si_scale": 4.4482216152605, "name": "pound-force second"}
            ],
            "laws": [
                {
                    "law_id": "test_pack_lift_eq",
                    "name": "Aerodynamic Lift Equation",
                    "domain": "fluid_systems",
                    "canonical_equation": "L_lift = (1/2) * rho * v^2 * C_L * S_wing",
                    "canonical_symbols": {"L_lift": "lift force", "rho": "air density", "v": "airspeed", "C_L": "lift coefficient", "S_wing": "wing area"},
                    "positive_symbols": ["rho", "S_wing"],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "aero.json"
            p.write_text(json.dumps(pack), encoding="utf-8")
            meta = load_knowledge_pack(p, register=True)
            self.assertEqual(meta["units_loaded"], 1)
            self.assertEqual(meta["laws_loaded"], 1)
            self.assertAlmostEqual(convert_value(1.0, "lbf_sec", "N*s"), 4.4482216152605, places=9)
            if HAS_SYMPY:
                ok = verify_governing_law("2 * L_lift = rho * v^2 * C_L * S_wing", "test_pack_lift_eq")
                self.assertEqual(ok.status, "passed")
                self.assertEqual(ok.law_source, "custom_pack:test_aerospace_pack")
        GOVERNING_LAWS.pop("test_pack_lift_eq", None)

    def test_sha256_cache_tamper_detection_and_offline_mode_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sc = SourceCache(Path(tmp))
            path = sc.put_json("demo", "item1", {"val": 42})
            self.assertEqual(sc.get_json("demo", "item1")["payload"]["val"], 42)  # type: ignore[index]
            self.assertIn("item1", sc.list_namespace("demo"))
            # Tamper payload on disk without updating payload_sha256 -> BOTH get_json AND list_namespace MUST reject!
            raw = json.loads(path.read_text(encoding="utf-8"))
            raw["payload"]["val"] = 999
            path.write_text(json.dumps(raw), encoding="utf-8")
            self.assertIsNone(sc.get_json("demo", "item1"))
            self.assertNotIn("item1", sc.list_namespace("demo"))

        old = os.environ.get("ORTHOG_PHYSGUARD_OFFLINE")
        os.environ["ORTHOG_PHYSGUARD_OFFLINE"] = "1"
        try:
            with self.assertRaises(OfflineModeError):
                fetch_url_bytes("https://example.org/should-not-connect")
            # P1-7: TheorIA must propagate OfflineModeError instead of swallowing it!
            with tempfile.TemporaryDirectory() as tmp2:
                hub_off = KnowledgeHub(Path(tmp2))
                with self.assertRaises(OfflineModeError):
                    hub_off.theoria.lookup("angular_momentum", allow_online=True)
                # P0-1: Offline lookup_unit_or_constant MUST resolve bundled CODATA constants cleanly even with allow_online=True!
                res_sb = hub_off.lookup_unit_or_constant("sigma_SB", allow_online=True)
                self.assertTrue(res_sb["found"])
                self.assertEqual(res_sb["constant"]["name"], "Stefan-Boltzmann constant")
                res_c = hub_off.lookup_unit_or_constant("c", allow_online=True)
                self.assertTrue(res_c["found"])
                self.assertEqual(res_c["constant"]["value"], 299792458.0)
                # MCP default allow_online=True under ORTHOG_PHYSGUARD_OFFLINE=1 MUST NOT crash!
                r_mcp_off = handle_mcp_message({
                    "jsonrpc": "2.0", "id": 199, "method": "tools/call",
                    "params": {"name": "lookup_unit_or_constant", "arguments": {"query": "sigma_SB"}},
                })
                assert r_mcp_off is not None
                self.assertFalse(r_mcp_off["result"]["isError"])
                self.assertTrue(r_mcp_off["result"]["structuredContent"]["found"])
        finally:
            if old is None:
                os.environ.pop("ORTHOG_PHYSGUARD_OFFLINE", None)
            else:
                os.environ["ORTHOG_PHYSGUARD_OFFLINE"] = old

    def test_mcp_rest_and_cli_lookup_surfaces_offline(self) -> None:
        # 1. MCP lookup_unit_or_constant (BIPM SI prefix + CODATA offline)
        r_mcp = handle_mcp_message({
            "jsonrpc": "2.0", "id": 101, "method": "tools/call",
            "params": {"name": "lookup_unit_or_constant", "arguments": {"query": "sigma_SB", "allow_online": False}},
        })
        assert r_mcp is not None
        sc = r_mcp["result"]["structuredContent"]
        self.assertTrue(sc["found"])
        self.assertEqual(sc["constant"]["name"], "Stefan-Boltzmann constant")

        # 2. MCP lookup_governing_law (curated core offline)
        r_law = handle_mcp_message({
            "jsonrpc": "2.0", "id": 102, "method": "tools/call",
            "params": {"name": "lookup_governing_law", "arguments": {"query": "bernoulli_steady", "allow_online": False}},
        })
        assert r_law is not None
        self.assertTrue(r_law["result"]["structuredContent"]["found"])
        self.assertEqual(r_law["result"]["structuredContent"]["law"]["source"], "curated_core")

        # 3. REST API /v1/sources & /v1/lookup/unit & /v1/lookup/law
        code_s, _, body_s = dispatch_api_request("GET", "/v1/sources")
        self.assertEqual(code_s, 200)
        s_data = json.loads(body_s.decode("utf-8"))
        self.assertGreaterEqual(s_data["external_sources"]["nist_codata_2022"]["constants_count"], 350)

        code_u, _, body_u = dispatch_api_request("GET", "/v1/lookup/unit?q=nm&online=false")
        self.assertEqual(code_u, 200)
        self.assertTrue(json.loads(body_u.decode("utf-8"))["found"])

        code_l, _, body_l = dispatch_api_request("GET", "/v1/lookup/law?q=kinetic_energy&online=false")
        self.assertEqual(code_l, 200)
        self.assertTrue(json.loads(body_l.decode("utf-8"))["found"])

        # 4. CLI lookup-unit & lookup-law (offline)
        buf1 = io.StringIO()
        with contextlib.redirect_stdout(buf1):
            rc1 = cli_main(["lookup-unit", "MeV", "--format", "json"])
        self.assertEqual(rc1, 0)
        self.assertTrue(json.loads(buf1.getvalue())["found"])

        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            rc2 = cli_main(["lookup-law", "newton_second_law", "--format", "json"])
        self.assertEqual(rc2, 0)
        self.assertTrue(json.loads(buf2.getvalue())["found"])


if __name__ == "__main__":
    unittest.main()
