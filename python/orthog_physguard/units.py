# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Exact Rational 7D SI Dimensions and Physical Unit Conversion Engine.

Basis order: [M, L, T, Theta, I, N, J] = [kg, m, s, K, A, mol, cd].

Uses exact ``fractions.Fraction`` exponents so empirical correlations with
fractional powers (e.g., Dittus-Boelter ``Re^0.8 * Pr^0.4``, ``sqrt(x)``,
``x^(1/3)``) preserve exact dimensional arithmetic with zero floating-point
rounding error. Also distinguishes affine temperatures (``degC``, ``degF``)
from absolute temperature (``K``) and temperature intervals (``dK``, ``dC``,
``dF``) to catch common thermodynamics/HVAC-R unit mistakes.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Callable, Dict, List, Optional, Tuple, Union

SI_BASIS_NAMES: Tuple[str, ...] = ("M", "L", "T", "Theta", "I", "N", "J")

ExpInput = Union[int, Fraction, str, float]


def _to_fraction(val: ExpInput) -> Fraction:
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val, 1)
    if isinstance(val, str):
        return Fraction(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Exponent must be finite, got {val}")
        return Fraction(val).limit_denominator(10000)
    raise TypeError(f"Unsupported exponent type: {type(val).__name__}")


@dataclass(frozen=True)
class RationalDimVec:
    """Exact rational exponent vector in the 7D orthogonal SI basis."""

    exp: Tuple[Fraction, Fraction, Fraction, Fraction, Fraction, Fraction, Fraction] = (
        Fraction(0), Fraction(0), Fraction(0), Fraction(0),
        Fraction(0), Fraction(0), Fraction(0),
    )

    def __post_init__(self) -> None:
        if len(self.exp) != 7:
            raise ValueError(f"RationalDimVec requires 7 exponents, got {len(self.exp)}")
        conv = tuple(_to_fraction(v) for v in self.exp)
        object.__setattr__(self, "exp", conv)

    @classmethod
    def from_ints(cls, *vals: int) -> "RationalDimVec":
        if len(vals) != 7:
            raise ValueError(f"Expected 7 exponents, got {len(vals)}")
        return cls(tuple(Fraction(v, 1) for v in vals))  # type: ignore[arg-type]

    @classmethod
    def dimensionless(cls) -> "RationalDimVec":
        return cls()

    def __add__(self, other: "RationalDimVec") -> "RationalDimVec":
        return RationalDimVec(tuple(a + b for a, b in zip(self.exp, other.exp)))  # type: ignore[arg-type]

    def __sub__(self, other: "RationalDimVec") -> "RationalDimVec":
        return RationalDimVec(tuple(a - b for a, b in zip(self.exp, other.exp)))  # type: ignore[arg-type]

    def scale(self, power: ExpInput) -> "RationalDimVec":
        p = _to_fraction(power)
        return RationalDimVec(tuple(a * p for a in self.exp))  # type: ignore[arg-type]

    def is_dimensionless(self) -> bool:
        return all(v == 0 for v in self.exp)

    def __str__(self) -> str:
        parts = []
        for name, val in zip(SI_BASIS_NAMES, self.exp):
            if val == 0:
                continue
            if val == 1:
                parts.append(name)
            elif val.denominator == 1:
                parts.append(f"{name}^{val.numerator}")
            else:
                parts.append(f"{name}^({val.numerator}/{val.denominator})")
        return "[" + (" ".join(parts) if parts else "1") + "]"


@dataclass(frozen=True)
class UnitSpec:
    """Physical unit defined by its exact 7D SI dimension and SI scale factor.

    For linear units: ``value_SI = value_in_unit * si_scale``.
    For affine temperature units (``degC``, ``degF``):
      ``value_K = (value_in_unit + affine_pre_offset) * si_scale + affine_post_offset``.
    For gauge pressure units (``psig``, ``barg``, ``kPag``, ``Pag``, ``MPag``):
      ``value_Pa_abs = value_in_unit * si_scale + p_atm_pa``.
    """

    symbol: str
    dims: RationalDimVec
    si_scale: float = 1.0
    is_affine_temp: bool = False
    affine_pre_offset: float = 0.0
    affine_post_offset: float = 0.0
    is_gauge_pressure: bool = False

    def to_si(self, value: float, *, p_atm_pa: float = 101325.0) -> float:
        if self.is_affine_temp:
            return (value + self.affine_pre_offset) * self.si_scale + self.affine_post_offset
        if self.is_gauge_pressure:
            return value * self.si_scale + p_atm_pa
        return value * self.si_scale

    def from_si(self, value_si: float, *, p_atm_pa: float = 101325.0) -> float:
        if self.is_affine_temp:
            return (value_si - self.affine_post_offset) / self.si_scale - self.affine_pre_offset
        if self.is_gauge_pressure:
            return (value_si - p_atm_pa) / self.si_scale
        return value_si / self.si_scale


def _u(sym: str, dims: Tuple[int, int, int, int, int, int, int], scale: float = 1.0,
       affine: bool = False, pre: float = 0.0, post: float = 0.0,
       gauge: bool = False) -> UnitSpec:
    return UnitSpec(sym, RationalDimVec.from_ints(*dims), scale, affine, pre, post, gauge)


# Atomic physical unit registry (exact SI / NIST conversion factors)
ATOMIC_UNITS: Dict[str, UnitSpec] = {
    # Dimensionless
    "1":             _u("1",             (0, 0, 0, 0, 0, 0, 0), 1.0),
    "dimensionless": _u("dimensionless", (0, 0, 0, 0, 0, 0, 0), 1.0),
    "dimless":       _u("dimless",       (0, 0, 0, 0, 0, 0, 0), 1.0),
    "rad":           _u("rad",           (0, 0, 0, 0, 0, 0, 0), 1.0),
    "%":             _u("%",             (0, 0, 0, 0, 0, 0, 0), 0.01),
    "percent":       _u("percent",       (0, 0, 0, 0, 0, 0, 0), 0.01),
    "ppm":           _u("ppm",           (0, 0, 0, 0, 0, 0, 0), 1e-6),
    "ppb":           _u("ppb",           (0, 0, 0, 0, 0, 0, 0), 1e-9),
    # Mass [M]
    "kg":            _u("kg",            (1, 0, 0, 0, 0, 0, 0), 1.0),
    "g":             _u("g",             (1, 0, 0, 0, 0, 0, 0), 1e-3),
    "lbm":           _u("lbm",           (1, 0, 0, 0, 0, 0, 0), 0.45359237),
    # Length [L]
    "m":             _u("m",             (0, 1, 0, 0, 0, 0, 0), 1.0),
    "cm":            _u("cm",            (0, 1, 0, 0, 0, 0, 0), 1e-2),
    "mm":            _u("mm",            (0, 1, 0, 0, 0, 0, 0), 1e-3),
    "km":            _u("km",            (0, 1, 0, 0, 0, 0, 0), 1e3),
    "ft":            _u("ft",            (0, 1, 0, 0, 0, 0, 0), 0.3048),
    "in":            _u("in",            (0, 1, 0, 0, 0, 0, 0), 0.0254),
    # Volume [L^3]
    "L":             _u("L",             (0, 3, 0, 0, 0, 0, 0), 1e-3),
    "gal":           _u("gal",           (0, 3, 0, 0, 0, 0, 0), 3.785411784e-3),
    # Time [T]
    "s":             _u("s",             (0, 0, 1, 0, 0, 0, 0), 1.0),
    "ms":            _u("ms",            (0, 0, 1, 0, 0, 0, 0), 1e-3),
    "min":           _u("min",           (0, 0, 1, 0, 0, 0, 0), 60.0),
    "h":             _u("h",             (0, 0, 1, 0, 0, 0, 0), 3600.0),
    "hr":            _u("hr",            (0, 0, 1, 0, 0, 0, 0), 3600.0),
    # Temperature [Theta] — absolute, interval, and affine
    "K":             _u("K",             (0, 0, 0, 1, 0, 0, 0), 1.0),
    "R":             _u("R",             (0, 0, 0, 1, 0, 0, 0), 5.0 / 9.0),
    "dK":            _u("dK",            (0, 0, 0, 1, 0, 0, 0), 1.0),
    "dC":            _u("dC",            (0, 0, 0, 1, 0, 0, 0), 1.0),
    "dF":            _u("dF",            (0, 0, 0, 1, 0, 0, 0), 5.0 / 9.0),
    "degC":          _u("degC",          (0, 0, 0, 1, 0, 0, 0), 1.0, True, 0.0, 273.15),
    "degF":          _u("degF",          (0, 0, 0, 1, 0, 0, 0), 5.0 / 9.0, True, -32.0, 273.15),
    # Electric current, amount, luminosity
    "A":             _u("A",             (0, 0, 0, 0, 1, 0, 0), 1.0),
    "mA":            _u("mA",            (0, 0, 0, 0, 1, 0, 0), 1e-3),
    "uA":            _u("uA",            (0, 0, 0, 0, 1, 0, 0), 1e-6),
    "kA":            _u("kA",            (0, 0, 0, 0, 1, 0, 0), 1e3),
    "mol":           _u("mol",           (0, 0, 0, 0, 0, 1, 0), 1.0),
    "kmol":          _u("kmol",          (0, 0, 0, 0, 0, 1, 0), 1e3),
    "cd":            _u("cd",            (0, 0, 0, 0, 0, 0, 1), 1.0),
    # Derived SI & HVAC-R / Engineering units
    "Hz":            _u("Hz",            (0, 0, -1, 0, 0, 0, 0), 1.0),
    "kHz":           _u("kHz",           (0, 0, -1, 0, 0, 0, 0), 1e3),
    "MHz":           _u("MHz",           (0, 0, -1, 0, 0, 0, 0), 1e6),
    "GHz":           _u("GHz",           (0, 0, -1, 0, 0, 0, 0), 1e9),
    "rpm":           _u("rpm",           (0, 0, -1, 0, 0, 0, 0), 1.0 / 60.0),
    "F":             _u("F",             (-1, -2, 4, 0, 2, 0, 0), 1.0),
    "farad":         _u("farad",         (-1, -2, 4, 0, 2, 0, 0), 1.0),
    "mF":            _u("mF",            (-1, -2, 4, 0, 2, 0, 0), 1e-3),
    "uF":            _u("uF",            (-1, -2, 4, 0, 2, 0, 0), 1e-6),
    "nF":            _u("nF",            (-1, -2, 4, 0, 2, 0, 0), 1e-9),
    "pF":            _u("pF",            (-1, -2, 4, 0, 2, 0, 0), 1e-12),
    "H":             _u("H",             (1, 2, -2, 0, -2, 0, 0), 1.0),
    "mH":            _u("mH",            (1, 2, -2, 0, -2, 0, 0), 1e-3),
    "uH":            _u("uH",            (1, 2, -2, 0, -2, 0, 0), 1e-6),
    "C":             _u("C",             (0, 0, 1, 0, 1, 0, 0), 1.0),
    "coulomb":       _u("coulomb",       (0, 0, 1, 0, 1, 0, 0), 1.0),
    "tesla":         _u("tesla",         (1, 0, -2, 0, -1, 0, 0), 1.0),
    "Wb":            _u("Wb",            (1, 2, -2, 0, -1, 0, 0), 1.0),
    "siemens":       _u("siemens",       (-1, -2, 3, 0, 2, 0, 0), 1.0),
    "N":             _u("N",             (1, 1, -2, 0, 0, 0, 0), 1.0),
    "kN":            _u("kN",            (1, 1, -2, 0, 0, 0, 0), 1e3),
    "MN":            _u("MN",            (1, 1, -2, 0, 0, 0, 0), 1e6),
    "lbf":           _u("lbf",           (1, 1, -2, 0, 0, 0, 0), 4.4482216152605),
    "Pa":            _u("Pa",            (1, -1, -2, 0, 0, 0, 0), 1.0),
    "Paa":           _u("Paa",           (1, -1, -2, 0, 0, 0, 0), 1.0),
    "Pag":           _u("Pag",           (1, -1, -2, 0, 0, 0, 0), 1.0, gauge=True),
    "kPa":           _u("kPa",           (1, -1, -2, 0, 0, 0, 0), 1e3),
    "kPaa":          _u("kPaa",          (1, -1, -2, 0, 0, 0, 0), 1e3),
    "kPag":          _u("kPag",          (1, -1, -2, 0, 0, 0, 0), 1e3, gauge=True),
    "MPa":           _u("MPa",           (1, -1, -2, 0, 0, 0, 0), 1e6),
    "MPag":          _u("MPag",          (1, -1, -2, 0, 0, 0, 0), 1e6, gauge=True),
    "GPa":           _u("GPa",           (1, -1, -2, 0, 0, 0, 0), 1e9),
    "cP":            _u("cP",            (1, -1, -1, 0, 0, 0, 0), 1e-3),
    "bar":           _u("bar",           (1, -1, -2, 0, 0, 0, 0), 1e5),
    "bara":          _u("bara",          (1, -1, -2, 0, 0, 0, 0), 1e5),
    "barg":          _u("barg",          (1, -1, -2, 0, 0, 0, 0), 1e5, gauge=True),
    "atm":           _u("atm",           (1, -1, -2, 0, 0, 0, 0), 101325.0),
    "psi":           _u("psi",           (1, -1, -2, 0, 0, 0, 0), 6894.757293168),
    "psia":          _u("psia",          (1, -1, -2, 0, 0, 0, 0), 6894.757293168),
    "psig":          _u("psig",          (1, -1, -2, 0, 0, 0, 0), 6894.757293168, gauge=True),
    "inWC":          _u("inWC",          (1, -1, -2, 0, 0, 0, 0), 249.08891),
    "inH2O":         _u("inH2O",         (1, -1, -2, 0, 0, 0, 0), 249.08891),
    "mmH2O":         _u("mmH2O",         (1, -1, -2, 0, 0, 0, 0), 9.80665),
    "J":             _u("J",             (1, 2, -2, 0, 0, 0, 0), 1.0),
    "kJ":            _u("kJ",            (1, 2, -2, 0, 0, 0, 0), 1e3),
    "MJ":            _u("MJ",            (1, 2, -2, 0, 0, 0, 0), 1e6),
    "BTU":           _u("BTU",           (1, 2, -2, 0, 0, 0, 0), 1055.05585262),
    "Btu":           _u("Btu",           (1, 2, -2, 0, 0, 0, 0), 1055.05585262),
    "Wh":            _u("Wh",            (1, 2, -2, 0, 0, 0, 0), 3600.0),
    "kWh":           _u("kWh",           (1, 2, -2, 0, 0, 0, 0), 3.6e6),
    "W":             _u("W",             (1, 2, -3, 0, 0, 0, 0), 1.0),
    "mW":            _u("mW",            (1, 2, -3, 0, 0, 0, 0), 1e-3),
    "uW":            _u("uW",            (1, 2, -3, 0, 0, 0, 0), 1e-6),
    "kW":            _u("kW",            (1, 2, -3, 0, 0, 0, 0), 1e3),
    "MW":            _u("MW",            (1, 2, -3, 0, 0, 0, 0), 1e6),
    "hp":            _u("hp",            (1, 2, -3, 0, 0, 0, 0), 745.69987158227),
    "ton_ref":       _u("ton_ref",       (1, 2, -3, 0, 0, 0, 0), 3516.8528420667),
    "RT":            _u("RT",            (1, 2, -3, 0, 0, 0, 0), 3516.8528420667),
    "BTUh":          _u("BTUh",          (1, 2, -3, 0, 0, 0, 0), 1055.05585262 / 3600.0),
    "MBH":           _u("MBH",           (1, 2, -3, 0, 0, 0, 0), 1000.0 * 1055.05585262 / 3600.0),
    "VA":            _u("VA",            (1, 2, -3, 0, 0, 0, 0), 1.0),
    "kVA":           _u("kVA",           (1, 2, -3, 0, 0, 0, 0), 1e3),
    "MVA":           _u("MVA",           (1, 2, -3, 0, 0, 0, 0), 1e6),
    "V":             _u("V",             (1, 2, -3, 0, -1, 0, 0), 1.0),
    "mV":            _u("mV",            (1, 2, -3, 0, -1, 0, 0), 1e-3),
    "kV":            _u("kV",            (1, 2, -3, 0, -1, 0, 0), 1e3),
    "Ohm":           _u("Ohm",           (1, 2, -3, 0, -2, 0, 0), 1.0),
    "mOhm":          _u("mOhm",          (1, 2, -3, 0, -2, 0, 0), 1e-3),
    "kOhm":          _u("kOhm",          (1, 2, -3, 0, -2, 0, 0), 1e3),
    "MOhm":          _u("MOhm",          (1, 2, -3, 0, -2, 0, 0), 1e6),
    "gpm":           _u("gpm",           (0, 3, -1, 0, 0, 0, 0), 3.785411784e-3 / 60.0),
    "CFM":           _u("CFM",           (0, 3, -1, 0, 0, 0, 0), (0.3048 ** 3) / 60.0),
    "cfm":           _u("cfm",           (0, 3, -1, 0, 0, 0, 0), (0.3048 ** 3) / 60.0),
    "SCFM":          _u("SCFM",          (0, 3, -1, 0, 0, 0, 0), (0.3048 ** 3) / 60.0),
    "scfm":          _u("scfm",          (0, 3, -1, 0, 0, 0, 0), (0.3048 ** 3) / 60.0),
    # Additional coherent SI derived & standard metrology units (BIPM / NIST SP 811 / IAU / CODATA 2022)
    "S":             _u("S",             (-1, -2, 3, 0, 2, 0, 0), 1.0),
    "T":             _u("T",             (1, 0, -2, 0, -1, 0, 0), 1.0),
    "lm":            _u("lm",            (0, 0, 0, 0, 0, 0, 1), 1.0),
    "lx":            _u("lx",            (0, -2, 0, 0, 0, 0, 1), 1.0),
    "Bq":            _u("Bq",            (0, 0, -1, 0, 0, 0, 0), 1.0),
    "Gy":            _u("Gy",            (0, 2, -2, 0, 0, 0, 0), 1.0),
    "Sv":            _u("Sv",            (0, 2, -2, 0, 0, 0, 0), 1.0),
    "kat":           _u("kat",           (0, 0, -1, 0, 0, 1, 0), 1.0),
    "sr":            _u("sr",            (0, 0, 0, 0, 0, 0, 0), 1.0),
    "deg":           _u("deg",           (0, 0, 0, 0, 0, 0, 0), math.pi / 180.0),
    "arcmin":        _u("arcmin",        (0, 0, 0, 0, 0, 0, 0), math.pi / 10800.0),
    "arcsec":        _u("arcsec",        (0, 0, 0, 0, 0, 0, 0), math.pi / 648000.0),
    "rev":           _u("rev",           (0, 0, 0, 0, 0, 0, 0), 2.0 * math.pi),
    "eV":            _u("eV",            (1, 2, -2, 0, 0, 0, 0), 1.602176634e-19),
    "cal":           _u("cal",           (1, 2, -2, 0, 0, 0, 0), 4.184),
    "kcal":          _u("kcal",          (1, 2, -2, 0, 0, 0, 0), 4184.0),
    "erg":           _u("erg",           (1, 2, -2, 0, 0, 0, 0), 1e-7),
    "dyn":           _u("dyn",           (1, 1, -2, 0, 0, 0, 0), 1e-5),
    "P":             _u("P",             (1, -1, -1, 0, 0, 0, 0), 0.1),
    "St":            _u("St",            (0, 2, -1, 0, 0, 0, 0), 1e-4),
    "cSt":           _u("cSt",           (0, 2, -1, 0, 0, 0, 0), 1e-6),
    "Torr":          _u("Torr",          (1, -1, -2, 0, 0, 0, 0), 101325.0 / 760.0),
    "mmHg":          _u("mmHg",          (1, -1, -2, 0, 0, 0, 0), 133.322387415),
    "inHg":          _u("inHg",          (1, -1, -2, 0, 0, 0, 0), 3386.388640341),
    "day":           _u("day",           (0, 0, 1, 0, 0, 0, 0), 86400.0),
    "d":             _u("d",             (0, 0, 1, 0, 0, 0, 0), 86400.0),
    "wk":            _u("wk",            (0, 0, 1, 0, 0, 0, 0), 604800.0),
    "yr":            _u("yr",            (0, 0, 1, 0, 0, 0, 0), 31557600.0),
    "yd":            _u("yd",            (0, 1, 0, 0, 0, 0, 0), 0.9144),
    "mi":            _u("mi",            (0, 1, 0, 0, 0, 0, 0), 1609.344),
    "nmi":           _u("nmi",           (0, 1, 0, 0, 0, 0, 0), 1852.0),
    "Angstrom":      _u("Angstrom",      (0, 1, 0, 0, 0, 0, 0), 1e-10),
    "AU":            _u("AU",            (0, 1, 0, 0, 0, 0, 0), 149597870700.0),
    "ly":            _u("ly",            (0, 1, 0, 0, 0, 0, 0), 9460730472580800.0),
    "pc":            _u("pc",            (0, 1, 0, 0, 0, 0, 0), 149597870700.0 * 648000.0 / math.pi),
    "oz":            _u("oz",            (1, 0, 0, 0, 0, 0, 0), 0.45359237 / 16.0),
    "slug":          _u("slug",          (1, 0, 0, 0, 0, 0, 0), 4.4482216152605 / 0.3048),
    "ton_us":        _u("ton_us",        (1, 0, 0, 0, 0, 0, 0), 2000.0 * 0.45359237),
    "tonne":         _u("tonne",         (1, 0, 0, 0, 0, 0, 0), 1000.0),
    "u":             _u("u",             (1, 0, 0, 0, 0, 0, 0), 1.66053906892e-27),
    "Da":            _u("Da",            (1, 0, 0, 0, 0, 0, 0), 1.66053906892e-27),
    "amu":           _u("amu",           (1, 0, 0, 0, 0, 0, 0), 1.66053906892e-27),
    "kip":           _u("kip",           (1, 1, -2, 0, 0, 0, 0), 1000.0 * 4.4482216152605),
    "ksi":           _u("ksi",           (1, -1, -2, 0, 0, 0, 0), 1000.0 * 6894.757293168),
    "Gauss":         _u("Gauss",         (1, 0, -2, 0, -1, 0, 0), 1e-4),
    "Oe":            _u("Oe",            (0, -1, 0, 0, 1, 0, 0), 1000.0 / (4.0 * math.pi)),
    "Mx":            _u("Mx",            (1, 2, -2, 0, -1, 0, 0), 1e-8),
    "bbl":           _u("bbl",           (0, 3, 0, 0, 0, 0, 0), 42.0 * 3.785411784e-3),
    "cuft":          _u("cuft",          (0, 3, 0, 0, 0, 0, 0), 0.3048 ** 3),
    "ha":            _u("ha",            (0, 2, 0, 0, 0, 0, 0), 1e4),
    "acre":          _u("acre",          (0, 2, 0, 0, 0, 0, 0), 4046.8564224),
    "mph":           _u("mph",           (0, 1, -1, 0, 0, 0, 0), 1609.344 / 3600.0),
    "knot":          _u("knot",          (0, 1, -1, 0, 0, 0, 0), 1852.0 / 3600.0),
    "kt":            _u("kt",            (0, 1, -1, 0, 0, 0, 0), 1852.0 / 3600.0),
    "fpm":           _u("fpm",           (0, 1, -1, 0, 0, 0, 0), 0.3048 / 60.0),
    "kBTU":          _u("kBTU",          (1, 2, -2, 0, 0, 0, 0), 1e3 * 1055.05585262),
    "kBtu":          _u("kBtu",          (1, 2, -2, 0, 0, 0, 0), 1e3 * 1055.05585262),
    "MMBTU":         _u("MMBTU",         (1, 2, -2, 0, 0, 0, 0), 1e6 * 1055.05585262),
    "MMBtu":         _u("MMBtu",         (1, 2, -2, 0, 0, 0, 0), 1e6 * 1055.05585262),
    "therm":         _u("therm",         (1, 2, -2, 0, 0, 0, 0), 1e5 * 1055.05585262),
    "var":           _u("var",           (1, 2, -3, 0, 0, 0, 0), 1.0),
    "kvar":          _u("kvar",          (1, 2, -3, 0, 0, 0, 0), 1e3),
    "Mvar":          _u("Mvar",          (1, 2, -3, 0, 0, 0, 0), 1e6),
}

# Complete BIPM 2022 SI Decimal Prefixes (Resolution 3, 27th CGPM)
SI_PREFIXES: Dict[str, float] = {
    "Q":  1e30,
    "R":  1e27,
    "Y":  1e24,
    "Z":  1e21,
    "E":  1e18,
    "P":  1e15,
    "T":  1e12,
    "G":  1e9,
    "M":  1e6,
    "k":  1e3,
    "h":  1e2,
    "da": 1e1,
    "d":  1e-1,
    "c":  1e-2,
    "m":  1e-3,
    "u":  1e-6,
    "n":  1e-9,
    "p":  1e-12,
    "f":  1e-15,
    "a":  1e-18,
    "z":  1e-21,
    "y":  1e-24,
    "r":  1e-27,
    "q":  1e-30,
}

# Prefix order: longest prefix ('da') checked before single-character prefixes
_SI_PREFIX_KEYS: Tuple[str, ...] = tuple(sorted(SI_PREFIXES.keys(), key=len, reverse=True))

# Metric-prefixable root units (exact SI coherent base/derived + standard metric-scaled units).
# Note: exact ATOMIC_UNITS entries (e.g. 'C'=coulomb, 'F'=farad, 'dC', 'dF', 'dK', 'min', 'cd')
# always take strict precedence BEFORE prefix algebra runs.
PREFIXABLE_SI_ROOTS: Dict[str, UnitSpec] = {
    "g":     ATOMIC_UNITS["g"],
    "m":     ATOMIC_UNITS["m"],
    "s":     ATOMIC_UNITS["s"],
    "A":     ATOMIC_UNITS["A"],
    "K":     ATOMIC_UNITS["K"],
    "mol":   ATOMIC_UNITS["mol"],
    "cd":    ATOMIC_UNITS["cd"],
    "Hz":    ATOMIC_UNITS["Hz"],
    "N":     ATOMIC_UNITS["N"],
    "Pa":    ATOMIC_UNITS["Pa"],
    "J":     ATOMIC_UNITS["J"],
    "W":     ATOMIC_UNITS["W"],
    "C":     ATOMIC_UNITS["coulomb"],
    "V":     ATOMIC_UNITS["V"],
    "F":     ATOMIC_UNITS["farad"],
    "Ohm":   ATOMIC_UNITS["Ohm"],
    "S":     ATOMIC_UNITS["S"],
    "Wb":    ATOMIC_UNITS["Wb"],
    "T":     ATOMIC_UNITS["T"],
    "H":     ATOMIC_UNITS["H"],
    "lm":    ATOMIC_UNITS["lm"],
    "lx":    ATOMIC_UNITS["lx"],
    "Bq":    ATOMIC_UNITS["Bq"],
    "Gy":    ATOMIC_UNITS["Gy"],
    "Sv":    ATOMIC_UNITS["Sv"],
    "kat":   ATOMIC_UNITS["kat"],
    "rad":   ATOMIC_UNITS["rad"],
    "sr":    ATOMIC_UNITS["sr"],
    "L":     ATOMIC_UNITS["L"],
    "bar":   ATOMIC_UNITS["bar"],
    "eV":    ATOMIC_UNITS["eV"],
    "Wh":    ATOMIC_UNITS["Wh"],
    "VA":    ATOMIC_UNITS["VA"],
    "var":   ATOMIC_UNITS["var"],
    "cal":   ATOMIC_UNITS["cal"],
    "P":     ATOMIC_UNITS["P"],
    "St":    ATOMIC_UNITS["St"],
    "dyn":   ATOMIC_UNITS["dyn"],
    "erg":   ATOMIC_UNITS["erg"],
    "Da":    ATOMIC_UNITS["Da"],
}


@dataclass(frozen=True)
class UnitResolution:
    """Structured unit resolution result carrying authoritative source provenance."""

    unit_spec: UnitSpec
    source: str  # "atomic_core" | "bipm_si_prefix" | "dynamic_registry" | "ucum" | "qudt" | "custom_pack" | "compound_algebra"
    source_id: str = ""
    source_url: str = ""
    name: str = ""
    ucum_code: str = ""
    quantity_kinds: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, object]:
        return {
            "symbol": self.unit_spec.symbol,
            "dims": str(self.unit_spec.dims),
            "dims_exponents": [str(x) for x in self.unit_spec.dims.exp],
            "si_scale": self.unit_spec.si_scale,
            "is_affine_temp": self.unit_spec.is_affine_temp,
            "is_gauge_pressure": self.unit_spec.is_gauge_pressure,
            "source": self.source,
            "source_id": self.source_id,
            "source_url": self.source_url,
            "name": self.name,
            "ucum_code": self.ucum_code,
            "quantity_kinds": list(self.quantity_kinds),
        }


# Runtime-registered dynamic units (from custom packs or synced external sources)
DYNAMIC_UNITS: Dict[str, UnitResolution] = {}

# Pluggable external unit resolvers: fn(symbol, allow_online) -> Optional[UnitResolution]
UnitResolverFn = Callable[[str, bool], Optional[UnitResolution]]
_UNIT_RESOLVERS: List[UnitResolverFn] = []


def register_unit(
    symbol: str,
    spec: UnitSpec,
    *,
    source: str = "dynamic_registry",
    source_id: str = "",
    source_url: str = "",
    name: str = "",
    ucum_code: str = "",
    quantity_kinds: Tuple[str, ...] = (),
) -> None:
    """Register a custom or externally resolved atomic unit into the runtime registry."""
    key = symbol.strip()
    if not key:
        raise ValueError("Unit symbol must be non-empty.")
    DYNAMIC_UNITS[key] = UnitResolution(
        unit_spec=spec,
        source=source,
        source_id=source_id,
        source_url=source_url,
        name=name,
        ucum_code=ucum_code,
        quantity_kinds=quantity_kinds,
    )


def register_unit_resolver(resolver: UnitResolverFn) -> None:
    """Register a pluggable external unit resolver (e.g. UCUM v2.3, QUDT, custom packs)."""
    if resolver not in _UNIT_RESOLVERS:
        _UNIT_RESOLVERS.append(resolver)


def _resolve_si_prefixed_unit(name: str) -> Optional[UnitResolution]:
    """Resolve an exact BIPM 2022 SI prefixed unit (e.g. 'um', 'nm', 'GW', 'hPa', 'MeV', 'uC')."""
    for pfx in _SI_PREFIX_KEYS:
        if len(name) > len(pfx) and name.startswith(pfx):
            root_name = name[len(pfx) :]
            root_spec = PREFIXABLE_SI_ROOTS.get(root_name)
            if root_spec is not None:
                scale = SI_PREFIXES[pfx] * root_spec.si_scale
                return UnitResolution(
                    unit_spec=UnitSpec(
                        symbol=name,
                        dims=root_spec.dims,
                        si_scale=scale,
                        is_affine_temp=False,
                        is_gauge_pressure=False,
                    ),
                    source="bipm_si_prefix",
                    source_id=f"{pfx}+{root_name}",
                    source_url="https://www.bipm.org/en/publications/si-brochure",
                    name=f"{pfx}{root_name} (BIPM SI prefix {SI_PREFIXES[pfx]:g} * {root_name})",
                )
    return None


class _CompoundUnitSemanticError(ValueError):
    """Raised when an affine temperature or gauge pressure unit appears inside a compound unit."""


def _resolve_local_atomic_unit(name: str) -> Optional[UnitResolution]:
    """Resolve a single atomic unit token through Core -> Dynamic -> BIPM SI Prefixes (no external resolvers)."""
    if name in ATOMIC_UNITS:
        return UnitResolution(unit_spec=ATOMIC_UNITS[name], source="atomic_core", source_id=name)
    if name in DYNAMIC_UNITS:
        return DYNAMIC_UNITS[name]
    return _resolve_si_prefixed_unit(name)


def _hasCompoundUnitOperators(unit_text: str) -> bool:
    """Return True if normalized unit text contains compound algebra operators."""
    return any(ch in unit_text for ch in "*/^()")


def _resolve_atomic_unit(
    name: str,
    *,
    allow_external_lookup: bool = False,
) -> Optional[UnitResolution]:
    """Resolve a single atomic unit token through Core -> Dynamic -> BIPM SI Prefixes -> External Resolvers."""
    local = _resolve_local_atomic_unit(name)
    if local is not None:
        return local
    for resolver in _UNIT_RESOLVERS:
        res = resolver(name, allow_external_lookup)
        if res is not None:
            return res
    return None


def _normalize_unit_text(unit_str: str) -> str:
    cleaned = (
        unit_str.strip()
        .replace("°C", "degC")
        .replace("°F", "degF")
        .replace("°R", "R")
        .replace("°K", "K")
        .replace("ΔK", "dK")
        .replace("ΔC", "dC")
        .replace("ΔF", "dF")
        .replace("·", "*")
        .replace("×", "*")
        .replace("−", "-")
        .replace("Ω", "Ohm")
        .replace("Ω", "Ohm")
        .replace("μ", "u")
        .replace("µ", "u")
        .replace("Å", "Angstrom")
        .replace("°", "deg")
        .replace("**", "^")
    )
    return cleaned


def resolve_unit(unit_str: str, *, allow_external_lookup: bool = False) -> UnitResolution:
    """Resolve any atomic, SI-prefixed, compound, or external (UCUM/QUDT) unit with provenance.

    Precedence: exact local atomic (Core -> Dynamic -> BIPM SI prefix) -> local compound algebra
    over atomic tokens -> whole-expression external resolvers (UCUM/QUDT). This prevents external
    whole-expression grammars (e.g. UCUM parsing 'ft/min' as femto-tonne/min) from overriding
    standard core engineering units in compound expressions.
    """
    raw = unit_str.strip()
    if not raw:
        raise ValueError("Empty unit string")
    cleaned = _normalize_unit_text(raw)
    local = _resolve_local_atomic_unit(cleaned)
    if local is not None:
        return local
    if not _hasCompoundUnitOperators(cleaned):
        for candidate in (cleaned, raw):
            for resolver in _UNIT_RESOLVERS:
                ext = resolver(candidate, allow_external_lookup)
                if ext is not None:
                    return ext
    if "[" not in raw and "]" not in raw:
        try:
            spec = parse_unit(
                raw,
                allow_external_lookup=allow_external_lookup,
                _allowWholeExprExternal=False,
            )
            return UnitResolution(unit_spec=spec, source="compound_algebra", source_id=raw)
        except _CompoundUnitSemanticError:
            raise
        except ValueError:
            pass
    # Whole-expression external fallback (supports UCUM bracketed/dot forms like '[Btu_IT]/h', 'mm[Hg]', 'kg.m/s2')
    for resolver in _UNIT_RESOLVERS:
        ext = resolver(raw, allow_external_lookup)
        if ext is not None:
            return ext
    spec = parse_unit(raw, allow_external_lookup=allow_external_lookup)
    return UnitResolution(unit_spec=spec, source="compound_algebra", source_id=raw)


def parse_unit(
    unit_str: str,
    *,
    allow_external_lookup: bool = False,
    _allowWholeExprExternal: bool = True,
) -> UnitSpec:
    """Parse an atomic, SI-prefixed, compound, or external physical unit expression
    (e.g. ``'W/(m^2*K)'``, ``'kJ/(kg*K)'``, ``'nm'``, ``'MeV'``, ``'BTU/h'``, ``'degC'``).

    Raises ``ValueError`` explicitly on any unknown unit symbol or invalid syntax.
    """
    raw = unit_str.strip()
    if not raw:
        raise ValueError("Empty unit string")
    cleaned = _normalize_unit_text(raw)

    local = _resolve_local_atomic_unit(cleaned)
    if local is not None:
        return local.unit_spec

    if not _hasCompoundUnitOperators(cleaned):
        if _allowWholeExprExternal:
            for candidate in (cleaned, raw):
                for resolver in _UNIT_RESOLVERS:
                    ext = resolver(candidate, allow_external_lookup)
                    if ext is not None:
                        return ext.unit_spec

    # If the string uses UCUM brackets (e.g. '[Btu_IT]/h', 'mm[Hg]') or external syntax,
    # try registered whole-expression external resolvers before local tokenizer.
    if _allowWholeExprExternal and ("[" in raw or "]" in raw):
        for resolver in _UNIT_RESOLVERS:
            ext = resolver(raw, allow_external_lookup)
            if ext is not None:
                return ext.unit_spec

    # Tokenize unit expression: identifiers (with % or _), numbers, *, /, ^, (, )
    tokens = []
    i = 0
    n = len(cleaned)
    while i < n:
        ch = cleaned[i]
        if ch.isspace():
            i += 1
        elif ch in "*/^()":
            tokens.append((ch, ch))
            i += 1
        elif ch == "-" or ch == "+":
            tokens.append(("SIGN", ch))
            i += 1
        elif ch.isdigit() or (ch == "." and i + 1 < n and cleaned[i + 1].isdigit()):
            start = i
            while i < n and (cleaned[i].isdigit() or cleaned[i] == "."):
                i += 1
            if i < n and cleaned[i] in "eE":
                j = i + 1
                if j < n and cleaned[j] in "+-":
                    j += 1
                if j < n and cleaned[j].isdigit():
                    while j < n and cleaned[j].isdigit():
                        j += 1
                    i = j
            tokens.append(("NUM", cleaned[start:i]))
        elif ch.isalpha() or ch in "%_":
            start = i
            while i < n and (cleaned[i].isalnum() or cleaned[i] in "%_"):
                i += 1
            tokens.append(("ID", cleaned[start:i]))
        else:
            # Give external resolvers (e.g. UCUM dot/bracket expressions) a chance before failing
            if _allowWholeExprExternal:
                for resolver in _UNIT_RESOLVERS:
                    ext = resolver(raw, allow_external_lookup)
                    if ext is not None:
                        return ext.unit_spec
            raise ValueError(f"Unsupported character '{ch}' in unit string '{unit_str}'")

    pos = [0]

    def peek() -> Optional[Tuple[str, str]]:
        return tokens[pos[0]] if pos[0] < len(tokens) else None

    def parse_mul() -> Tuple[RationalDimVec, float]:
        dims, scale = parse_pow()
        while True:
            tk = peek()
            if tk is not None and tk[0] in ("*", "/"):
                op = tk[0]
                pos[0] += 1
                rd, rs = parse_pow()
                if op == "*":
                    dims = dims + rd
                    scale *= rs
                else:
                    dims = dims - rd
                    scale /= rs
            else:
                break
        return dims, scale

    def parse_pow() -> Tuple[RationalDimVec, float]:
        dims, scale = parse_atom()
        tk = peek()
        if tk is not None and tk[0] == "^":
            pos[0] += 1
            exp_val = parse_exponent()
            dims = dims.scale(exp_val)
            scale = scale ** float(exp_val)
        return dims, scale

    def parse_exponent() -> Fraction:
        tk = peek()
        if tk is None:
            raise ValueError(f"Expected exponent after '^' in unit '{unit_str}'")
        if tk[0] == "(":
            pos[0] += 1
            num = parse_signed_num()
            if peek() is not None and peek()[0] == "/":  # type: ignore[index]
                pos[0] += 1
                den = parse_signed_num()
                if den == 0:
                    raise ValueError(f"Zero denominator in unit exponent '{unit_str}'")
                val = num / den
            else:
                val = num
            if peek() is None or peek()[0] != ")":  # type: ignore[index]
                raise ValueError(f"Unmatched '(' in unit exponent '{unit_str}'")
            pos[0] += 1
            return val
        return parse_signed_num()

    def parse_signed_num() -> Fraction:
        sign = 1
        tk = peek()
        if tk is not None and tk[0] == "SIGN":
            sign = -1 if tk[1] == "-" else 1
            pos[0] += 1
            tk = peek()
        if tk is None or tk[0] != "NUM":
            raise ValueError(f"Expected numeric exponent in unit '{unit_str}'")
        pos[0] += 1
        return Fraction(sign) * Fraction(tk[1])

    def parse_atom() -> Tuple[RationalDimVec, float]:
        tk = peek()
        if tk is None:
            raise ValueError(f"Unexpected end of unit string '{unit_str}'")
        if tk[0] == "(":
            pos[0] += 1
            dims, scale = parse_mul()
            if peek() is None or peek()[0] != ")":  # type: ignore[index]
                raise ValueError(f"Unmatched '(' in unit '{unit_str}'")
            pos[0] += 1
            return dims, scale
        if tk[0] == "NUM":
            pos[0] += 1
            val = float(tk[1])
            if val <= 0:
                raise ValueError(f"Unit scale factor must be positive in '{unit_str}'")
            return RationalDimVec.dimensionless(), val
        if tk[0] == "ID":
            pos[0] += 1
            name = tk[1]
            resolved = _resolve_atomic_unit(name, allow_external_lookup=allow_external_lookup)
            if resolved is None:
                raise ValueError(f"Unknown unit symbol '{name}' in '{unit_str}'")
            spec = resolved.unit_spec
            if spec.is_affine_temp:
                raise _CompoundUnitSemanticError(
                    f"Affine temperature unit '{name}' cannot appear inside compound unit '{unit_str}'; "
                    f"use 'K' or temperature-interval unit 'dC'/'dF'/'dK' instead."
                )
            if spec.is_gauge_pressure:
                raise _CompoundUnitSemanticError(
                    f"Gauge pressure unit '{name}' cannot appear inside compound unit '{unit_str}'; "
                    f"use absolute pressure ('Pa', 'kPa', 'bar', 'psia') instead."
                )
            return spec.dims, spec.si_scale
        raise ValueError(f"Unexpected token '{tk[1]}' in unit '{unit_str}'")

    try:
        dims, scale = parse_mul()
        if pos[0] != len(tokens):
            raise ValueError(f"Unexpected trailing token '{tokens[pos[0]][1]}' in unit '{unit_str}'")
    except _CompoundUnitSemanticError:
        raise
    except ValueError:
        if _allowWholeExprExternal:
            for resolver in _UNIT_RESOLVERS:
                ext = resolver(raw, allow_external_lookup)
                if ext is not None:
                    return ext.unit_spec
        raise
    return UnitSpec(symbol=raw, dims=dims, si_scale=scale, is_affine_temp=False)


def format_dim_human(dims: RationalDimVec) -> str:
    """Return a readable SI engineering unit string alongside exact 7D SI basis."""
    exact_map: Dict[Tuple[Fraction, ...], str] = {
        (Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)): "dimensionless",
        (Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)): "kg",
        (Fraction(0), Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)): "m",
        (Fraction(0), Fraction(2), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)): "m^2",
        (Fraction(0), Fraction(3), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)): "m^3",
        (Fraction(0), Fraction(0), Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0)): "s",
        (Fraction(0), Fraction(0), Fraction(0), Fraction(1), Fraction(0), Fraction(0), Fraction(0)): "K",
        (Fraction(0), Fraction(1), Fraction(-1), Fraction(0), Fraction(0), Fraction(0), Fraction(0)): "m/s",
        (Fraction(0), Fraction(1), Fraction(-2), Fraction(0), Fraction(0), Fraction(0), Fraction(0)): "m/s^2",
        (Fraction(1), Fraction(-3), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)): "kg/m^3",
        (Fraction(1), Fraction(0), Fraction(-1), Fraction(0), Fraction(0), Fraction(0), Fraction(0)): "kg/s",
        (Fraction(0), Fraction(3), Fraction(-1), Fraction(0), Fraction(0), Fraction(0), Fraction(0)): "m^3/s",
        (Fraction(1), Fraction(1), Fraction(-2), Fraction(0), Fraction(0), Fraction(0), Fraction(0)): "N",
        (Fraction(1), Fraction(-1), Fraction(-2), Fraction(0), Fraction(0), Fraction(0), Fraction(0)): "Pa",
        (Fraction(1), Fraction(2), Fraction(-2), Fraction(0), Fraction(0), Fraction(0), Fraction(0)): "J",
        (Fraction(1), Fraction(2), Fraction(-3), Fraction(0), Fraction(0), Fraction(0), Fraction(0)): "W",
        (Fraction(1), Fraction(0), Fraction(-3), Fraction(0), Fraction(0), Fraction(0), Fraction(0)): "W/m^2",
        (Fraction(1), Fraction(0), Fraction(-3), Fraction(-1), Fraction(0), Fraction(0), Fraction(0)): "W/(m^2*K)",
        (Fraction(1), Fraction(1), Fraction(-3), Fraction(-1), Fraction(0), Fraction(0), Fraction(0)): "W/(m*K)",
        (Fraction(1), Fraction(0), Fraction(-3), Fraction(-4), Fraction(0), Fraction(0), Fraction(0)): "W/(m^2*K^4)",
        (Fraction(0), Fraction(2), Fraction(-2), Fraction(0), Fraction(0), Fraction(0), Fraction(0)): "J/kg",
        (Fraction(0), Fraction(2), Fraction(-2), Fraction(-1), Fraction(0), Fraction(0), Fraction(0)): "J/(kg*K)",
        (Fraction(1), Fraction(-1), Fraction(-1), Fraction(0), Fraction(0), Fraction(0), Fraction(0)): "Pa*s",
        (Fraction(0), Fraction(2), Fraction(-1), Fraction(0), Fraction(0), Fraction(0), Fraction(0)): "m^2/s",
    }
    label = exact_map.get(dims.exp)
    if label is not None:
        return f"{label} {dims}"
    return str(dims)


def convert_value(
    value: float,
    from_unit: str,
    to_unit: str,
    *,
    p_atm_pa: float = 101325.0,
    allow_external_lookup: bool = False,
) -> float:
    """Convert numeric ``value`` from ``from_unit`` to ``to_unit`` via exact SI basis."""
    src = parse_unit(from_unit, allow_external_lookup=allow_external_lookup)
    dst = parse_unit(to_unit, allow_external_lookup=allow_external_lookup)
    if src.dims != dst.dims:
        raise ValueError(
            f"Incompatible units for conversion: '{from_unit}' {src.dims} vs '{to_unit}' {dst.dims}"
        )
    return dst.from_si(src.to_si(value, p_atm_pa=p_atm_pa), p_atm_pa=p_atm_pa)
