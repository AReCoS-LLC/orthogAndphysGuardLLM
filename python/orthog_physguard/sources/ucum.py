# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""UCUM v2.3 (Unified Code for Units of Measure) Pure-Stdlib XML & Algebraic Resolver.

Source of truth:
    Regenstrief Institute / UCUM Organization ``ucum-essence.xml``:
    ``https://raw.githubusercontent.com/ucum-org/ucum/main/ucum-essence.xml``

Design invariants:
  - Does NOT redistribute Regenstrief's XML inside the package; syncs directly into
    the user's local SHA-256 cache on demand or via ``orthog-physguard sync-sources``.
  - Parses all 24 official prefixes, 7 base units, and ~313 derived units using Python
    stdlib ``xml.etree.ElementTree`` (zero third-party dependencies).
  - Recursively compiles EVERY linear UCUM unit expression (including ``[Btu_IT]``,
    ``mm[Hg]``, ``cal_th/(g.K)``, ``kg.m/s2``, ``[lb_av]/[in_i]2``, ``erg``, ``dyn``,
    ``P``, ``St``, ``eV``, ``AU``, ``pc``, ``[ly]``) down to exact 7D SI
    ``[M, L, T, Theta, I, N, J]`` + exact SI conversion scale.
  - Preserves ``mol`` as the exact 7th SI base dimension ``[N]`` (rather than collapsing
    to dimensionless count) for full BIPM 2019 SI compatibility.
  - Translates affine temperature units (``Cel``, ``[degF]``, ``[degRe]``) accurately
    and explicitly refuses non-linear logarithmic units (``dB``, ``Np``, ``[pH]``) instead
    of faking linear scale factors.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import re
from typing import Dict, List, Optional, Set, Tuple
import xml.etree.ElementTree as ET

from ..units import RationalDimVec, UnitResolution, UnitSpec
from .cache import SourceCache, fetch_url_bytes, sha256_bytes

UCUM_ESSENCE_URL: str = "https://raw.githubusercontent.com/ucum-org/ucum/main/ucum-essence.xml"
_UCUM_NS = {"u": "http://unitsofmeasure.org/ucum-essence"}

# Exact mapping of UCUM base units into Orthog-PhysGuard 7D SI basis [M, L, T, Theta, I, N, J]
_UCUM_BASE_TO_SI: Dict[str, Tuple[Tuple[int, int, int, int, int, int, int], float]] = {
    "m":   ((0, 1, 0, 0, 0, 0, 0), 1.0),
    "s":   ((0, 0, 1, 0, 0, 0, 0), 1.0),
    "g":   ((1, 0, 0, 0, 0, 0, 0), 1e-3),  # 1 g = 1e-3 kg
    "rad": ((0, 0, 0, 0, 0, 0, 0), 1.0),
    "K":   ((0, 0, 0, 1, 0, 0, 0), 1.0),
    "C":   ((0, 0, 1, 0, 1, 0, 0), 1.0),   # 1 C = 1 A*s
    "cd":  ((0, 0, 0, 0, 0, 0, 1), 1.0),
    # Preserve SI 7th orthogonal dimension [N] for mole (and metric-prefixed mmol/kmol/kat)
    "mol": ((0, 0, 0, 0, 0, 1, 0), 1.0),
}

# Known exact affine UCUM special units
_UCUM_AFFINE_SPECIAL: Dict[str, UnitSpec] = {
    "Cel": UnitSpec(
        "Cel", RationalDimVec.from_ints(0, 0, 0, 1, 0, 0, 0), 1.0,
        is_affine_temp=True, affine_pre_offset=0.0, affine_post_offset=273.15,
    ),
    "[degF]": UnitSpec(
        "[degF]", RationalDimVec.from_ints(0, 0, 0, 1, 0, 0, 0), 5.0 / 9.0,
        is_affine_temp=True, affine_pre_offset=-32.0, affine_post_offset=273.15,
    ),
    "[degRe]": UnitSpec(
        "[degRe]", RationalDimVec.from_ints(0, 0, 0, 1, 0, 0, 0), 5.0 / 4.0,
        is_affine_temp=True, affine_pre_offset=0.0, affine_post_offset=273.15,
    ),
}


@dataclass(frozen=True)
class UcumUnitRecord:
    """Compiled UCUM unit entry."""

    code: str
    name: str
    is_metric: bool
    is_special: bool
    non_linear: bool
    dims_exponents: Tuple[str, ...]
    si_scale: float
    is_affine_temp: bool = False
    affine_pre_offset: float = 0.0
    affine_post_offset: float = 0.0
    property_kind: str = ""

    def to_unit_spec(self) -> UnitSpec:
        if self.non_linear:
            raise ValueError(
                f"UCUM unit '{self.code}' ({self.name}) is a non-linear/logarithmic special unit "
                f"and cannot be converted by a linear SI scale factor."
            )
        return UnitSpec(
            symbol=self.code,
            dims=RationalDimVec(tuple(self.dims_exponents)),  # type: ignore[arg-type]
            si_scale=self.si_scale,
            is_affine_temp=self.is_affine_temp,
            affine_pre_offset=self.affine_pre_offset,
            affine_post_offset=self.affine_post_offset,
        )

    def to_dict(self) -> Dict[str, object]:
        return {
            "code": self.code,
            "name": self.name,
            "is_metric": self.is_metric,
            "is_special": self.is_special,
            "non_linear": self.non_linear,
            "dims_exponents": list(self.dims_exponents),
            "si_scale": self.si_scale,
            "is_affine_temp": self.is_affine_temp,
            "affine_pre_offset": self.affine_pre_offset,
            "affine_post_offset": self.affine_post_offset,
            "property_kind": self.property_kind,
        }


def _strip_ucum_annotations(expr: str) -> str:
    """Strip UCUM curly-brace annotations like ``{counts}`` -> ``1`` (dimensionless)."""
    out = re.sub(r"\{[^}]*\}", "", expr.strip())
    return out if out else "1"


def parse_ucum_essence_xml(xml_bytes: bytes) -> Tuple[str, Dict[str, float], Dict[str, UcumUnitRecord]]:
    """Parse official ``ucum-essence.xml`` and compile every linear unit down to exact 7D SI."""
    root = ET.fromstring(xml_bytes)
    version = root.attrib.get("version", "unknown")

    prefixes: Dict[str, float] = {}
    for p_el in root.findall("u:prefix", _UCUM_NS):
        code = p_el.attrib.get("Code", "").strip()
        val_el = p_el.find("u:value", _UCUM_NS)
        if code and val_el is not None and "value" in val_el.attrib:
            prefixes[code] = float(val_el.attrib["value"])
    # Ensure ASCII 'u' prefix maps identically to micro (1e-6) alongside Unicode 'μ'
    if "u" not in prefixes:
        prefixes["u"] = 1e-6

    prefix_keys = tuple(sorted(prefixes.keys(), key=len, reverse=True))

    # Raw definitions: code -> (name, is_metric, is_special, value_unit_expr, value_factor, property_kind)
    raw_defs: Dict[str, Tuple[str, bool, bool, str, float, str]] = {}
    for b_el in root.findall("u:base-unit", _UCUM_NS):
        code = b_el.attrib.get("Code", "").strip()
        name = (b_el.findtext("u:name", default=code, namespaces=_UCUM_NS) or code).strip()
        prop = (b_el.findtext("u:property", default="", namespaces=_UCUM_NS) or "").strip()
        raw_defs[code] = (name, True, False, code, 1.0, prop)

    for u_el in root.findall("u:unit", _UCUM_NS):
        code = u_el.attrib.get("Code", "").strip()
        if not code:
            continue
        is_metric = u_el.attrib.get("isMetric", "no").lower() == "yes"
        is_special = u_el.attrib.get("isSpecial", "no").lower() == "yes"
        is_arbitrary = u_el.attrib.get("isArbitrary", "no").lower() == "yes"
        name = (u_el.findtext("u:name", default=code, namespaces=_UCUM_NS) or code).strip()
        prop = (u_el.findtext("u:property", default="", namespaces=_UCUM_NS) or "").strip()
        val_el = u_el.find("u:value", _UCUM_NS)
        val_unit = "1"
        val_num = 1.0
        if val_el is not None:
            val_unit = val_el.attrib.get("Unit", "1").strip()
            try:
                val_num = float(val_el.attrib.get("value", "1"))
            except ValueError:
                val_num = 1.0
        # Arbitrary UCUM units (UCUM §25: [IU], [arb'U], [USP'U], etc.) are incommensurable and non-convertible
        raw_defs[code] = (name, is_metric, is_special or is_arbitrary, val_unit, val_num, prop)

    compiled: Dict[str, UcumUnitRecord] = {}
    visiting: Set[str] = set()

    def eval_ucum_atom(atom: str) -> Tuple[RationalDimVec, float]:
        if atom == "1":
            return RationalDimVec.dimensionless(), 1.0
        if atom == "10*":
            return RationalDimVec.dimensionless(), 10.0
        if atom == "10^":
            return RationalDimVec.dimensionless(), 10.0
        # Direct base SI override (including 'mol' -> [N])
        if atom in _UCUM_BASE_TO_SI:
            d_tup, sc = _UCUM_BASE_TO_SI[atom]
            return RationalDimVec.from_ints(*d_tup), sc
        if atom in compiled:
            rec = compiled[atom]
            if rec.non_linear:
                raise ValueError(f"Non-linear UCUM unit '{atom}' cannot compose linearly.")
            return RationalDimVec(tuple(rec.dims_exponents)), rec.si_scale  # type: ignore[arg-type]
        if atom in raw_defs:
            rec = compile_code(atom)
            if rec.non_linear:
                raise ValueError(f"Non-linear UCUM unit '{atom}' cannot compose linearly.")
            return RationalDimVec(tuple(rec.dims_exponents)), rec.si_scale  # type: ignore[arg-type]
        # Metric prefix + metric unit decomposition
        for pfx in prefix_keys:
            if len(atom) > len(pfx) and atom.startswith(pfx):
                root_code = atom[len(pfx) :]
                if root_code in raw_defs and raw_defs[root_code][1]:
                    rd, rs = eval_ucum_atom(root_code)
                    return rd, prefixes[pfx] * rs
        # Numeric literal (e.g. '10', '100', '1000', '2')
        if re.fullmatch(r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", atom):
            return RationalDimVec.dimensionless(), float(atom)
        raise ValueError(f"Unknown UCUM atom '{atom}'")

    def eval_ucum_expr(expr_raw: str) -> Tuple[RationalDimVec, float]:
        expr = _strip_ucum_annotations(expr_raw)
        if expr == "1":
            return RationalDimVec.dimensionless(), 1.0
        # Tokenize UCUM grammar: '.', '/', '(', ')', and unit atoms (including '[...]', '10*', '10^', trailing integer exponent!)
        tokens: List[Tuple[str, str]] = []
        i = 0
        n = len(expr)
        while i < n:
            ch = expr[i]
            if ch.isspace():
                i += 1
            elif ch in "./()":
                tokens.append((ch, ch))
                i += 1
                if ch == ")":
                    m_pe = re.match(r"([+-]?\d+)", expr[i:])
                    if m_pe:
                        tokens.append(("EXP", m_pe.group(1)))
                        i += m_pe.end()
            else:
                # Special 10*<exp> or 10^<exp> token
                m10 = re.match(r"10[\*^]([+-]?\d+)", expr[i:])
                if m10:
                    tokens.append(("POW10", m10.group(1)))
                    i += m10.end()
                    continue
                # Read unit symbol atom up to '.', '/', '(', ')'
                start = i
                in_bracket = False
                while i < n:
                    c = expr[i]
                    if c == "[":
                        in_bracket = True
                    elif c == "]":
                        in_bracket = False
                    elif not in_bracket and c in "./() ":
                        break
                    i += 1
                chunk = expr[start:i]
                # Separate optional trailing integer exponent (e.g. 's-2', 'm2', '[in_i]3', 'cm-1')
                m_exp = re.fullmatch(r"(.+?)([+-]?\d+)", chunk)
                if m_exp and not re.fullmatch(r"\d+", chunk):
                    sym_part, exp_part = m_exp.group(1), m_exp.group(2)
                    # Guard against unit codes that end in digits themselves (e.g. 'H2O', 'log10', '10*')
                    if chunk in raw_defs or chunk in _UCUM_BASE_TO_SI:
                        tokens.append(("ATOM", chunk))
                    else:
                        tokens.append(("ATOM", sym_part))
                        tokens.append(("EXP", exp_part))
                else:
                    tokens.append(("ATOM", chunk))

        pos = [0]

        def peek() -> Optional[Tuple[str, str]]:
            return tokens[pos[0]] if pos[0] < len(tokens) else None

        def parse_term() -> Tuple[RationalDimVec, float]:
            # Leading '/' means reciprocal '1 / ...' in UCUM (e.g. '/s', '/min')
            if peek() is not None and peek()[0] == "/":  # type: ignore[index]
                pos[0] += 1
                rd, rs = parse_factor()
                dims, scale = rd.scale(-1), 1.0 / rs
            else:
                dims, scale = parse_factor()
            while True:
                tk = peek()
                if tk is not None and tk[0] in (".", "/"):
                    op = tk[0]
                    pos[0] += 1
                    rd, rs = parse_factor()
                    if op == ".":
                        dims = dims + rd
                        scale *= rs
                    else:
                        dims = dims - rd
                        scale /= rs
                else:
                    break
            return dims, scale

        def parse_factor() -> Tuple[RationalDimVec, float]:
            tk = peek()
            if tk is None:
                raise ValueError(f"Unexpected end of UCUM expression '{expr_raw}'")
            if tk[0] == "(":
                pos[0] += 1
                dims, scale = parse_term()
                if peek() is None or peek()[0] != ")":  # type: ignore[index]
                    raise ValueError(f"Unmatched '(' in UCUM expression '{expr_raw}'")
                pos[0] += 1
                if peek() is not None and peek()[0] == "EXP":  # type: ignore[index]
                    e = int(peek()[1])  # type: ignore[index]
                    pos[0] += 1
                    dims = dims.scale(e)
                    scale = scale ** e
                return dims, scale
            if tk[0] == "POW10":
                pos[0] += 1
                return RationalDimVec.dimensionless(), 10.0 ** int(tk[1])
            if tk[0] == "ATOM":
                pos[0] += 1
                dims, scale = eval_ucum_atom(tk[1])
                if peek() is not None and peek()[0] == "EXP":  # type: ignore[index]
                    e = int(peek()[1])  # type: ignore[index]
                    pos[0] += 1
                    dims = dims.scale(e)
                    scale = scale ** e
                return dims, scale
            raise ValueError(f"Unexpected UCUM token '{tk}' in '{expr_raw}'")

        d_out, s_out = parse_term()
        if pos[0] != len(tokens):
            raise ValueError(f"Unexpected trailing UCUM token '{tokens[pos[0]]}' in '{expr_raw}'")
        return d_out, s_out

    def compile_code(code: str) -> UcumUnitRecord:
        if code in compiled:
            return compiled[code]
        if code in visiting:
            raise ValueError(f"Cyclic UCUM definition for '{code}'")
        name, is_metric, is_special, val_unit, val_num, prop = raw_defs[code]

        if code in _UCUM_BASE_TO_SI:
            d_tup, sc = _UCUM_BASE_TO_SI[code]
            rec = UcumUnitRecord(
                code=code, name=name, is_metric=is_metric, is_special=False, non_linear=False,
                dims_exponents=tuple(str(x) for x in d_tup), si_scale=sc, property_kind=prop,
            )
            compiled[code] = rec
            return rec

        if code in _UCUM_AFFINE_SPECIAL:
            sp = _UCUM_AFFINE_SPECIAL[code]
            rec = UcumUnitRecord(
                code=code, name=name, is_metric=is_metric, is_special=True, non_linear=False,
                dims_exponents=tuple(str(x) for x in sp.dims.exp), si_scale=sp.si_scale,
                is_affine_temp=sp.is_affine_temp,
                affine_pre_offset=sp.affine_pre_offset,
                affine_post_offset=sp.affine_post_offset,
                property_kind=prop,
            )
            compiled[code] = rec
            return rec

        if is_special:
            # Non-linear special UCUM units (dB, Np, B, [pH], etc.) are explicitly refused for linear conversion!
            rec = UcumUnitRecord(
                code=code, name=name, is_metric=is_metric, is_special=True, non_linear=True,
                dims_exponents=("0", "0", "0", "0", "0", "0", "0"), si_scale=1.0, property_kind=prop,
            )
            compiled[code] = rec
            return rec

        visiting.add(code)
        try:
            # Special UCUM '10*' / '10^' base definitions
            if code in ("10*", "10^"):
                rec = UcumUnitRecord(
                    code=code, name=name, is_metric=False, is_special=False, non_linear=False,
                    dims_exponents=("0", "0", "0", "0", "0", "0", "0"), si_scale=10.0, property_kind=prop,
                )
            else:
                dims, base_scale = eval_ucum_expr(val_unit)
                rec = UcumUnitRecord(
                    code=code, name=name, is_metric=is_metric, is_special=False, non_linear=False,
                    dims_exponents=tuple(str(x) for x in dims.exp), si_scale=val_num * base_scale,
                    property_kind=prop,
                )
            compiled[code] = rec
            return rec
        except ValueError:
            # Arbitrary/non-linear UCUM definitions that cannot reduce linearly to 7D SI
            rec = UcumUnitRecord(
                code=code, name=name, is_metric=is_metric, is_special=True, non_linear=True,
                dims_exponents=("0", "0", "0", "0", "0", "0", "0"), si_scale=1.0, property_kind=prop,
            )
            compiled[code] = rec
            return rec
        finally:
            visiting.discard(code)

    for code in list(raw_defs.keys()):
        compile_code(code)

    return version, prefixes, compiled


class UcumRegistry:
    """Cached + live-syncable UCUM v2.3 resolver for Orthog-PhysGuard."""

    def __init__(self, cache: Optional[SourceCache] = None) -> None:
        self._cache = cache or SourceCache()
        self._version: str = ""
        self._prefixes: Dict[str, float] = {}
        self._units: Dict[str, UcumUnitRecord] = {}
        self._by_name_lower: Dict[str, UcumUnitRecord] = {}
        self._loaded = False

    def _load_payload(self, payload: Dict[str, object]) -> None:
        self._version = str(payload.get("version", ""))
        self._prefixes = {str(k): float(v) for k, v in (payload.get("prefixes") or {}).items()}  # type: ignore[union-attr]
        self._units.clear()
        self._by_name_lower.clear()
        for rec_d in (payload.get("units") or []):  # type: ignore[union-attr]
            rec = UcumUnitRecord(
                code=str(rec_d["code"]),
                name=str(rec_d.get("name", "")),
                is_metric=bool(rec_d.get("is_metric", False)),
                is_special=bool(rec_d.get("is_special", False)),
                non_linear=bool(rec_d.get("non_linear", False)),
                dims_exponents=tuple(str(x) for x in rec_d.get("dims_exponents", ["0"] * 7)),
                si_scale=float(rec_d.get("si_scale", 1.0)),
                is_affine_temp=bool(rec_d.get("is_affine_temp", False)),
                affine_pre_offset=float(rec_d.get("affine_pre_offset", 0.0)),
                affine_post_offset=float(rec_d.get("affine_post_offset", 0.0)),
                property_kind=str(rec_d.get("property_kind", "")),
            )
            self._units[rec.code] = rec
            if rec.name:
                self._by_name_lower[rec.name.lower()] = rec
        self._loaded = True

    def ensure_loaded(self, *, allow_online: bool = False) -> bool:
        if self._loaded:
            return True
        cached = self._cache.get_json("ucum", "ucum_essence_compiled")
        if cached and isinstance(cached.get("payload"), dict):
            self._load_payload(cached["payload"])
            return True
        if allow_online:
            self.sync()
            return self._loaded
        return False

    def sync(self, *, timeout: float = 15.0) -> Dict[str, object]:
        """Download official ``ucum-essence.xml``, compile to 7D SI, and cache with SHA-256."""
        raw, _ = fetch_url_bytes(UCUM_ESSENCE_URL, timeout=timeout)
        digest = sha256_bytes(raw)
        version, prefixes, compiled = parse_ucum_essence_xml(raw)
        payload = {
            "version": version,
            "prefixes": prefixes,
            "units": [r.to_dict() for r in compiled.values()],
        }
        self._cache.put_json(
            "ucum",
            "ucum_essence_compiled",
            payload,
            source_url=UCUM_ESSENCE_URL,
            source_version=f"UCUM-{version}",
            raw_sha256=digest,
        )
        self._load_payload(payload)
        linear_count = sum(1 for r in compiled.values() if not r.non_linear)
        return {
            "source": "ucum",
            "version": version,
            "url": UCUM_ESSENCE_URL,
            "total_units": len(compiled),
            "linear_si_units": linear_count,
            "prefixes": len(prefixes),
            "raw_sha256": digest,
        }

    def _resolve_atom(self, atom: str) -> Optional[UcumUnitRecord]:
        if atom in self._units:
            return self._units[atom]
        pfx_keys = sorted(self._prefixes.keys(), key=len, reverse=True)
        for pfx in pfx_keys:
            if len(atom) > len(pfx) and atom.startswith(pfx):
                root = atom[len(pfx) :]
                rec = self._units.get(root)
                if rec is not None and rec.is_metric and not rec.is_affine_temp:
                    return UcumUnitRecord(
                        code=atom,
                        name=f"{pfx}{rec.name}",
                        is_metric=True,
                        is_special=rec.is_special,
                        non_linear=rec.non_linear,
                        dims_exponents=rec.dims_exponents,
                        si_scale=self._prefixes[pfx] * rec.si_scale,
                        property_kind=rec.property_kind,
                    )
        return None

    def resolve(self, unit_str: str, *, allow_online: bool = False) -> Optional[UnitResolution]:
        """Resolve an atomic or compositional UCUM unit string (e.g. ``'[Btu_IT]/h'``, ``'mm[Hg]'``, ``'cal_th/(g.K)'``)."""
        if not self.ensure_loaded(allow_online=allow_online):
            return None
        raw = unit_str.strip()
        if not raw:
            return None

        # 1. Direct exact UCUM code or prefixed atomic code
        direct = self._resolve_atom(raw)
        if direct is not None:
            spec = direct.to_unit_spec()
            return UnitResolution(
                unit_spec=spec,
                source="ucum",
                source_id=direct.code,
                source_url=UCUM_ESSENCE_URL,
                name=direct.name,
                ucum_code=direct.code,
                quantity_kinds=(direct.property_kind,) if direct.property_kind else (),
            )

        # 2. English unit name lookup (e.g. 'angstrom', 'poise', 'stokes', 'furlong', 'barn', 'bel')
        by_name = self._by_name_lower.get(raw.lower())
        if by_name is not None:
            spec = by_name.to_unit_spec()  # raises explicit ValueError on non-linear/arbitrary units!
            return UnitResolution(
                unit_spec=spec,
                source="ucum",
                source_id=by_name.code,
                source_url=UCUM_ESSENCE_URL,
                name=by_name.name,
                ucum_code=by_name.code,
                quantity_kinds=(by_name.property_kind,) if by_name.property_kind else (),
            )

        # 3. Compositional UCUM expression ('.', '/', '(', ')', '[', ']', '*', integer exponents like '(m/s)2', '10*3/uL')
        if any(ch in raw for ch in (".", "/", "(", ")", "[", "]", "*")):
            try:
                dims, scale = self._eval_compositional(raw)
                spec = UnitSpec(symbol=raw, dims=dims, si_scale=scale)
                return UnitResolution(
                    unit_spec=spec,
                    source="ucum",
                    source_id=raw,
                    source_url=UCUM_ESSENCE_URL,
                    name=f"UCUM compositional expression '{raw}'",
                    ucum_code=raw,
                )
            except ValueError:
                return None
        return None

    def _eval_compositional(self, expr_raw: str) -> Tuple[RationalDimVec, float]:
        # Preserve UCUM '10*<exp>' / '10^<exp>' tokens before normalizing '*' multiplication to '.'
        expr = _strip_ucum_annotations(expr_raw)
        tokens: List[Tuple[str, str]] = []
        i = 0
        n = len(expr)
        while i < n:
            ch = expr[i]
            if ch.isspace():
                i += 1
            elif ch in "./()*":
                op_ch = "." if ch == "*" else ch
                tokens.append((op_ch, op_ch))
                i += 1
                if op_ch == ")":
                    m_pe = re.match(r"(?:\^)?([+-]?\d+)", expr[i:])
                    if m_pe:
                        tokens.append(("EXP", m_pe.group(1)))
                        i += m_pe.end()
            else:
                m10 = re.match(r"10[\*^]([+-]?\d+)", expr[i:])
                if m10:
                    tokens.append(("POW10", m10.group(1)))
                    i += m10.end()
                    continue
                start = i
                in_br = False
                while i < n:
                    c = expr[i]
                    if c == "[":
                        in_br = True
                    elif c == "]":
                        in_br = False
                    elif not in_br and c in "./()* ":
                        break
                    i += 1
                chunk = expr[start:i]
                # Support both '^2' and UCUM trailing integer exponent 's-2'
                m_caret = re.fullmatch(r"(.+?)\^([+-]?\d+)", chunk)
                if m_caret:
                    tokens.append(("ATOM", m_caret.group(1)))
                    tokens.append(("EXP", m_caret.group(2)))
                    continue
                m_exp = re.fullmatch(r"(.+?)([+-]?\d+)", chunk)
                if m_exp and self._resolve_atom(chunk) is None and not re.fullmatch(r"\d+", chunk):
                    tokens.append(("ATOM", m_exp.group(1)))
                    tokens.append(("EXP", m_exp.group(2)))
                else:
                    tokens.append(("ATOM", chunk))

        pos = [0]

        def peek() -> Optional[Tuple[str, str]]:
            return tokens[pos[0]] if pos[0] < len(tokens) else None

        def parse_term() -> Tuple[RationalDimVec, float]:
            if peek() is not None and peek()[0] == "/":  # type: ignore[index]
                pos[0] += 1
                rd, rs = parse_factor()
                dims, scale = rd.scale(-1), 1.0 / rs
            else:
                dims, scale = parse_factor()
            while peek() is not None and peek()[0] in (".", "/"):  # type: ignore[index]
                op = peek()[0]  # type: ignore[index]
                pos[0] += 1
                rd, rs = parse_factor()
                if op == ".":
                    dims = dims + rd
                    scale *= rs
                else:
                    dims = dims - rd
                    scale /= rs
            return dims, scale

        def parse_factor() -> Tuple[RationalDimVec, float]:
            tk = peek()
            if tk is None:
                raise ValueError("Unexpected end of UCUM expression")
            if tk[0] == "(":
                pos[0] += 1
                dims, scale = parse_term()
                if peek() is None or peek()[0] != ")":  # type: ignore[index]
                    raise ValueError("Unmatched '(' in UCUM expression")
                pos[0] += 1
                if peek() is not None and peek()[0] == "EXP":  # type: ignore[index]
                    e = int(peek()[1])  # type: ignore[index]
                    pos[0] += 1
                    dims = dims.scale(e)
                    scale = scale ** e
                return dims, scale
            if tk[0] == "POW10":
                pos[0] += 1
                return RationalDimVec.dimensionless(), 10.0 ** int(tk[1])
            if tk[0] == "ATOM":
                pos[0] += 1
                atom = tk[1]
                if atom == "1":
                    dims, scale = RationalDimVec.dimensionless(), 1.0
                else:
                    rec = self._resolve_atom(atom)
                    if rec is None or rec.non_linear or rec.is_affine_temp:
                        raise ValueError(f"Unsupported UCUM atom '{atom}'")
                    dims = RationalDimVec(tuple(rec.dims_exponents))  # type: ignore[arg-type]
                    scale = rec.si_scale
                if peek() is not None and peek()[0] == "EXP":  # type: ignore[index]
                    e = int(peek()[1])  # type: ignore[index]
                    pos[0] += 1
                    dims = dims.scale(e)
                    scale = scale ** e
                return dims, scale
            raise ValueError(f"Unexpected token {tk}")

        d_res, s_res = parse_term()
        if pos[0] != len(tokens):
            raise ValueError(f"Unexpected trailing UCUM token {tokens[pos[0]]}")
        return d_res, s_res

    @property
    def count(self) -> int:
        self.ensure_loaded(allow_online=False)
        return len(self._units)

    @property
    def version(self) -> str:
        self.ensure_loaded(allow_online=False)
        return self._version


__all__ = [
    "UCUM_ESSENCE_URL",
    "UcumRegistry",
    "UcumUnitRecord",
    "parse_ucum_essence_xml",
]
