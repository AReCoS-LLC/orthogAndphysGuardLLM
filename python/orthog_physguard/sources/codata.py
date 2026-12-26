# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""NIST CODATA 2022 Fundamental Physical Constants Source Connector.

Source of truth:
    National Institute of Standards and Technology (NIST), 2022 CODATA adjustment:
    ``https://physics.nist.gov/cuu/Constants/Table/allascii.txt`` (US Government public domain).

Parses all 355 fundamental physical constants with exact SI values, uncertainties,
NIST unit strings, and exact 7D rational SI dimensions, plus canonical physics
symbol aliases (``c``, ``h``, ``hbar``, ``k_B``, ``N_A``, ``R_u``, ``sigma_SB``,
``G_N``, ``e_charge``, ``eps_0``, ``mu_0``, ``g_0``, ``F_faraday``, ``m_e``, ``m_p``, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

from ..units import RationalDimVec, UnitSpec, parse_unit
from .cache import SourceCache, fetch_url_bytes, sha256_bytes

NIST_CODATA_URL: str = "https://physics.nist.gov/cuu/Constants/Table/allascii.txt"
BUNDLED_CODATA_PATH: Path = Path(__file__).resolve().parent.parent / "data" / "codata_2022.json"

# Canonical physics/engineering symbol aliases -> exact NIST CODATA Quantity name
CODATA_SYMBOL_ALIASES: Dict[str, str] = {
    "c": "speed of light in vacuum",
    "c_0": "speed of light in vacuum",
    "h": "Planck constant",
    "h_planck": "Planck constant",
    "hbar": "reduced Planck constant",
    "k_B": "Boltzmann constant",
    "k_boltzmann": "Boltzmann constant",
    "N_A": "Avogadro constant",
    "R_u": "molar gas constant",
    "R_gas": "molar gas constant",
    "sigma_SB": "Stefan-Boltzmann constant",
    "sigma_sb": "Stefan-Boltzmann constant",
    "G": "Newtonian constant of gravitation",
    "G_N": "Newtonian constant of gravitation",
    "G_grav": "Newtonian constant of gravitation",
    "e_charge": "elementary charge",
    "q_e": "elementary charge",
    "eps_0": "vacuum electric permittivity",
    "epsilon_0": "vacuum electric permittivity",
    "mu_0": "vacuum mag. permeability",
    "Z_0": "characteristic impedance of vacuum",
    "g_0": "standard acceleration of gravity",
    "g_n": "standard acceleration of gravity",
    "P_atm": "standard atmosphere",
    "atm_std": "standard atmosphere",
    "F_faraday": "Faraday constant",
    "m_e": "electron mass",
    "m_p": "proton mass",
    "m_n": "neutron mass",
    "u_amu": "atomic mass constant",
    "alpha_fs": "fine-structure constant",
    "a_0": "Bohr radius",
    "R_inf": "Rydberg constant",
    "mu_B": "Bohr magneton",
    "mu_N": "nuclear magneton",
    "Phi_0": "mag. flux quantum",
    "K_J": "Josephson constant",
    "R_K": "von Klitzing constant",
    "G_0": "conductance quantum",
    "b_wien": "Wien wavelength displacement law constant",
    "c_1": "first radiation constant",
    "c_2": "second radiation constant",
    "lambda_C": "Compton wavelength",
    "r_e": "classical electron radius",
    "sigma_e": "Thomson cross section",
    "E_h": "Hartree energy",
    "V_m_std": "molar volume of ideal gas (273.15 K, 101.325 kPa)",
    "P_std": "standard-state pressure",
}


@dataclass(frozen=True)
class PhysicalConstant:
    """Authoritative NIST CODATA physical constant entry."""

    name: str
    value: float
    uncertainty: float
    exact: bool
    unit: str
    dims_exponents: Tuple[str, ...]
    si_value: float
    source: str = "nist_codata_2022"
    source_url: str = NIST_CODATA_URL
    aliases: Tuple[str, ...] = ()

    @property
    def dims(self) -> RationalDimVec:
        return RationalDimVec(tuple(self.dims_exponents))  # type: ignore[arg-type]

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "value": self.value,
            "uncertainty": self.uncertainty,
            "exact": self.exact,
            "unit": self.unit,
            "dims": str(self.dims),
            "dims_exponents": list(self.dims_exponents),
            "si_value": self.si_value,
            "source": self.source,
            "source_url": self.source_url,
            "aliases": list(self.aliases),
        }


# Exact NIST CODATA 2022 composite unit factors appearing inside allascii.txt unit column
_CODATA_HARTREE_J: float = 4.3597447222060e-18  # Hartree energy E_h in Joules [M L^2 T^-2]
_CODATA_SPEED_OF_LIGHT_MPS: float = 299792458.0  # Exact BIPM 2019 SI speed of light c [L T^-1]


def _codata_unit_to_spec(raw_unit: str) -> UnitSpec:
    """Convert a NIST CODATA space-separated SI unit string (e.g. 'W m^-2 K^-4', 'F m^-1', 'MeV/c', '(GeV/c^2)^-2', 'E_h') to UnitSpec.

    In NIST CODATA notation, standalone 'C' is Coulomb, 'F' is Farad (never affine degC/degF),
    'E_h' is the Hartree energy, and 'c' inside particle-physics units (MeV/c, GeV/c^2) is the
    exact speed of light in vacuum.
    """
    u = raw_unit.strip()
    if not u:
        return parse_unit("1")
    # NIST CODATA uses space-separated factors like 'kg mol^-1', 'C m^2', 'F m^-1', 'J T^-1', '(GeV/c^2)^-2'
    tokens = u.split()
    converted: List[str] = []
    for tok in tokens:
        if tok == "E_h":
            converted.append(f"({_CODATA_HARTREE_J}*J)")
            continue
        # Substitute exact composite particle-physics speed-of-light token '/c' or '/c^2' cleanly
        sub_tok = re.sub(r"(?<![A-Za-z_])c(?![A-Za-z_])", f"({_CODATA_SPEED_OF_LIGHT_MPS}*m/s)", tok)
        sub_tok = re.sub(r"(?<![A-Za-z_])E_h(?![A-Za-z_])", f"({_CODATA_HARTREE_J}*J)", sub_tok)
        m = re.fullmatch(r"([A-Za-z_]+)(\^-?\d+)?", sub_tok)
        if m:
            base, exp_part = m.group(1), m.group(2) or ""
            if base == "C":
                base = "coulomb"
            elif base == "F":
                base = "farad"
            elif base == "ohm":
                base = "Ohm"
            converted.append(f"{base}{exp_part}")
        else:
            converted.append(sub_tok)
    expr = "*".join(converted)
    return parse_unit(expr)


def _parse_nist_number(raw: str) -> float:
    cleaned = raw.strip().replace("...", "").replace(" ", "")
    return float(cleaned)


def parse_codata_ascii(text: str) -> List[PhysicalConstant]:
    """Parse NIST CODATA ``allascii.txt`` into exact ``PhysicalConstant`` entries."""
    lines = text.splitlines()
    start_idx = 0
    for idx, ln in enumerate(lines):
        if ln.strip().startswith("-----"):
            start_idx = idx + 1
            break

    # Build reverse alias index: lowercase NIST name -> list of symbol aliases
    rev_aliases: Dict[str, List[str]] = {}
    for sym, qname in CODATA_SYMBOL_ALIASES.items():
        rev_aliases.setdefault(qname.lower(), []).append(sym)

    out: List[PhysicalConstant] = []
    for ln in lines[start_idx:]:
        if not ln.strip():
            continue
        # NIST allascii.txt columns are separated by 2+ spaces: Quantity, Value, Uncertainty, [Unit]
        cols = re.split(r"\s{2,}", ln.strip())
        if len(cols) < 3:
            continue
        name = cols[0].strip()
        val_raw = cols[1].strip()
        unc_raw = cols[2].strip()
        unit_raw = cols[3].strip() if len(cols) >= 4 else ""

        try:
            val = _parse_nist_number(val_raw)
        except ValueError:
            continue

        if unc_raw.lower() == "(exact)":
            exact = True
            unc = 0.0
        else:
            exact = False
            try:
                unc = _parse_nist_number(unc_raw)
            except ValueError:
                unc = 0.0

        # Parse unit to exact 7D SI dimension and SI-scaled value (zero silent fallback!)
        unit_clean = unit_raw if unit_raw else "1"
        uspec = _codata_unit_to_spec(unit_raw)
        dims_exp = tuple(str(x) for x in uspec.dims.exp)
        si_val = uspec.to_si(val)

        aliases = tuple(sorted(rev_aliases.get(name.lower(), [])))
        out.append(
            PhysicalConstant(
                name=name,
                value=val,
                uncertainty=unc,
                exact=exact,
                unit=unit_clean,
                dims_exponents=dims_exp,
                si_value=si_val,
                aliases=aliases,
            )
        )
    return out


class CodataRegistry:
    """Offline-first registry of all 355 NIST CODATA 2022 fundamental physical constants."""

    def __init__(self, cache: Optional[SourceCache] = None) -> None:
        self._cache = cache or SourceCache()
        self._by_name: Dict[str, PhysicalConstant] = {}
        self._by_alias: Dict[str, PhysicalConstant] = {}
        self._by_alias_lower: Dict[str, PhysicalConstant] = {}
        self._loaded = False
        self._source_sha256: str = ""

    def _load_from_dicts(self, records: List[Dict[str, object]], sha256: str = "") -> None:
        self._by_name.clear()
        self._by_alias.clear()
        self._by_alias_lower.clear()
        rev_aliases: Dict[str, List[str]] = {}
        for sym, qname in CODATA_SYMBOL_ALIASES.items():
            rev_aliases.setdefault(qname.lower(), []).append(sym)
        lower_counts: Dict[str, int] = {}
        for sym in CODATA_SYMBOL_ALIASES:
            if len(sym) >= 3:
                lower_counts[sym.lower()] = lower_counts.get(sym.lower(), 0) + 1
        for rec in records:
            name = str(rec["name"])
            aliases = tuple(sorted(set(list(rec.get("aliases") or []) + rev_aliases.get(name.lower(), []))))
            const = PhysicalConstant(
                name=name,
                value=float(rec["value"]),  # type: ignore[arg-type]
                uncertainty=float(rec.get("uncertainty", 0.0)),  # type: ignore[arg-type]
                exact=bool(rec.get("exact", False)),
                unit=str(rec.get("unit", "1")),
                dims_exponents=tuple(str(x) for x in rec.get("dims_exponents", ["0"] * 7)),  # type: ignore[union-attr]
                si_value=float(rec.get("si_value", rec["value"])),  # type: ignore[arg-type]
                source=str(rec.get("source", "nist_codata_2022")),
                source_url=str(rec.get("source_url", NIST_CODATA_URL)),
                aliases=aliases,
            )
            self._by_name[name.lower()] = const
            for al in aliases:
                self._by_alias[al] = const
                # Only allow case-insensitive alias lookup for unambiguous >=3-char aliases (never fold g_0/G_0 or c/C/h/H)
                if len(al) >= 3 and lower_counts.get(al.lower(), 0) == 1:
                    self._by_alias_lower[al.lower()] = const
        self._source_sha256 = sha256
        self._loaded = True

    def ensure_loaded(self, *, allow_online: bool = False) -> bool:
        if self._loaded:
            return True
        # 1. Check user-synced disk cache first (freshest)
        cached = self._cache.get_json("codata", "nist_codata_allascii")
        if cached and isinstance(cached.get("payload"), dict):
            recs = cached["payload"].get("constants", [])
            if recs:
                self._load_from_dicts(recs, sha256=str(cached.get("raw_sha256", "")))
                return True
        # 2. Check bundled offline public-domain NIST CODATA 2022 snapshot
        if BUNDLED_CODATA_PATH.is_file():
            data = json.loads(BUNDLED_CODATA_PATH.read_text(encoding="utf-8"))
            recs = data.get("constants", [])
            if recs:
                self._load_from_dicts(recs, sha256=str(data.get("raw_sha256", "")))
                return True
        # 3. Live sync if allowed
        if allow_online:
            self.sync()
            return self._loaded
        return False

    def sync(self, *, timeout: float = 15.0) -> Dict[str, object]:
        """Download and cache the latest official NIST CODATA ``allascii.txt`` table."""
        raw, _ = fetch_url_bytes(NIST_CODATA_URL, timeout=timeout)
        digest = sha256_bytes(raw)
        constants = parse_codata_ascii(raw.decode("utf-8", errors="replace"))
        records = [c.to_dict() for c in constants]
        self._cache.put_json(
            "codata",
            "nist_codata_allascii",
            {"constants": records},
            source_url=NIST_CODATA_URL,
            source_version="CODATA-2022",
            raw_sha256=digest,
        )
        self._load_from_dicts(records, sha256=digest)
        return {
            "source": "nist_codata_2022",
            "url": NIST_CODATA_URL,
            "constants_count": len(constants),
            "raw_sha256": digest,
        }

    def lookup(self, query: str, *, allow_online: bool = False) -> Optional[PhysicalConstant]:
        """Look up a physical constant by exact symbol alias (e.g. 'k_B', 'sigma_SB', 'c', 'eps_0') or NIST name."""
        if not self.ensure_loaded(allow_online=allow_online):
            return None
        q = query.strip()
        if not q:
            return None
        if q in self._by_alias:
            return self._by_alias[q]
        ql = q.lower()
        if ql in self._by_alias_lower:
            return self._by_alias_lower[ql]
        if ql in self._by_name:
            return self._by_name[ql]
        # Word-boundary fallback only for descriptive queries (>= 4 chars) to avoid matching unit tokens like 'm', 'Pa', 'bar'
        if len(ql) >= 4:
            pat = re.compile(rf"\b{re.escape(ql)}\b")
            matches = [c for k, c in self._by_name.items() if pat.search(k)]
            if matches:
                matches.sort(key=lambda c: len(c.name))
                return matches[0]
        return None

    def search(self, query: str, *, limit: int = 10, allow_online: bool = False) -> List[PhysicalConstant]:
        if not self.ensure_loaded(allow_online=allow_online):
            return []
        ql = query.strip().lower()
        if not ql:
            return list(self._by_name.values())[:limit]
        exact = self.lookup(query, allow_online=False)
        out: List[PhysicalConstant] = []
        seen = set()
        if exact is not None:
            out.append(exact)
            seen.add(exact.name)
        for k, c in sorted(self._by_name.items(), key=lambda kv: len(kv[0])):
            if ql in k and c.name not in seen:
                out.append(c)
                seen.add(c.name)
                if len(out) >= limit:
                    break
        return out

    @property
    def count(self) -> int:
        self.ensure_loaded(allow_online=False)
        return len(self._by_name)

    @property
    def sha256(self) -> str:
        self.ensure_loaded(allow_online=False)
        return self._source_sha256


__all__ = [
    "BUNDLED_CODATA_PATH",
    "CODATA_SYMBOL_ALIASES",
    "CodataRegistry",
    "NIST_CODATA_URL",
    "PhysicalConstant",
    "parse_codata_ascii",
]
