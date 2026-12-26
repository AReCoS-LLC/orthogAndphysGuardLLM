# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""QUDT (Quantities, Units, Dimensions & Data Types) Pure-Stdlib Turtle Connector.

Source of truth:
    QUDT Ontology (CC-BY-4.0, ``qudt/qudt-public-repo``):
    ``https://raw.githubusercontent.com/qudt/qudt-public-repo/main/src/main/rdf/vocab/unit/VOCAB_QUDT-UNITS-ALL.ttl``

Design invariants:
  - Pure Python stdlib streaming Turtle block parser (zero ``rdflib`` dependency).
  - Exact bijective dimension-vector mapping from QUDT ``qkdv:A..E..L..I..M..H..T..D..``:
      QUDT order: (A=mol, E=A, L=m, I=cd, M=kg, H=K, T=s, D=dimless)
      Orthog-PhysGuard 7D SI basis: [M, L, T, Theta=H, I=E, N=A, J=I]
  - Skips deprecated units (``qudt:deprecated true``) and flags non-zero
    ``qudt:conversionOffset`` units as affine temperatures (only when dimension is ``[Theta]``)
    or refuses non-temperature offsets rather than silently dropping offsets.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import re
from typing import Dict, List, Optional, Tuple

from ..units import RationalDimVec, UnitResolution, UnitSpec
from .cache import SourceCache, fetch_url_bytes, sha256_bytes

QUDT_UNITS_TTL_URL: str = (
    "https://raw.githubusercontent.com/qudt/qudt-public-repo/main/src/main/rdf/vocab/unit/VOCAB_QUDT-UNITS-ALL.ttl"
)
QUDT_UNIT_URI_BASE: str = "http://qudt.org/vocab/unit/"

_QKDV_RE = re.compile(
    r"qkdv:A(?P<A>-?\d+(?:\.\d+)?)"
    r"E(?P<E>-?\d+(?:\.\d+)?)"
    r"L(?P<L>-?\d+(?:\.\d+)?)"
    r"I(?P<I>-?\d+(?:\.\d+)?)"
    r"M(?P<M>-?\d+(?:\.\d+)?)"
    r"H(?P<H>-?\d+(?:\.\d+)?)"
    r"T(?P<T>-?\d+(?:\.\d+)?)"
    r"D(?P<D>-?\d+(?:\.\d+)?)"
)


def parse_qudt_dimension_vector(qkdv: str) -> Optional[RationalDimVec]:
    """Bijectively map QUDT ``qkdv:A..E..L..I..M..H..T..D..`` to exact 7D SI ``[M, L, T, Theta, I, N, J]``."""
    m = _QKDV_RE.search(qkdv.strip())
    if not m:
        return None
    # QUDT letters: M=mass, L=length, T=time, H=thermodynamic temp, E=electric current, A=amount (mol), I=luminous intensity
    exps = tuple(
        Fraction(m.group(k)).limit_denominator(10000)
        for k in ("M", "L", "T", "H", "E", "A", "I")
    )
    return RationalDimVec(exps)  # type: ignore[arg-type]


@dataclass(frozen=True)
class QudtUnitRecord:
    """Parsed QUDT unit entry with exact 7D SI dimension vector & provenance."""

    qudt_id: str
    label: str
    symbol: str
    ucum_code: str
    dims_exponents: Tuple[str, ...]
    si_scale: float
    conversion_offset: float
    quantity_kinds: Tuple[str, ...] = ()
    wikidata_qid: str = ""

    def to_unit_spec(self) -> UnitSpec:
        dims = RationalDimVec(tuple(self.dims_exponents))  # type: ignore[arg-type]
        if abs(self.conversion_offset) > 1e-12:
            # QUDT exact affine equation: value_SI = (value + conversionOffset) * conversionMultiplier
            # e.g. unit:DEG_F (mult=5/9, offset=459.67) -> (32 + 459.67) * 5/9 = 273.15 K;
            #      unit:MilliDEG_C (mult=0.001, offset=273150.0) -> (0 + 273150.0) * 0.001 = 273.15 K.
            if dims == RationalDimVec.from_ints(0, 0, 0, 1, 0, 0, 0):
                return UnitSpec(
                    symbol=self.symbol or self.qudt_id,
                    dims=dims,
                    si_scale=self.si_scale,
                    is_affine_temp=True,
                    affine_pre_offset=self.conversion_offset,
                    affine_post_offset=0.0,
                )
            raise ValueError(
                f"QUDT unit '{self.qudt_id}' has non-zero non-temperature conversionOffset={self.conversion_offset}; "
                f"cannot represent as a purely linear SI unit."
            )
        return UnitSpec(
            symbol=self.symbol or self.qudt_id,
            dims=dims,
            si_scale=self.si_scale,
        )

    def to_dict(self) -> Dict[str, object]:
        return {
            "qudt_id": self.qudt_id,
            "label": self.label,
            "symbol": self.symbol,
            "ucum_code": self.ucum_code,
            "dims_exponents": list(self.dims_exponents),
            "si_scale": self.si_scale,
            "conversion_offset": self.conversion_offset,
            "quantity_kinds": list(self.quantity_kinds),
            "wikidata_qid": self.wikidata_qid,
        }


_EXCLUDED_QUDT_CLASSES = (
    "qudt:LogarithmicUnit",
    "qudt:CurrencyUnit",
)
_EXCLUDED_QUDT_QKS = frozenset({
    "Currency",
    "LoudnessLevel",
    "SoundPressureLevel",
    "PowerLevel",
    "FieldLevel",
    "LevelOfAFieldQuantity",
    "LevelOfAPowerQuantity",
})


def parse_qudt_units_ttl(ttl_text: str) -> List[QudtUnitRecord]:
    """Stream-parse QUDT ``VOCAB_QUDT-UNITS-ALL.ttl`` into exact ``QudtUnitRecord`` objects (zero deps)."""
    records: List[QudtUnitRecord] = []
    normalized_ttl = ttl_text.replace("\r\n", "\n")
    # Unit subject blocks start at line beginning with 'unit:<ID>' (never capture trailing Turtle '.' terminator)
    blocks = re.split(r"\n(?=unit:[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*[ \t]*\n)", normalized_ttl)
    for blk in blocks:
        m_subj = re.match(r"^unit:([A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*)[ \t]*\n", blk)
        if not m_subj:
            continue
        qudt_id = m_subj.group(1)
        if qudt_id.startswith("CCY_") or qudt_id in ("PHON", "SONE", "B", "DeciB", "NP", "PH"):
            continue
        if re.search(r"^\s*qudt:deprecated\s+true\b", blk, flags=re.MULTILINE):
            continue
        if not re.search(r"^\s*a\s+[^\n]*\bqudt:Unit\b", blk, flags=re.MULTILINE):
            continue
        if any(excl in blk for excl in _EXCLUDED_QUDT_CLASSES):
            continue

        m_dv_pred = re.search(r"(?:^|;)\s*qudt:hasDimensionVector\s+(qkdv:\S+)", blk, flags=re.MULTILINE)
        if not m_dv_pred:
            continue
        dims = parse_qudt_dimension_vector(m_dv_pred.group(1))
        if dims is None:
            continue

        # Prefer high-precision scientific notation multiplier when present
        m_mult = re.search(r"qudt:conversionMultiplierSN\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", blk)
        if not m_mult:
            m_mult = re.search(r"qudt:conversionMultiplier\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", blk)
        if not m_mult:
            continue
        scale = float(m_mult.group(1))
        if scale <= 0.0:
            continue

        m_off = re.search(r"qudt:conversionOffsetSN\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", blk)
        if not m_off:
            m_off = re.search(r"qudt:conversionOffset\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", blk)
        offset = float(m_off.group(1)) if m_off else 0.0

        m_sym = re.search(r'qudt:symbol\s+"((?:\\.|[^"\\])*)"', blk)
        symbol = m_sym.group(1).replace('\\"', '"') if m_sym else ""

        m_ucum = re.search(r'qudt:ucumCode\s+"((?:\\.|[^"\\])*)"', blk)
        ucum_code = m_ucum.group(1).replace('\\"', '"') if m_ucum else ""

        m_lbl = re.search(r'rdfs:label\s+"((?:\\.|[^"\\])*)"@en\b', blk)
        if not m_lbl:
            m_lbl = re.search(r'rdfs:label\s+"((?:\\.|[^"\\])*)"\s*[;.]', blk)
        label = m_lbl.group(1).replace('\\"', '"') if m_lbl else qudt_id

        # Capture both single and comma-separated multi-object qudt:hasQuantityKind / qudt:unitForQuantityKind statements
        qks_set = set()
        for qk_stmt in re.findall(r"qudt:(?:hasQuantityKind|unitForQuantityKind)\s+([^;.]+)", blk):
            for qk_tok in re.findall(r"quantitykind:([A-Za-z0-9_-]+)", qk_stmt):
                qks_set.add(qk_tok)
        if qks_set & _EXCLUDED_QUDT_QKS:
            continue
        qks = sorted(qks_set)
        m_wd = re.search(r"qudt:wikidataMatch\s+<http://www\.wikidata\.org/entity/(Q\d+)>", blk)
        wd_qid = m_wd.group(1) if m_wd else ""

        records.append(
            QudtUnitRecord(
                qudt_id=qudt_id,
                label=label,
                symbol=symbol,
                ucum_code=ucum_code,
                dims_exponents=tuple(str(x) for x in dims.exp),
                si_scale=scale,
                conversion_offset=offset,
                quantity_kinds=tuple(qks[:8]),
                wikidata_qid=wd_qid,
            )
        )
    return records


class QudtRegistry:
    """Cached + live-syncable QUDT unit ontology registry (~2,500+ linear/affine physical units, CC-BY-4.0)."""

    def __init__(self, cache: Optional[SourceCache] = None) -> None:
        self._cache = cache or SourceCache()
        self._by_id: Dict[str, QudtUnitRecord] = {}
        self._by_symbol: Dict[str, QudtUnitRecord] = {}
        self._ambiguous_symbols: set[str] = set()
        self._by_ucum: Dict[str, QudtUnitRecord] = {}
        self._by_label_lower: Dict[str, QudtUnitRecord] = {}
        self._loaded = False

    def _load_payload(self, payload: Dict[str, object]) -> None:
        self._by_id.clear()
        self._by_symbol.clear()
        self._ambiguous_symbols.clear()
        self._by_ucum.clear()
        self._by_label_lower.clear()
        sym_dims: Dict[str, Tuple[str, ...]] = {}
        for rd in (payload.get("units") or []):  # type: ignore[union-attr]
            rec = QudtUnitRecord(
                qudt_id=str(rd["qudt_id"]),
                label=str(rd.get("label", "")),
                symbol=str(rd.get("symbol", "")),
                ucum_code=str(rd.get("ucum_code", "")),
                dims_exponents=tuple(str(x) for x in rd.get("dims_exponents", ["0"] * 7)),
                si_scale=float(rd["si_scale"]),
                conversion_offset=float(rd.get("conversion_offset", 0.0)),
                quantity_kinds=tuple(str(q) for q in (rd.get("quantity_kinds") or [])),
                wikidata_qid=str(rd.get("wikidata_qid", "")),
            )
            self._by_id[rec.qudt_id] = rec
            self._by_id[rec.qudt_id.lower()] = rec
            if rec.symbol:
                if rec.symbol in sym_dims and sym_dims[rec.symbol] != rec.dims_exponents:
                    self._ambiguous_symbols.add(rec.symbol)
                    self._by_symbol.pop(rec.symbol, None)
                elif rec.symbol not in self._ambiguous_symbols and rec.symbol not in self._by_symbol:
                    sym_dims[rec.symbol] = rec.dims_exponents
                    self._by_symbol[rec.symbol] = rec
            if rec.ucum_code and rec.ucum_code not in self._by_ucum:
                self._by_ucum[rec.ucum_code] = rec
            if rec.label and rec.label.lower() not in self._by_label_lower:
                self._by_label_lower[rec.label.lower()] = rec
        self._loaded = True

    def ensure_loaded(self, *, allow_online: bool = False) -> bool:
        if self._loaded:
            return True
        cached = self._cache.get_json("qudt", "qudt_units_all")
        if cached and isinstance(cached.get("payload"), dict):
            self._load_payload(cached["payload"])
            return True
        if allow_online:
            self.sync()
            return self._loaded
        return False

    def sync(self, *, timeout: float = 30.0) -> Dict[str, object]:
        """Download official QUDT ``VOCAB_QUDT-UNITS-ALL.ttl`` and cache indexed 7D SI units."""
        raw, _ = fetch_url_bytes(QUDT_UNITS_TTL_URL, timeout=timeout)
        digest = sha256_bytes(raw)
        records = parse_qudt_units_ttl(raw.decode("utf-8", errors="replace"))
        payload = {"units": [r.to_dict() for r in records]}
        self._cache.put_json(
            "qudt",
            "qudt_units_all",
            payload,
            source_url=QUDT_UNITS_TTL_URL,
            source_version="QUDT-main",
            raw_sha256=digest,
        )
        self._load_payload(payload)
        return {
            "source": "qudt",
            "url": QUDT_UNITS_TTL_URL,
            "units_count": len(records),
            "raw_sha256": digest,
        }

    def resolve(self, query: str, *, allow_online: bool = False) -> Optional[UnitResolution]:
        """Resolve a QUDT unit by QUDT ID (``unit:BTU_IT`` / ``BTU_IT``), symbol, UCUM code, or English label."""
        if not self.ensure_loaded(allow_online=allow_online):
            return None
        q = query.strip()
        if not q:
            return None
        if q.lower().startswith("unit:"):
            q = q[5:]
        rec = (
            self._by_id.get(q)
            or self._by_ucum.get(q)
            or self._by_symbol.get(q)
            or self._by_id.get(q.lower())
            or self._by_label_lower.get(q.lower())
        )
        if rec is None:
            return None
        # Propagate explicit ValueError on non-temperature conversionOffset rather than silently dropping!
        spec = rec.to_unit_spec()
        return UnitResolution(
            unit_spec=spec,
            source="qudt",
            source_id=f"unit:{rec.qudt_id}",
            source_url=f"{QUDT_UNIT_URI_BASE}{rec.qudt_id}",
            name=rec.label,
            ucum_code=rec.ucum_code,
            quantity_kinds=rec.quantity_kinds,
        )

    @property
    def count(self) -> int:
        self.ensure_loaded(allow_online=False)
        # _by_id stores both case-sensitive and lowercase keys; count unique qudt_ids
        return len({r.qudt_id for r in self._by_id.values()})


__all__ = [
    "QUDT_UNITS_TTL_URL",
    "QUDT_UNIT_URI_BASE",
    "QudtRegistry",
    "QudtUnitRecord",
    "parse_qudt_dimension_vector",
    "parse_qudt_units_ttl",
]
