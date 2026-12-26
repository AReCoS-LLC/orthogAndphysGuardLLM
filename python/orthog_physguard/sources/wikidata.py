# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Wikidata Knowledge Graph Connector for Physics & Engineering Governing Equations (CC0 1.0).

Connects Orthog-PhysGuard on demand to Wikidata's open CC0 structured physics &
engineering graph:
  - ``P2534`` (defining formula — raw LaTeX)
  - ``P7235`` (in defining formula) + qualifier ``P9758`` (symbol represents -> quantity QID)
  - ``P4020`` (ISQ dimension — e.g. ``\\mathsf{L} \\mathsf{M} \\mathsf{T}^{-2}``)

Safety & First-Principles Trust Invariants:
  1. External community entries are NEVER trusted blindly.
  2. Non-algebraic LaTeX equations (ODEs, PDEs, integrals, vectors, matrices, sums)
     are refused honestly via ``latex_equation_to_algebraic``.
  3. Whenever ``P7235 -> P9758 -> P4020`` (plus exact NIST CODATA constants) supplies
     7D SI dimensions for all symbols in the equation, Orthog-PhysGuard runs its own
     7D rational SI dimensional verifier on the fetched equation and records
     ``dimensional_self_check = "passed" | "failed" | "unverified"``.
  4. Any external equation that fails 7D SI dimensional closure (e.g., CGS Gaussian
     convention or vandalized edit) is tagged ``trust_tier = "external_dimension_mismatch_rejected"``
     and refused for automatic certification.
  5. Every fetched entity is cached locally with SHA-256 verification and Wikidata
     ``lastrevid`` provenance so repeat checks run offline in < 1 ms.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.parse

from ..expr_engine import VariableSpec, analyze_expression
from ..units import RationalDimVec
from .cache import SourceCache, fetch_url_json, sha256_text
from .codata import CodataRegistry
from .latex_parser import latex_equation_to_algebraic, normalize_latex_symbol

WIKIDATA_API_URL: str = "https://www.wikidata.org/w/api.php"
WIKIDATA_ENTITY_BASE: str = "https://www.wikidata.org/wiki/"

# Map ISO 80000 / Wikidata P4020 ISQ dimension symbols -> 7D SI basis index [M, L, T, Theta, I, N, J]
_ISQ_INDEX: Dict[str, int] = {
    "M": 0,
    "L": 1,
    "T": 2,
    "Theta": 3,
    "theta": 3,
    "Θ": 3,
    "I": 4,
    "N": 5,
    "J": 6,
}

# Coherent SI base unit labels matching [M, L, T, Theta, I, N, J]
_SI_BASE_UNITS: Tuple[str, ...] = ("kg", "m", "s", "K", "A", "mol", "cd")


def parse_isq_dimension(raw: str) -> Optional[RationalDimVec]:
    """Parse a Wikidata ``P4020`` ISQ dimension string (e.g. ``\\mathsf{L} \\mathsf{M} \\mathsf{T}^{-2}``)
    into an exact 7D SI ``RationalDimVec`` ``[M, L, T, Theta, I, N, J]``.
    """
    s = raw.strip()
    if not s:
        return None
    # Strip formatting wrappers like \mathsf{...}, \mathrm{...}, \text{...}
    cleaned = re.sub(r"\\(?:mathsf|mathrm|text|mathbf|operatorname)\s*\{([^}]*)\}", r" \1 ", s)
    cleaned = cleaned.replace(r"\cdot", " ").replace(r"\times", " ").replace("·", " ").replace("−", "-")
    cleaned = re.sub(r"\\Theta(?![A-Za-z])", "Theta", cleaned)
    cleaned = re.sub(r"\\theta(?![A-Za-z])", "Theta", cleaned)
    cleaned = cleaned.strip()

    if cleaned in ("1", "1^0", "dimless"):
        return RationalDimVec.dimensionless()

    exps = [Fraction(0)] * 7
    matched_any = False
    # Match ISQ basis letters with optional exponent: L, L^3, T^{-2}, Theta^{-1}, M^(1/2)
    pattern = re.compile(
        r"(Theta|Θ|[MLTINJ])\s*(?:\^\s*(?:\{\s*([+-]?\d+(?:/\d+)?)\s*\}|\(\s*([+-]?\d+(?:/\d+)?)\s*\)|([+-]?\d+)))?"
    )
    pos = 0
    for m in pattern.finditer(cleaned):
        # Ensure nothing unexpected sits between matches except whitespace or '*'
        gap = cleaned[pos : m.start()].strip()
        if gap and gap not in ("*", "1"):
            return None
        sym = m.group(1)
        exp_raw = m.group(2) or m.group(3) or m.group(4) or "1"
        idx = _ISQ_INDEX.get(sym)
        if idx is None:
            return None
        exps[idx] += Fraction(exp_raw)
        matched_any = True
        pos = m.end()

    tail = cleaned[pos:].strip()
    if not matched_any or (tail and tail not in ("*", "1")):
        return None
    return RationalDimVec(tuple(exps))  # type: ignore[arg-type]


def dims_to_coherent_si_unit(dims: RationalDimVec) -> str:
    """Convert an exact 7D SI ``RationalDimVec`` to a coherent SI unit expression parseable by ``parse_unit``."""
    parts: List[str] = []
    for base_u, exp in zip(_SI_BASE_UNITS, dims.exp):
        if exp == 0:
            continue
        if exp == 1:
            parts.append(base_u)
        elif exp.denominator == 1:
            parts.append(f"{base_u}^{exp.numerator}")
        else:
            parts.append(f"{base_u}^({exp.numerator}/{exp.denominator})")
    return "*".join(parts) if parts else "1"


@dataclass(frozen=True)
class ExternalLawCandidate:
    """Normalized equation record retrieved from Wikidata (or cached snapshot)."""

    law_id: str
    qid: str
    name: str
    description: str
    domain: str
    canonical_equation: str
    alternate_equations: Tuple[str, ...]
    canonical_symbols: Dict[str, str]
    symbol_dimensions: Dict[str, str]
    raw_latex: str
    revision_id: str
    source_url: str
    dimensional_self_check: str  # "passed" | "failed" | "unverified"
    dimensional_self_check_notes: Tuple[str, ...] = ()
    trust_tier: str = "external_unverified_dimensions"
    supported: bool = True
    unsupported_reason: str = ""
    source: str = "wikidata"
    positive_symbols: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "law_id": self.law_id,
            "qid": self.qid,
            "name": self.name,
            "description": self.description,
            "domain": self.domain,
            "canonical_equation": self.canonical_equation,
            "alternate_equations": list(self.alternate_equations),
            "canonical_symbols": dict(self.canonical_symbols),
            "symbol_dimensions": dict(self.symbol_dimensions),
            "raw_latex": self.raw_latex,
            "revision_id": self.revision_id,
            "source_url": self.source_url,
            "dimensional_self_check": self.dimensional_self_check,
            "dimensional_self_check_notes": list(self.dimensional_self_check_notes),
            "trust_tier": self.trust_tier,
            "supported": self.supported,
            "unsupported_reason": self.unsupported_reason,
            "source": self.source,
            "positive_symbols": list(self.positive_symbols),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ExternalLawCandidate":
        return cls(
            law_id=str(d["law_id"]),
            qid=str(d.get("qid", "")),
            name=str(d.get("name", d["law_id"])),
            description=str(d.get("description", "")),
            domain=str(d.get("domain", "general_physics")),
            canonical_equation=str(d.get("canonical_equation", "")),
            alternate_equations=tuple(str(x) for x in (d.get("alternate_equations") or [])),
            canonical_symbols={str(k): str(v) for k, v in (d.get("canonical_symbols") or {}).items()},
            symbol_dimensions={str(k): str(v) for k, v in (d.get("symbol_dimensions") or {}).items()},
            raw_latex=str(d.get("raw_latex", "")),
            revision_id=str(d.get("revision_id", "")),
            source_url=str(d.get("source_url", "")),
            dimensional_self_check=str(d.get("dimensional_self_check", "unverified")),
            dimensional_self_check_notes=tuple(str(x) for x in (d.get("dimensional_self_check_notes") or [])),
            trust_tier=str(d.get("trust_tier", "external_unverified_dimensions")),
            supported=bool(d.get("supported", True)),
            unsupported_reason=str(d.get("unsupported_reason", "")),
            source=str(d.get("source", "wikidata")),
            positive_symbols=tuple(str(x) for x in (d.get("positive_symbols") or [])),
        )


def _infer_domain(label: str, description: str) -> str:
    txt = f"{label} {description}".lower()
    if any(k in txt for k in ("heat", "thermal", "thermo", "gas", "entropy", "temperature", "boltzmann", "carnot", "arrhenius", "enthalpy", "refriger", "van der waals", "clapeyron")):
        return "thermo_hvac"
    if any(k in txt for k in ("electric", "coulomb", "ohm", "circuit", "magnetic", "ampere", "faraday", "voltage", "capacit", "induct", "lorentz", "nernst")):
        return "electrical_circuits"
    if any(k in txt for k in ("fluid", "flow", "bernoulli", "stokes", "reynolds", "viscos", "hydraulic", "poiseuille", "aerodynamic", "mach", "drag", "buoyancy")):
        return "fluid_systems"
    if any(k in txt for k in ("force", "beam", "stress", "strain", "elastic", "kinetic", "gravity", "kepler", "orbital", "rocket", "tsiolkovsky", "momentum", "torque", "pendulum", "harmonic")):
        return "mechanics_structures"
    return "general_physics"


def _slugify_law_id(name: str, qid: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return slug or f"wikidata_{qid.lower()}"


# Strictly unambiguous multi-character physical constants whose symbols can safely inherit
# NIST CODATA 2022 dimensions when Wikidata's P7235 only annotated a composite or omitted them.
# Single-letter overloaded symbols ('h', 'G', 'c', 'R', 'k', 'F', 'e') are NEVER guessed!
_SAFE_CODATA_DIM_FALLBACKS: Dict[str, str] = {
    "eps_0": "eps_0",
    "epsilon_0": "eps_0",
    "mu_0": "mu_0",
    "sigma_SB": "sigma_SB",
    "k_B": "k_B",
    "N_A": "N_A",
    "R_u": "R_u",
    "hbar": "hbar",
    "g_0": "g_0",
    "F_faraday": "F_faraday",
}


def self_check_equation_dimensions(
    equation: str,
    symbol_dims: Dict[str, RationalDimVec],
    *,
    codata: Optional[CodataRegistry] = None,
) -> Tuple[str, Tuple[str, ...], Dict[str, str]]:
    """Deterministically verify 7D rational SI dimensional closure of an external equation.

    Returns ``(status, notes, final_dim_strings)`` where ``status`` is:
      - ``"passed"``: every symbol in ``equation`` had a known 7D SI dimension and LHS == RHS exactly.
      - ``"failed"``: every symbol had a known 7D SI dimension and a dimensional mismatch was found!
      - ``"unverified"``: one or more symbols lacked external dimension metadata.
    """
    notes: List[str] = []
    resolved_dims: Dict[str, RationalDimVec] = dict(symbol_dims)

    # Identify variable symbols present in equation.
    # Treat 'e' as Euler's constant ONLY when 'e' is NOT explicitly defined in resolved_dims (e.g. elementary charge [T I]!).
    id_tokens = [
        m.group(0)
        for m in re.finditer(r"[A-Za-z_][A-Za-z0-9_]*", equation)
        if m.group(0).lower() not in {"sin", "cos", "tan", "ln", "log", "log10", "exp", "sqrt", "cbrt", "abs"}
        and m.group(0) != "pi"
        and not (m.group(0) == "e" and "e" not in resolved_dims)
    ]
    unique_syms = sorted(set(id_tokens))

    # Fill strictly unambiguous multi-character NIST CODATA constants when missing from P7235
    if codata is not None:
        for sym in unique_syms:
            if sym not in resolved_dims and sym in _SAFE_CODATA_DIM_FALLBACKS:
                c_entry = codata.lookup(_SAFE_CODATA_DIM_FALLBACKS[sym], allow_online=False)
                if c_entry is not None:
                    resolved_dims[sym] = c_entry.dims
                    notes.append(f"Symbol '{sym}' dimension resolved from NIST CODATA 2022 ({c_entry.name}: {c_entry.dims}).")

    dim_strings = {k: str(v) for k, v in resolved_dims.items()}
    missing = [s for s in unique_syms if s not in resolved_dims]
    if missing:
        notes.append(
            f"Incomplete ISQ dimension metadata from external source for symbol(s): {', '.join(missing)} "
            f"— 7D SI dimensional self-check remains unverified."
        )
        return "unverified", tuple(notes), dim_strings

    var_specs = {
        sym: VariableSpec(unit=dims_to_coherent_si_unit(resolved_dims[sym]))
        for sym in unique_syms
    }
    analysis = analyze_expression(equation, var_specs)
    if analysis.status == "OK" and analysis.dimensional_consistent:
        notes.append(
            f"7D rational SI dimensional self-check PASSED ({len(unique_syms)}/{len(unique_syms)} symbols verified)."
        )
        return "passed", tuple(notes), dim_strings

    err_summary = "; ".join(analysis.errors) if analysis.errors else f"status={analysis.status}"
    notes.append(f"7D rational SI dimensional self-check FAILED: {err_summary}")
    return "failed", tuple(notes), dim_strings


def _active_claims(statements: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Filter out deprecated Wikidata statements and order preferred statements ahead of normal ones."""
    preferred = [s for s in statements if s.get("rank") == "preferred"]
    normal = [s for s in statements if s.get("rank", "normal") == "normal"]
    return preferred + normal


def parse_wikidata_entity_to_law(
    qid: str,
    entity: Dict[str, Any],
    *,
    quantity_entities: Optional[Dict[str, Dict[str, Any]]] = None,
    codata: Optional[CodataRegistry] = None,
) -> Optional[ExternalLawCandidate]:
    """Convert a raw Wikidata entity JSON dict (with optional P9758 quantity entities) to ``ExternalLawCandidate``."""
    claims = entity.get("claims") or {}
    p2534_list = _active_claims(claims.get("P2534") or [])
    formulas: List[str] = []
    for stmt in p2534_list:
        dv = stmt.get("mainsnak", {}).get("datavalue", {}).get("value")
        if isinstance(dv, str) and dv.strip():
            formulas.append(dv.strip())
    if not formulas:
        return None

    label = str((entity.get("labels") or {}).get("en", {}).get("value") or qid)
    desc = str((entity.get("descriptions") or {}).get("en", {}).get("value") or "")
    rev_id = str(entity.get("lastrevid", ""))
    src_url = f"{WIKIDATA_ENTITY_BASE}{qid}"
    law_id = _slugify_law_id(label, qid)
    domain = _infer_domain(label, desc)

    # Extract P7235 symbols + P9758 quantity labels & P4020 ISQ dimensions (ignoring deprecated claims)
    raw_p7235_syms: List[str] = []
    sym_descs: Dict[str, str] = {}
    sym_dims: Dict[str, RationalDimVec] = {}
    q_map = quantity_entities or {}

    for stmt in _active_claims(claims.get("P7235") or []):
        sym_tex = stmt.get("mainsnak", {}).get("datavalue", {}).get("value")
        if not isinstance(sym_tex, str) or not sym_tex.strip():
            continue
        raw_p7235_syms.append(sym_tex.strip())
        norm_sym = normalize_latex_symbol(sym_tex)
        rep_q = None
        for q_snak in (stmt.get("qualifiers") or {}).get("P9758") or []:
            val = q_snak.get("datavalue", {}).get("value")
            if isinstance(val, dict) and isinstance(val.get("id"), str):
                rep_q = val["id"]
                break
        if norm_sym:
            if rep_q and rep_q in q_map:
                q_ent = q_map[rep_q]
                q_lbl = str((q_ent.get("labels") or {}).get("en", {}).get("value") or norm_sym)
                sym_descs[norm_sym] = q_lbl
                for d_stmt in _active_claims((q_ent.get("claims") or {}).get("P4020") or []):
                    d_tex = d_stmt.get("mainsnak", {}).get("datavalue", {}).get("value")
                    if isinstance(d_tex, str):
                        parsed_d = parse_isq_dimension(d_tex)
                        if parsed_d is not None:
                            sym_dims[norm_sym] = parsed_d
                            break
            elif norm_sym not in sym_descs:
                sym_descs[norm_sym] = norm_sym

    # Try each P2534 formula until one normalizes cleanly to supported algebra
    chosen = None
    first_unsupported = None
    for raw_tex in formulas:
        parsed = latex_equation_to_algebraic(raw_tex, known_latex_symbols=raw_p7235_syms)
        if parsed.supported:
            chosen = parsed
            break
        if first_unsupported is None:
            first_unsupported = parsed

    if chosen is None:
        assert first_unsupported is not None
        return ExternalLawCandidate(
            law_id=law_id,
            qid=qid,
            name=label,
            description=desc,
            domain=domain,
            canonical_equation="",
            alternate_equations=(),
            canonical_symbols=sym_descs,
            symbol_dimensions={k: str(v) for k, v in sym_dims.items()},
            raw_latex=first_unsupported.raw_latex,
            revision_id=rev_id,
            source_url=src_url,
            dimensional_self_check="unverified",
            dimensional_self_check_notes=(first_unsupported.unsupported_reason,),
            trust_tier="external_unsupported_non_algebraic",
            supported=False,
            unsupported_reason=first_unsupported.unsupported_reason,
        )

    final_sym_descs: Dict[str, str] = {}
    for sym in chosen.symbols:
        final_sym_descs[sym] = sym_descs.get(sym, sym)

    # Run deterministic 7D SI dimensional self-check on PRIMARY AND EVERY ALTERNATE equation!
    all_eqs_to_check = (chosen.equation,) + chosen.alternate_equations
    statuses: List[str] = []
    all_notes: List[str] = []
    merged_dim_strs: Dict[str, str] = {}
    for eq_i in all_eqs_to_check:
        st_i, notes_i, dims_i = self_check_equation_dimensions(eq_i, sym_dims, codata=codata)
        statuses.append(st_i)
        merged_dim_strs.update(dims_i)
        for n_txt in notes_i:
            if n_txt not in all_notes:
                all_notes.append(n_txt)

    if any(s == "failed" for s in statuses):
        check_status = "failed"
        trust_tier = "external_dimension_mismatch_rejected"
    elif all(s == "passed" for s in statuses):
        check_status = "passed"
        trust_tier = "external_dimensionally_verified"
    else:
        check_status = "unverified"
        trust_tier = "external_unverified_dimensions"

    return ExternalLawCandidate(
        law_id=law_id,
        qid=qid,
        name=label,
        description=desc,
        domain=domain,
        canonical_equation=chosen.equation,
        alternate_equations=chosen.alternate_equations,
        canonical_symbols=final_sym_descs,
        symbol_dimensions=merged_dim_strs,
        raw_latex=chosen.raw_latex,
        revision_id=rev_id,
        source_url=src_url,
        dimensional_self_check=check_status,
        dimensional_self_check_notes=tuple(all_notes),
        trust_tier=trust_tier,
        supported=True,
    )


class WikidataEquationSource:
    """Live + SHA-256 cached Wikidata physics/engineering equation resolver (CC0 1.0)."""

    def __init__(
        self,
        cache: Optional[SourceCache] = None,
        codata: Optional[CodataRegistry] = None,
    ) -> None:
        self._cache = cache or SourceCache()
        self._codata = codata or CodataRegistry(self._cache)

    def _normalize_query(self, query: str) -> Tuple[Optional[str], str]:
        q = query.strip()
        if q.lower().startswith("wikidata:"):
            q = q[9:].strip()
        if re.fullmatch(r"Q\d+", q, flags=re.IGNORECASE):
            return q.upper(), q.upper()
        phrase = q.replace("_", " ").replace("-", " ").strip()
        return None, phrase

    def _fetch_entities_batch(self, qids: Sequence[str], *, timeout: float = 15.0) -> Dict[str, Dict[str, Any]]:
        if not qids:
            return {}
        merged: Dict[str, Dict[str, Any]] = {}
        # Wikidata wbgetentities supports up to 50 IDs per request — chunk instead of truncating!
        for start in range(0, len(qids), 50):
            chunk = qids[start : start + 50]
            url = (
                f"{WIKIDATA_API_URL}?action=wbgetentities&format=json"
                f"&props=labels|descriptions|claims|info&languages=en&ids="
                + urllib.parse.quote("|".join(chunk))
            )
            data = fetch_url_json(url, timeout=timeout)
            merged.update(data.get("entities") or {})
        return merged

    def _search_qids(self, phrase: str, *, limit: int = 6, timeout: float = 15.0) -> List[str]:
        qids: List[str] = []
        # 1. Exact/prefix entity search via wbsearchentities
        url1 = (
            f"{WIKIDATA_API_URL}?action=wbsearchentities&language=en&format=json"
            f"&limit={limit}&search={urllib.parse.quote(phrase)}"
        )
        d1 = fetch_url_json(url1, timeout=timeout)
        for hit in d1.get("search") or []:
            qid = hit.get("id")
            if isinstance(qid, str) and qid not in qids:
                qids.append(qid)
        # 2. Also augment with MediaWiki srsearch (handles en-dash titles like 'Beer–Lambert law' or apostrophes)
        if len(qids) < limit:
            url2 = (
                f"{WIKIDATA_API_URL}?action=query&list=search&format=json"
                f"&srlimit={limit}&srsearch={urllib.parse.quote(phrase)}"
            )
            try:
                d2 = fetch_url_json(url2, timeout=timeout)
                for hit in (d2.get("query") or {}).get("search") or []:
                    title = hit.get("title", "")
                    if re.fullmatch(r"Q\d+", title) and title not in qids:
                        qids.append(title)
            except Exception:
                pass
        return qids[: limit * 2]

    def lookup(
        self,
        query: str,
        *,
        allow_online: bool = False,
        timeout: float = 15.0,
    ) -> Optional[ExternalLawCandidate]:
        """Resolve a physical/engineering law from Wikidata (cache-first, live when ``allow_online=True``)."""
        direct_qid, phrase = self._normalize_query(query)
        cache_key = direct_qid or phrase.lower()

        cached = self._cache.get_json("wikidata_laws", cache_key)
        if cached and isinstance(cached.get("payload"), dict):
            return ExternalLawCandidate.from_dict(cached["payload"])

        if not allow_online:
            return None

        self._codata.ensure_loaded(allow_online=False)
        qids = [direct_qid] if direct_qid else self._search_qids(phrase, limit=6, timeout=timeout)
        if not qids:
            return None

        entities = self._fetch_entities_batch(qids, timeout=timeout)
        # Filter to entities that actually have a P2534 defining formula
        formula_qids = [qid for qid in qids if "P2534" in (entities.get(qid, {}).get("claims") or {})]
        if not formula_qids:
            return None

        # Gather all P9758 quantity QIDs across candidate formula entities in ONE batch fetch
        qty_qids: List[str] = []
        for qid in formula_qids:
            for stmt in (entities[qid].get("claims") or {}).get("P7235") or []:
                for q_snak in (stmt.get("qualifiers") or {}).get("P9758") or []:
                    val = q_snak.get("datavalue", {}).get("value")
                    if isinstance(val, dict) and isinstance(val.get("id"), str):
                        if val["id"] not in qty_qids:
                            qty_qids.append(val["id"])
        qty_entities = self._fetch_entities_batch(qty_qids, timeout=timeout) if qty_qids else {}

        best_verified: Optional[ExternalLawCandidate] = None
        best_supported: Optional[ExternalLawCandidate] = None
        first_candidate: Optional[ExternalLawCandidate] = None
        for qid in formula_qids:
            cand = parse_wikidata_entity_to_law(
                qid,
                entities[qid],
                quantity_entities=qty_entities,
                codata=self._codata,
            )
            if cand is None:
                continue
            if first_candidate is None:
                first_candidate = cand
            if cand.supported:
                if cand.dimensional_self_check == "passed":
                    best_verified = cand
                    break
                if cand.dimensional_self_check != "failed" and best_supported is None:
                    best_supported = cand

        result = best_verified or best_supported or first_candidate
        if result is not None:
            payload = result.to_dict()
            self._cache.put_json(
                "wikidata_laws",
                cache_key,
                payload,
                source_url=result.source_url,
                source_version=f"rev:{result.revision_id}",
                raw_sha256=sha256_text(result.raw_latex),
            )
            # Also index by QID and slugified law_id so repeat lookups hit cache offline
            for alias_k in {result.qid, result.law_id}:
                if alias_k and alias_k != cache_key:
                    self._cache.put_json(
                        "wikidata_laws",
                        alias_k,
                        payload,
                        source_url=result.source_url,
                        source_version=f"rev:{result.revision_id}",
                        raw_sha256=sha256_text(result.raw_latex),
                    )
        return result

    def list_cached(self) -> List[ExternalLawCandidate]:
        entries = self._cache.list_namespace("wikidata_laws")
        seen: Dict[str, ExternalLawCandidate] = {}
        for env in entries.values():
            payload = env.get("payload")
            if isinstance(payload, dict) and payload.get("qid"):
                cand = ExternalLawCandidate.from_dict(payload)
                seen[cand.qid] = cand
        return list(seen.values())


__all__ = [
    "ExternalLawCandidate",
    "WIKIDATA_API_URL",
    "WIKIDATA_ENTITY_BASE",
    "WikidataEquationSource",
    "dims_to_coherent_si_unit",
    "parse_isq_dimension",
    "parse_wikidata_entity_to_law",
    "self_check_equation_dimensions",
]
