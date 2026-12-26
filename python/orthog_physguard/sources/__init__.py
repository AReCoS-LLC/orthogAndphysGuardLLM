# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Universal Authoritative Knowledge Sources for Orthog-PhysGuard.

Connects Orthog-PhysGuard to global, machine-readable sources of truth for
units, fundamental physical constants, and governing physics/engineering
equations so users are never limited to manually hardcoded lists:

  1. **BIPM 2022 SI Prefix Algebra** (built-in offline, 24 official SI prefixes)
  2. **NIST CODATA 2022** (US Gov public domain, 355 fundamental physical constants,
     bundled offline snapshot + live sync from ``physics.nist.gov``)
  3. **UCUM v2.3** (Regenstrief ``ucum-essence.xml``, 320 units + 24 prefixes +
     compositional algebraic unit compiler; live sync to local SHA-256 cache)
  4. **QUDT** (NASA/QUDT ``VOCAB_QUDT-UNITS-ALL.ttl``, CC-BY-4.0, 2,500+ semantic
     engineering units with exact 7D SI dimension vectors; live sync to local cache)
  5. **Wikidata Knowledge Graph** (CC0 1.0, ``P2534`` defining formula + ``P7235``/``P9758``
     symbols + ``P4020`` ISQ dimensions, automatically self-verified by Orthog-PhysGuard's
     own 7D rational SI engine before trust!)
  6. **TheorIA Dataset** (optional live/cached theoretical physics JSON entries)
  7. **Custom JSON Knowledge Packs** (organization/handbook/standard packs)

All network calls are strictly opt-in (``allow_external_lookup=True`` or explicit
``lookup_*`` / ``sync_sources`` calls) and blocked automatically when
``ORTHOG_PHYSGUARD_OFFLINE=1`` is set.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from ..units import UnitResolution, parse_unit, register_unit_resolver, resolve_unit
from .cache import (
    DEFAULT_TIMEOUT_SEC,
    ExternalFetchError,
    OfflineModeError,
    SourceCache,
    get_cache_dir,
    is_offline_mode,
)
from .codata import (
    BUNDLED_CODATA_PATH,
    CODATA_SYMBOL_ALIASES,
    CodataRegistry,
    NIST_CODATA_URL,
    PhysicalConstant,
    parse_codata_ascii,
)
from .custom_pack import load_knowledge_pack
from .latex_parser import (
    LatexParseResult,
    latex_equation_to_algebraic,
    normalize_latex_symbol,
)
from .qudt import (
    QUDT_UNITS_TTL_URL,
    QudtRegistry,
    QudtUnitRecord,
    parse_qudt_dimension_vector,
    parse_qudt_units_ttl,
)
from .theoria import (
    THEORIA_RAW_BASE,
    TheoriaEquationSource,
    parse_theoria_entry,
)
from .ucum import (
    UCUM_ESSENCE_URL,
    UcumRegistry,
    UcumUnitRecord,
    parse_ucum_essence_xml,
)
from .wikidata import (
    ExternalLawCandidate,
    WIKIDATA_API_URL,
    WIKIDATA_ENTITY_BASE,
    WikidataEquationSource,
    dims_to_coherent_si_unit,
    parse_isq_dimension,
    parse_wikidata_entity_to_law,
    self_check_equation_dimensions,
)


class KnowledgeHub:
    """Unified layered resolver across curated core, local caches, and live global sources."""

    def __init__(self, cache_dir: Optional[Path] = None) -> None:
        self.cache = SourceCache(cache_dir)
        self.codata = CodataRegistry(self.cache)
        self.ucum = UcumRegistry(self.cache)
        self.qudt = QudtRegistry(self.cache)
        self.wikidata = WikidataEquationSource(self.cache, codata=self.codata, ucum=self.ucum)
        self.theoria = TheoriaEquationSource(self.cache)
        self._installed_unit_hook = False

    def install_unit_resolver_hook(self) -> None:
        """Connect cached/live UCUM & QUDT registries seamlessly into ``orthog_physguard.units.parse_unit``."""
        if self._installed_unit_hook:
            return

        def _resolver(symbol: str, allow_online: bool) -> Optional[UnitResolution]:
            # Check UCUM first (handles exact compositional expressions & standard codes), then QUDT
            try:
                u_res = self.ucum.resolve(symbol, allow_online=allow_online)
                if u_res is not None:
                    return u_res
            except ValueError:
                # Propagate explicit non-linear UCUM refusal (e.g. 'dB', 'Np', '[pH]') honestly!
                raise
            except (OfflineModeError, ExternalFetchError):
                pass
            try:
                q_res = self.qudt.resolve(symbol, allow_online=allow_online)
                if q_res is not None:
                    return q_res
            except ValueError:
                raise
            except (OfflineModeError, ExternalFetchError):
                pass
            return None

        register_unit_resolver(_resolver)
        self._installed_unit_hook = True

    def lookup_unit(self, unit_str: str, *, allow_online: bool = False) -> Optional[UnitResolution]:
        """Resolve any unit across Core -> BIPM SI Prefixes -> Cached/Live UCUM & QUDT."""
        self.install_unit_resolver_hook()
        effective_online = allow_online and not is_offline_mode()
        try:
            return resolve_unit(unit_str, allow_external_lookup=effective_online)
        except ValueError:
            # Explicit UCUM/QUDT fallback (e.g. English name lookup like 'Darcy' or 'poise')
            # Non-linear UCUM/QUDT ValueErrors propagate; network/offline errors fail soft so callers can still check CODATA.
            try:
                u = self.ucum.resolve(unit_str, allow_online=effective_online)
                if u is not None:
                    return u
            except (OfflineModeError, ExternalFetchError):
                pass
            try:
                return self.qudt.resolve(unit_str, allow_online=effective_online)
            except (OfflineModeError, ExternalFetchError):
                return None

    def lookup_constant(self, query: str, *, allow_online: bool = False) -> Optional[PhysicalConstant]:
        """Look up a fundamental physical constant from NIST CODATA 2022 (355 constants)."""
        effective_online = allow_online and not is_offline_mode()
        try:
            return self.codata.lookup(query, allow_online=effective_online)
        except (OfflineModeError, ExternalFetchError):
            return None

    def lookup_unit_or_constant(
        self,
        query: str,
        *,
        allow_online: bool = False,
    ) -> Dict[str, Any]:
        """Unified lookup returning exact 7D SI unit resolution and/or NIST CODATA constant metadata.

        Always resolves offline core/BIPM/cached UCUM & QUDT and bundled NIST CODATA 2022 FIRST
        so bundled constants (e.g. ``sigma_SB``, ``c``) never trigger network downloads or crash
        when ``ORTHOG_PHYSGUARD_OFFLINE=1`` is active.
        """
        q = query.strip()
        unit_res: Optional[Dict[str, Any]] = None
        unit_error: Optional[str] = None
        try:
            ur = self.lookup_unit(q, allow_online=False)
            if ur is not None:
                unit_res = ur.to_dict()
        except ValueError as exc:
            unit_error = str(exc)

        const = self.lookup_constant(q, allow_online=False)
        const_res = const.to_dict() if const is not None else None

        # Only attempt live online sync when nothing matched offline, no explicit non-linear unit refusal occurred,
        # and online lookup is both requested and permitted.
        if unit_res is None and const_res is None and unit_error is None and allow_online and not is_offline_mode():
            try:
                ur_live = self.lookup_unit(q, allow_online=True)
                if ur_live is not None:
                    unit_res = ur_live.to_dict()
            except ValueError as exc:
                unit_error = str(exc)
            if const_res is None:
                c_live = self.lookup_constant(q, allow_online=True)
                if c_live is not None:
                    const_res = c_live.to_dict()

        found = (unit_res is not None) or (const_res is not None)
        return {
            "query": q,
            "found": found,
            "unit": unit_res,
            "constant": const_res,
            "unit_error": unit_error,
            "allow_online": allow_online,
            "offline_mode": is_offline_mode(),
        }

    def lookup_law(
        self,
        query: str,
        *,
        allow_online: bool = False,
        sources: Optional[Sequence[str]] = None,
        timeout: float = DEFAULT_TIMEOUT_SEC,
    ) -> Optional[ExternalLawCandidate]:
        """Resolve a governing law across Curated Core -> Cached Packs -> Wikidata -> TheorIA."""
        from ..law_verifier import GOVERNING_LAWS

        q = query.strip()
        if not q:
            return None
        enabled = [s.strip().lower() for s in (sources or ("curated_core", "wikidata", "theoria"))]

        # 1. Exact or normalized match in curated/registered GOVERNING_LAWS
        if "curated_core" in enabled:
            q_slug = q.lower().replace(" ", "_").replace("-", "_")
            law = GOVERNING_LAWS.get(q) or GOVERNING_LAWS.get(q_slug)
            if law is None:
                # Check case-insensitive name match
                ql = q.lower()
                for cand_law in GOVERNING_LAWS.values():
                    if cand_law.name.lower() == ql:
                        law = cand_law
                        break
            if law is not None:
                return ExternalLawCandidate(
                    law_id=law.law_id,
                    qid=law.source_id or law.law_id,
                    name=law.name,
                    description=law.name,
                    domain=law.domain,
                    canonical_equation=law.canonical_equation,
                    alternate_equations=law.alternate_equations,
                    canonical_symbols=dict(law.canonical_symbols),
                    symbol_dimensions=dict(law.symbol_dimensions),
                    raw_latex=law.raw_latex,
                    revision_id=law.revision_id,
                    source_url=law.source_url,
                    dimensional_self_check=law.dimensional_self_check,
                    trust_tier=law.trust_tier,
                    supported=True,
                    source=law.source,
                    positive_symbols=law.positive_symbols,
                )

        # Explicit source prefixes (e.g. 'theoria:...' or 'wikidata:Q83152')
        if q.lower().startswith("theoria:"):
            return self.theoria.lookup(q, allow_online=allow_online, timeout=timeout)
        if q.lower().startswith("wikidata:"):
            return self.wikidata.lookup(q, allow_online=allow_online, timeout=timeout)

        # 2. Wikidata Knowledge Graph (cache first, live if allow_online=True)
        if "wikidata" in enabled:
            wd = self.wikidata.lookup(q, allow_online=allow_online, timeout=timeout)
            if wd is not None:
                return wd

        # 3. TheorIA Dataset (cache first, live if allow_online=True)
        if "theoria" in enabled:
            th = self.theoria.lookup(q, allow_online=allow_online, timeout=timeout)
            if th is not None:
                return th

        return None

    def sync_sources(
        self,
        sources: Sequence[str] = ("codata", "ucum", "qudt"),
        *,
        custom_packs: Sequence[Union[str, Path]] = (),
        timeout: float = 30.0,
    ) -> Dict[str, Any]:
        """Download & verify local SHA-256 caches for authoritative standards and optional custom packs."""
        results: Dict[str, Any] = {}
        errors: Dict[str, str] = {}
        for src in sources:
            key = src.strip().lower()
            try:
                if key == "codata":
                    results["codata"] = self.codata.sync(timeout=timeout)
                elif key == "ucum":
                    results["ucum"] = self.ucum.sync(timeout=timeout)
                elif key == "qudt":
                    results["qudt"] = self.qudt.sync(timeout=timeout)
                else:
                    errors[key] = f"Unknown syncable standard source '{src}'. Choose from: codata, ucum, qudt."
            except Exception as exc:
                errors[key] = str(exc)

        pack_results: List[Dict[str, Any]] = []
        for p in custom_packs:
            try:
                pack_results.append(load_knowledge_pack(p, register=True, timeout=timeout))
            except Exception as exc:
                errors[f"pack:{p}"] = str(exc)

        self.install_unit_resolver_hook()
        return {
            "synced": results,
            "custom_packs": pack_results,
            "errors": errors,
            "cache_dir": str(self.cache.root),
            "offline_mode": is_offline_mode(),
        }

    def status(self) -> Dict[str, Any]:
        """Return live status of all connected knowledge sources & cached artifacts."""
        from ..law_verifier import GOVERNING_LAWS
        from ..units import ATOMIC_UNITS, DYNAMIC_UNITS, SI_PREFIXES

        self.codata.ensure_loaded(allow_online=False)
        self.ucum.ensure_loaded(allow_online=False)
        self.qudt.ensure_loaded(allow_online=False)
        wd_cached = self.wikidata.list_cached()
        return {
            "cache_dir": str(self.cache.root),
            "offline_mode": is_offline_mode(),
            "built_in": {
                "atomic_units": len(ATOMIC_UNITS),
                "bipm_si_prefixes": len(SI_PREFIXES),
                "curated_governing_laws": len(GOVERNING_LAWS),
                "dynamic_units": len(DYNAMIC_UNITS),
            },
            "external_sources": {
                "nist_codata_2022": {
                    "loaded": self.codata.count > 0,
                    "constants_count": self.codata.count,
                    "url": NIST_CODATA_URL,
                    "license": "US Government Public Domain",
                },
                "ucum": {
                    "cached": self.ucum.count > 0,
                    "version": self.ucum.version,
                    "units_count": self.ucum.count,
                    "url": UCUM_ESSENCE_URL,
                    "license": "Regenstrief UCUM License (synced on demand to user cache)",
                },
                "qudt": {
                    "cached": self.qudt.count > 0,
                    "units_count": self.qudt.count,
                    "url": QUDT_UNITS_TTL_URL,
                    "license": "CC-BY-4.0",
                },
                "wikidata": {
                    "cached_laws_count": len(wd_cached),
                    "api_url": WIKIDATA_API_URL,
                    "license": "CC0 1.0 Public Domain",
                },
                "theoria": {
                    "base_url": THEORIA_RAW_BASE,
                    "license": "Optional live connector (not bundled)",
                },
            },
        }


_DEFAULT_HUB: Optional[KnowledgeHub] = None


def get_default_hub() -> KnowledgeHub:
    """Return the process-wide singleton ``KnowledgeHub`` (lazy-initialized, zero network calls)."""
    global _DEFAULT_HUB
    if _DEFAULT_HUB is None:
        _DEFAULT_HUB = KnowledgeHub()
        _DEFAULT_HUB.install_unit_resolver_hook()
    return _DEFAULT_HUB


__all__ = [
    "BUNDLED_CODATA_PATH",
    "CODATA_SYMBOL_ALIASES",
    "CodataRegistry",
    "DEFAULT_TIMEOUT_SEC",
    "ExternalFetchError",
    "ExternalLawCandidate",
    "KnowledgeHub",
    "LatexParseResult",
    "NIST_CODATA_URL",
    "OfflineModeError",
    "PhysicalConstant",
    "QUDT_UNITS_TTL_URL",
    "QudtRegistry",
    "QudtUnitRecord",
    "SourceCache",
    "THEORIA_RAW_BASE",
    "TheoriaEquationSource",
    "UCUM_ESSENCE_URL",
    "UcumRegistry",
    "UcumUnitRecord",
    "WIKIDATA_API_URL",
    "WIKIDATA_ENTITY_BASE",
    "WikidataEquationSource",
    "dims_to_coherent_si_unit",
    "get_cache_dir",
    "get_default_hub",
    "is_offline_mode",
    "latex_equation_to_algebraic",
    "load_knowledge_pack",
    "normalize_latex_symbol",
    "parse_codata_ascii",
    "parse_isq_dimension",
    "parse_qudt_dimension_vector",
    "parse_qudt_units_ttl",
    "parse_theoria_entry",
    "parse_ucum_essence_xml",
    "parse_wikidata_entity_to_law",
    "self_check_equation_dimensions",
]
