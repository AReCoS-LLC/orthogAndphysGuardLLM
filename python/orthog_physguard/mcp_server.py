# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Zero-Dependency Model Context Protocol (MCP) stdio Server for Orthog-PhysGuard.

Works out-of-the-box with:
  - Claude Desktop & Claude Code
  - Google Antigravity & Gemini CLI
  - OpenAI Codex CLI (plus Cursor / VS Code Copilot)

Run directly over stdio:
    python -m orthog_physguard mcp
"""

from __future__ import annotations

import json
import re
import sys
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

from . import __version__
from .batch import load_custom_rules, verify_batch
from .domains import DOMAIN_REGISTRY, get_ruleset_manifest
from .expr_engine import SUPPORTED_FUNCTIONS
from .gate import run_physics_gate, verify_document_text, verify_equation_chain
from .law_verifier import GOVERNING_LAWS, list_governing_laws, verify_governing_law
from .role_binding import OrthogonalStructureStore, RoleSlotConstraint
from .sources import get_default_hub
from .units import ATOMIC_UNITS, SI_PREFIXES
from .verifier import verify_engineering_answer

SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = "2024-11-05"

MCP_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "verify_engineering_equation",
        "description": (
            "Deterministically verify an algebraic engineering equation across four separated stages: "
            "(1) syntax, (2) exact 7D rational SI dimensions, unit scales, gauge pressure & affine temperatures, "
            "(3) independent SI numerical recomputation (gated strictly on dimensional validity), and "
            "(4) pluggable domain physics laws (thermo_hvac, mechanics_structures, electrical_circuits, fluid_systems) "
            "plus optional Clifford Cl(N,0) AST component-role swap detection."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["equation", "variables"],
            "properties": {
                "equation": {
                    "type": "string",
                    "description": "Algebraic equation, e.g. 'Q_dot = h_conv * A_area * (T1 - T2)' or 'M_wall = F_tip * L_beam'.",
                },
                "variables": {
                    "type": "object",
                    "description": (
                        "Map from variable symbol to unit string (e.g. 'W') or object "
                        "{'unit': 'W', 'value': 5000.0, 'description': '...'}. Undefined symbols return MISSING_DEFINITIONS."
                    ),
                },
                "domain": {
                    "type": "string",
                    "default": "thermo_hvac",
                    "description": (
                        "Engineering domain rule package to evaluate: thermo_hvac | mechanics_structures | "
                        "electrical_circuits | fluid_systems (or custom registered domain)."
                    ),
                },
                "assumptions": {
                    "type": "object",
                    "description": "Optional explicit physical assumptions (e.g. {'flow_arrangement': 'counterflow', 'refrigerant': 'R410A'}).",
                },
                "custom_rules": {
                    "type": "array",
                    "description": "Optional list of declarative JSON custom rules ({rule_id, lhs, operator, rhs, description?, rel_tol?}).",
                    "items": {"type": "object"},
                },
                "role_bindings": {
                    "type": "array",
                    "description": (
                        "Optional Clifford Cl(N,0) component-role bindings to catch same-unit variable swaps: "
                        "[{'component': 'beam_tip', 'role': 'force', 'symbol': 'F_tip', 'unit': 'N', 'value_si': 4000.0}, ...]."
                    ),
                    "items": {"type": "object"},
                },
                "role_slot_constraints": {
                    "type": "array",
                    "description": (
                        "Optional AST-level positional/relational role constraints: "
                        "[{'component': 'beam_tip', 'role': 'force', 'position': 'paired_with', 'partner_role': ['beam', 'length']}]."
                    ),
                    "items": {"type": "object"},
                },
                "rel_tol": {
                    "type": "number",
                    "default": 0.001,
                    "description": "Relative numerical tolerance (default 1e-3).",
                },
                "governing_law": {
                    "type": "string",
                    "description": (
                        "Optional canonical Stage-5 governing law ID (e.g. 'newton_second_law', 'kinetic_energy', "
                        "'bernoulli_steady', 'counterflow_lmtd') for exact symbolic equivalence & term-defect checking."
                    ),
                },
                "law_symbol_map": {
                    "type": "object",
                    "description": (
                        "Optional mapping {user_symbol: canonical_symbol} for unfamiliar variable names "
                        "when 'governing_law' is supplied."
                    ),
                },
                "allow_external_lookup": {
                    "type": "boolean",
                    "default": False,
                    "description": (
                        "When true, resolves un-hardcoded units (UCUM/QUDT) and governing laws (Wikidata P2534/P7235/P4020, "
                        "TheorIA) on demand with automatic 7D SI dimensional self-verification and SHA-256 caching."
                    ),
                },
            },
        },
    },
    {
        "name": "verify_governing_law",
        "description": (
            "Stage 5 exact symbolic verification of an equation (even with zero numeric values) against a canonical "
            "first-principles governing law via SymPy exact rational algebra. Accepts valid algebraic rearrangements "
            "and unfamiliar symbol aliases (via symbol_map or Clifford Cl(N,0) role_bindings) while pinpointing "
            "constant-factor, sign-inversion, missing-term, spurious-term, and functional-form/exponent defects. "
            "Set allow_external_lookup=true to verify against un-hardcoded equations resolved from Wikidata/TheorIA."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["equation", "law_id"],
            "properties": {
                "equation": {
                    "type": "string",
                    "description": "Proposed algebraic equation (e.g. 'a = F / m' or 'KE = m * v^2').",
                },
                "law_id": {
                    "type": "string",
                    "description": (
                        "Canonical governing law ID (e.g. 'kinetic_energy', 'euler_buckling', 'bernoulli_steady') "
                        "or external law name / Wikidata QID (e.g. \"Coulomb's law\", 'Q83152', 'Snell\\'s law') when allow_external_lookup=true."
                    ),
                },
                "symbol_map": {
                    "type": "object",
                    "description": "Optional mapping {user_symbol: canonical_symbol} for unfamiliar symbol aliases.",
                },
                "role_bindings": {
                    "type": "array",
                    "description": (
                        "Optional Clifford Cl(N,0) component-role bindings [{component, role, symbol, unit, value_si?}] "
                        "for automatic injective role-based symbol matching."
                    ),
                    "items": {"type": "object"},
                },
                "allow_external_lookup": {
                    "type": "boolean",
                    "default": False,
                    "description": "Resolve un-hardcoded laws on demand from Wikidata/TheorIA with 7D SI dimensional self-check.",
                },
            },
        },
    },
    {
        "name": "verify_role_bindings",
        "description": (
            "Bind engineering assembly components and roles in Euclidean Clifford Cl(N,0) orthogonal subspaces "
            "(exact 0.00e+00 L2 recovery error) and verify an equation's AST to catch swapped same-unit "
            "component variables (e.g. F_bolt [N] vs F_tip [N], Q_cond [W] vs Q_evap [W]) that dimensional checking misses."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["equation", "bindings"],
            "properties": {
                "equation": {
                    "type": "string",
                    "description": "Equation to audit for component-role assignment swaps.",
                },
                "bindings": {
                    "type": "array",
                    "description": "List of {component, role, symbol, unit, value_si?} objects.",
                    "items": {
                        "type": "object",
                        "required": ["component", "role", "symbol", "unit"],
                        "properties": {
                            "component": {"type": "string"},
                            "role": {"type": "string"},
                            "symbol": {"type": "string"},
                            "unit": {"type": "string"},
                            "value_si": {"type": "number"},
                        },
                    },
                },
                "role_slot_constraints": {
                    "type": "array",
                    "description": (
                        "List of AST role constraints: {component, role, position, partner_role?} where position is "
                        "any | lhs | rhs | numerator | denominator | paired_with | positive_term | negative_term."
                    ),
                    "items": {"type": "object"},
                },
                "required_roles": {
                    "type": "array",
                    "description": "Optional list of [component, role] pairs required in the equation.",
                    "items": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    },
    {
        "name": "verify_engineering_batch",
        "description": (
            "Verify a batch of engineering equations and emit a reviewable audit summary with status counts "
            "(VERIFIED, ERROR_DETECTED, DIMENSIONALLY_CONSISTENT_UNVERIFIED, MISSING_DEFINITIONS, UNSUPPORTED_EXPRESSION)."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["items"],
            "properties": {
                "items": {
                    "type": "array",
                    "description": "List of {id?, equation, variables, domain?, assumptions?} verification requests.",
                    "items": {"type": "object"},
                },
                "default_domain": {
                    "type": "string",
                    "default": "thermo_hvac",
                },
                "custom_rules": {
                    "type": "array",
                    "items": {"type": "object"},
                },
            },
        },
    },
    {
        "name": "verify_equation_chain",
        "description": (
            "Verify a coupled multi-step engineering derivation (Step 1 -> Step 2 -> ... -> Step M), "
            "automatically propagating verified LHS SI outputs into downstream steps, checking numeric "
            "handoff consistency, and flagging downstream equations blocked by upstream defects."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["steps"],
            "properties": {
                "steps": {
                    "type": "array",
                    "description": "Ordered list of {id?, equation, domain?, variables?, assumptions?, governing_law?, role_bindings?, role_slot_constraints?}.",
                    "items": {"type": "object"},
                },
                "shared_variables": {
                    "type": "object",
                    "description": "Shared variable registry inherited by every step in the chain.",
                },
                "default_domain": {"type": "string", "default": "thermo_hvac"},
                "rel_tol": {"type": "number", "default": 0.001},
            },
        },
    },
    {
        "name": "verify_code_or_document",
        "description": (
            "Audit inline `physguard:` annotated engineering equations directly inside Python (.py), "
            "MATLAB (.m), C/C++, LaTeX (.tex), or Markdown (.md) text or file paths, returning exact "
            "line-by-line gate verdicts and optional SARIF 2.1.0 diagnostics."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Source code, Markdown, or LaTeX text containing inline `physguard:` annotations."},
                "filename": {"type": "string", "default": "<document>", "description": "Filename hint (e.g. 'hx_model.py' or 'paper.tex') for comment/LaTeX parsing."},
                "paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of file or directory paths to scan directly from disk instead of inline text.",
                },
                "strict": {"type": "boolean", "default": False, "description": "Also block on DIMENSIONALLY_CONSISTENT_UNVERIFIED equations."},
            },
        },
    },
    {
        "name": "list_domains_and_units",
        "description": (
            "List all installed Orthog-PhysGuard engineering domain packages, available physics rules, "
            "supported algebraic functions, BIPM 2022 SI prefixes, recognized SI/gauge/affine units, "
            "and connected authoritative external knowledge sources (NIST CODATA 2022, UCUM, QUDT, Wikidata)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "lookup_governing_law",
        "description": (
            "Search and resolve ANY physics or engineering governing equation across Orthog-PhysGuard's "
            "curated core, local caches, Wikidata (CC0 P2534 defining formula + P7235/P9758 symbols + "
            "P4020 ISQ dimensions), and TheorIA, automatically running Orthog-PhysGuard's 7D rational SI "
            "dimensional self-check and returning full source provenance."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["query"],
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Law name, slug, or Wikidata QID (e.g. \"Coulomb's law\", 'Q83152', \"Snell's law\", 'tsiolkovsky rocket equation', 'arrhenius equation').",
                },
                "allow_online": {
                    "type": "boolean",
                    "default": True,
                    "description": "Allow live HTTPS lookup when not already cached locally (respects ORTHOG_PHYSGUARD_OFFLINE=1).",
                },
                "sources": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional source priority list (default: ['curated_core', 'wikidata', 'theoria']).",
                },
            },
        },
    },
    {
        "name": "lookup_unit_or_constant",
        "description": (
            "Resolve ANY physical unit (BIPM 2022 SI prefixes, UCUM v2.3 compositional expressions like "
            "'[Btu_IT]/h' or 'mm[Hg]', QUDT 2,800+ semantic units like 'DARCY' or 'W-PER-M2-K') or "
            "NIST CODATA 2022 fundamental physical constant (355 constants, e.g. 'c', 'h', 'k_B', 'R_u', "
            "'sigma_SB', 'eps_0', 'mu_0', 'G', 'e_charge', 'Avogadro constant') into exact 7D SI dimensions and values."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["query"],
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Unit expression or physical constant name/alias (e.g. 'nm', 'MeV', '[Btu_IT]/h', 'DARCY', 'sigma_SB', 'eps_0').",
                },
                "allow_online": {
                    "type": "boolean",
                    "default": True,
                    "description": "Sync UCUM/QUDT/CODATA live if not already cached locally (respects ORTHOG_PHYSGUARD_OFFLINE=1).",
                },
            },
        },
    },
    {
        "name": "sync_knowledge_sources",
        "description": (
            "Download, compile, and SHA-256 cache authoritative metrology standards (NIST CODATA 2022, "
            "UCUM v2.3 XML, QUDT Units Turtle) or load custom organization JSON knowledge packs for offline use."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "sources": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": ["codata", "ucum", "qudt"],
                    "description": "List of standard sources to sync: 'codata', 'ucum', 'qudt'.",
                },
                "custom_packs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of local JSON file paths or HTTPS URLs for custom unit/law packs.",
                },
            },
        },
    },
]


def _build_store_and_constraints(
    bindings: Optional[List[Dict[str, Any]]],
    raw_constraints: Optional[List[Dict[str, Any]]],
) -> Tuple[Optional[OrthogonalStructureStore], Optional[List[RoleSlotConstraint]]]:
    store: Optional[OrthogonalStructureStore] = None
    if bindings:
        store = OrthogonalStructureStore()
        for b in bindings:
            store.bind(
                str(b["component"]),
                str(b["role"]),
                str(b["symbol"]),
                str(b["unit"]),
                float(b["value_si"]) if b.get("value_si") is not None else None,
            )
        store.build_superposition()

    constraints: Optional[List[RoleSlotConstraint]] = None
    if raw_constraints:
        constraints = []
        for c in raw_constraints:
            pr = c.get("partner_role")
            partner = (str(pr[0]), str(pr[1])) if isinstance(pr, (list, tuple)) and len(pr) == 2 else None
            constraints.append(
                RoleSlotConstraint(
                    component=str(c["component"]),
                    role=str(c["role"]),
                    position=str(c.get("position", "any")),
                    partner_role=partner,
                )
            )
    return store, constraints


def _call_tool(name: str, arguments: Dict[str, Any]) -> Tuple[Dict[str, Any], str, bool]:
    if name == "list_domains_and_units":
        domains = {
            dname: {
                "description": pkg.description,
                "default_assumptions": pkg.default_assumptions,
                "available_rules": list(pkg.available_rules),
            }
            for dname, pkg in DOMAIN_REGISTRY.items()
        }
        manifest = get_ruleset_manifest()
        hub = get_default_hub()
        data = {
            "version": __version__,
            "ruleset_version": manifest["ruleset_version"],
            "ruleset_sha256": manifest["ruleset_sha256"],
            "domains": domains,
            "supported_functions": sorted(SUPPORTED_FUNCTIONS),
            "sample_units": sorted(ATOMIC_UNITS.keys())[:45],
            "total_atomic_units": len(ATOMIC_UNITS),
            "bipm_si_prefixes": sorted(SI_PREFIXES.keys()),
            "governing_laws_count": len(GOVERNING_LAWS),
            "governing_laws": [law.law_id for law in list_governing_laws()],
            "knowledge_sources": hub.status(),
        }
        return data, json.dumps(data, indent=2), False

    if name == "lookup_governing_law":
        query = str(arguments.get("query", "")).strip()
        if not query:
            err = {"error": "Field 'query' is required."}
            return err, json.dumps(err), True
        hub = get_default_hub()
        cand = hub.lookup_law(
            query,
            allow_online=bool(arguments.get("allow_online", True)),
            sources=arguments.get("sources"),
        )
        if cand is None:
            data = {"query": query, "found": False, "law": None}
        else:
            data = {"query": query, "found": True, "law": cand.to_dict()}
        return data, json.dumps(data, indent=2), False

    if name == "lookup_unit_or_constant":
        query = str(arguments.get("query", "")).strip()
        if not query:
            err = {"error": "Field 'query' is required."}
            return err, json.dumps(err), True
        hub = get_default_hub()
        data = hub.lookup_unit_or_constant(query, allow_online=bool(arguments.get("allow_online", True)))
        return data, json.dumps(data, indent=2), False

    if name == "sync_knowledge_sources":
        hub = get_default_hub()
        sources_arg = arguments.get("sources")
        sources_list = list(sources_arg) if isinstance(sources_arg, list) else ["codata", "ucum", "qudt"]
        packs_arg = arguments.get("custom_packs")
        packs_list = list(packs_arg) if isinstance(packs_arg, list) else []
        data = hub.sync_sources(sources_list, custom_packs=packs_list)
        return data, json.dumps(data, indent=2), False

    if name == "verify_governing_law":
        if "equation" not in arguments or "law_id" not in arguments:
            err = {"error": "Both 'equation' and 'law_id' are required."}
            return err, json.dumps(err), True
        store, _ = _build_store_and_constraints(arguments.get("role_bindings"), None)
        res = verify_governing_law(
            str(arguments["equation"]),
            str(arguments["law_id"]),
            symbol_map=arguments.get("symbol_map"),
            orthogonal_store=store,
            allow_external_lookup=bool(arguments.get("allow_external_lookup", False)),
        )
        data = res.to_dict()
        return data, json.dumps(data, indent=2), False

    if name == "verify_engineering_equation":
        if "equation" not in arguments or "variables" not in arguments:
            err = {"error": "Both 'equation' and 'variables' are required."}
            return err, json.dumps(err), True
        assumptions = dict(arguments.get("assumptions") or {})
        store, constraints = _build_store_and_constraints(
            arguments.get("role_bindings"),
            arguments.get("role_slot_constraints"),
        )
        if store is not None:
            assumptions["orthogonal_store"] = store
        crules = load_custom_rules(arguments["custom_rules"]) if arguments.get("custom_rules") else None
        rep = verify_engineering_answer(
            str(arguments["equation"]),
            arguments["variables"],
            assumptions=assumptions,
            domain=str(arguments.get("domain", "thermo_hvac")),
            rel_tol=arguments.get("rel_tol"),
            custom_rules=crules,
            role_slot_constraints=constraints,
            governing_law=arguments.get("governing_law"),
            law_symbol_map=arguments.get("law_symbol_map"),
            allow_external_lookup=bool(arguments.get("allow_external_lookup", False)),
        )
        data = rep.to_dict()
        text = rep.to_markdown() + "\n\n```json\n" + rep.to_json() + "\n```"
        return data, text, False

    if name == "verify_role_bindings":
        if "equation" not in arguments or not arguments.get("bindings"):
            err = {"error": "Fields 'equation' and non-empty 'bindings' are required."}
            return err, json.dumps(err), True
        store, constraints = _build_store_and_constraints(
            arguments["bindings"],
            arguments.get("role_slot_constraints"),
        )
        assert store is not None
        recoveries = []
        max_l2 = 0.0
        for b in arguments["bindings"]:
            rec = store.query(str(b["component"]), str(b["role"]))
            max_l2 = max(max_l2, rec.l2_error)
            recoveries.append(
                {
                    "component": rec.component,
                    "role": rec.role,
                    "expected_symbol": rec.expected_symbol,
                    "recovered_symbol": rec.recovered_symbol,
                    "exact_symbol_match": rec.exact_symbol_match,
                    "l2_error": rec.l2_error,
                    "max_crosstalk": rec.max_crosstalk_interference,
                    "unit": rec.unit,
                }
            )
        if constraints:
            passed, errors = store.verify_equation_role_tree(str(arguments["equation"]), constraints)
            verification_scope = "full_ast_role_tree"
            status = "VERIFIED" if passed else "ERROR_DETECTED"
            ast_positions_verified = True
            unverified_aspects: List[str] = []
        else:
            used_syms = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", str(arguments["equation"]))
            req_roles = arguments.get("required_roles")
            ast_positions_verified = False
            if req_roles:
                role_tuples = [(str(r[0]), str(r[1])) for r in req_roles]
                presence_ok, errors = store.verify_equation_roles(used_syms, role_tuples)
                verification_scope = "required_roles_presence_only"
                if not presence_ok:
                    passed = False
                    status = "ERROR_DETECTED"
                    unverified_aspects = [
                        "AST positions (lhs/rhs/numerator/denominator/paired_with/sign) were not checked because role_slot_constraints were omitted."
                    ]
                else:
                    # Presence alone cannot catch swaps when both same-unit variables appear in the equation;
                    # never emit an unrestricted VERIFIED status without explicit AST role_slot_constraints.
                    passed = False
                    status = "PARTIAL_VERIFICATION"
                    unverified_aspects = [
                        "Only symbol presence for required_roles was checked; AST structural positions "
                        "(lhs, rhs, numerator, denominator, paired_with, positive_term, negative_term) were NOT verified. "
                        "Supply explicit role_slot_constraints for full AST role verification."
                    ]
            else:
                # Never silently default to checking only bindings[:1] and emitting VERIFIED!
                all_role_tuples = [(str(b["component"]), str(b["role"])) for b in arguments["bindings"]]
                _, all_errs = store.verify_equation_roles(used_syms, all_role_tuples)
                swap_errors = [e for e in all_errs if "same-unit swap" in e]
                verification_scope = "unspecified_role_requirements"
                passed = False
                if swap_errors:
                    errors = swap_errors
                    status = "ERROR_DETECTED"
                    unverified_aspects = [
                        "Neither role_slot_constraints nor required_roles were provided; same-unit swap anomalies were flagged, "
                        "and full AST role verification requires explicit role_slot_constraints."
                    ]
                else:
                    errors = []
                    status = "PARTIAL_VERIFICATION"
                    unverified_aspects = [
                        "Neither role_slot_constraints nor required_roles were provided. All Clifford Cl(N,0) bindings were "
                        "recovered with exact 0.00e+00 L2 error, but equation role assignments CANNOT be certified as VERIFIED "
                        "without explicit role_slot_constraints (full AST check) or required_roles."
                    ]

        data = {
            "equation": str(arguments["equation"]),
            "passed": bool(passed),
            "status": status,
            "verification_scope": verification_scope,
            "ast_positions_verified": ast_positions_verified,
            "max_clifford_l2_error": max_l2,
            "errors": errors,
            "unverified_aspects": unverified_aspects,
            "recoveries": recoveries,
        }
        return data, json.dumps(data, indent=2), False

    if name == "verify_engineering_batch":
        items = arguments.get("items")
        if not isinstance(items, list):
            err = {"error": "Field 'items' must be a JSON list of equation objects."}
            return err, json.dumps(err), True
        crules = load_custom_rules(arguments["custom_rules"]) if arguments.get("custom_rules") else None
        brep = verify_batch(
            items,
            default_domain=str(arguments.get("default_domain", "thermo_hvac")),
            custom_rules=crules,
        )
        data = brep.to_dict()
        text = brep.to_markdown()
        return data, text, False

    if name == "verify_equation_chain":
        steps = arguments.get("steps")
        if not isinstance(steps, list) or not steps:
            err = {"error": "Field 'steps' must be a non-empty JSON list of derivation step objects."}
            return err, json.dumps(err), True
        crep = verify_equation_chain(
            steps,
            shared_variables=arguments.get("shared_variables"),
            default_domain=str(arguments.get("default_domain", "thermo_hvac")),
            rel_tol=float(arguments.get("rel_tol", 1e-3)),
        )
        data = crep.to_dict()
        text = crep.to_markdown() + "\n\n```json\n" + json.dumps(data, indent=2) + "\n```"
        return data, text, False

    if name == "verify_code_or_document":
        strict = bool(arguments.get("strict", False))
        if arguments.get("paths"):
            grep = run_physics_gate(arguments["paths"], strict=strict)
        elif "text" in arguments:
            grep = verify_document_text(
                str(arguments["text"]),
                filename=str(arguments.get("filename", "<document>")),
                strict=strict,
            )
        else:
            err = {"error": "Supply either 'text' (inline source/Markdown/LaTeX) or 'paths' (list of files/dirs)."}
            return err, json.dumps(err), True
        data = grep.to_dict()
        text = grep.to_markdown() + "\n\n```json\n" + grep.to_json() + "\n```"
        return data, text, False

    err = {"error": f"Unknown tool: {name}"}
    return err, json.dumps(err), True


def handle_mcp_message(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Process one JSON-RPC 2.0 MCP message and return the response dict (or None for notifications)."""
    method = msg.get("method")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    # JSON-RPC notification (no id): never reply
    if msg_id is None and isinstance(method, str) and method.startswith("notifications/"):
        return None
    if method == "initialized":
        return None

    def ok(result: Dict[str, Any]) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    def err(code: int, message: str) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}

    if method == "initialize":
        req_ver = str(params.get("protocolVersion", DEFAULT_PROTOCOL_VERSION))
        proto = req_ver if req_ver in SUPPORTED_PROTOCOL_VERSIONS else DEFAULT_PROTOCOL_VERSION
        return ok(
            {
                "protocolVersion": proto,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {
                    "name": "orthog-physguard",
                    "version": __version__,
                },
                "instructions": (
                    "Use Orthog-PhysGuard tools to verify algebraic engineering equations (7D rational SI, "
                    "independent numeric recomputation, domain physics rules, and Clifford Cl(N,0) same-unit "
                    "component-role swap checks) before presenting engineering calculations to the user."
                ),
            }
        )

    if method == "ping":
        return ok({})

    if method == "tools/list":
        return ok({"tools": MCP_TOOLS})

    if method == "resources/list":
        return ok({"resources": []})

    if method == "prompts/list":
        return ok({"prompts": []})

    if method == "tools/call":
        tname = str(params.get("name", ""))
        targs = params.get("arguments") or {}
        if not isinstance(targs, dict):
            return err(-32602, "Tool 'arguments' must be a JSON object.")
        try:
            structured, text, is_error = _call_tool(tname, targs)
            return ok(
                {
                    "content": [{"type": "text", "text": text}],
                    "structuredContent": structured,
                    "isError": is_error,
                }
            )
        except Exception as exc:
            return ok(
                {
                    "content": [{"type": "text", "text": f"Verification error: {exc}"}],
                    "isError": True,
                }
            )

    if msg_id is None:
        return None
    return err(-32601, f"Method not found: {method}")


def _read_framed_message(stream: BinaryIO) -> Tuple[Optional[Dict[str, Any]], str]:
    """Read either a newline-delimited JSON-RPC line or a Content-Length framed message."""
    while True:
        raw_line = stream.readline()
        if not raw_line:
            return None, "jsonl"
        stripped = raw_line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            # Consume remaining header lines until blank separator line
            while True:
                hdr = stream.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = stream.read(length)
            if not body:
                return None, "content-length"
            return json.loads(body.decode("utf-8")), "content-length"
        return json.loads(stripped.decode("utf-8")), "jsonl"


def _write_framed_message(stream: BinaryIO, payload: Dict[str, Any], framing: str) -> None:
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if framing == "content-length":
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        stream.write(header + encoded)
    else:
        stream.write(encoded + b"\n")
    stream.flush()


def run_mcp_stdio(
    in_stream: Optional[BinaryIO] = None,
    out_stream: Optional[BinaryIO] = None,
) -> int:
    """Serve MCP JSON-RPC 2.0 over stdin/stdout until EOF."""
    inp = in_stream if in_stream is not None else sys.stdin.buffer
    out = out_stream if out_stream is not None else sys.stdout.buffer
    while True:
        try:
            msg, framing = _read_framed_message(inp)
        except json.JSONDecodeError as exc:
            _write_framed_message(
                out,
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}},
                "jsonl",
            )
            continue
        if msg is None:
            return 0
        resp = handle_mcp_message(msg)
        if resp is not None:
            _write_framed_message(out, resp, framing)
