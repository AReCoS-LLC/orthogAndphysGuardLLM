# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Zero-Dependency Standardized HTTP REST API Server for Orthog-PhysGuard.

Provides production-ready JSON endpoints usable from Python, TypeScript, C#,
MATLAB, Go, or private air-gapped Docker deployments without requiring extra
web frameworks:
  - ``GET  /health``         -> liveness & package version
  - ``GET  /openapi.json``   -> OpenAPI 3.1 schema
  - ``GET  /v1/domains``     -> registered domain packages & rules
  - ``POST /v1/verify``      -> single-equation 4-stage verification (+ optional custom_rules)
  - ``POST /v1/verify/batch``-> batch verification & downloadable Markdown/JSON audit summary

Run locally or in Docker:
    python -m orthog_physguard serve --host 127.0.0.1 --port 8080
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any, Dict, Tuple
import urllib.parse

from . import __version__
from .batch import MAX_BATCH_ITEMS, load_custom_rules, verify_batch
from .domains import DOMAIN_REGISTRY, get_ruleset_manifest
from .expr_engine import MAX_AST_DEPTH, MAX_EQUATION_CHARS, MAX_TOKENS
from .role_binding import OrthogonalStructureStore, RoleSlotConstraint
from .sources import get_default_hub
from .verifier import verify_engineering_answer

MAX_REQUEST_BYTES: int = 1_048_576  # 1 MiB bounded request payload limit


def build_openapi_spec() -> Dict[str, Any]:
    manifest = get_ruleset_manifest()
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "Orthog-PhysGuard Engineering Verification API",
            "version": __version__,
            "description": (
                "5-stage rational 7D SI, AST component-role, domain-physics, and opt-in Stage 5 "
                f"symbolic governing-law verification API (AReCoS LLC; ruleset {manifest['ruleset_version']})."
            ),
        },
        "paths": {
            "/health": {"get": {"summary": "Service health, package version, versioned ruleset digest & resource limits"}},
            "/v1/domains": {"get": {"summary": "List registered engineering domain packages"}},
            "/v1/rules": {"get": {"summary": "Versioned rule-pack manifest, SHA-256 digest & curated governing laws"}},
            "/v1/sources": {"get": {"summary": "Connected authoritative metrology & equation knowledge sources status (CODATA, UCUM, QUDT, Wikidata)"}},
            "/v1/lookup/law": {"get": {"summary": "Resolve any governing equation from curated core, cached packs, Wikidata, or TheorIA (?q=...&online=true)"}},
            "/v1/lookup/unit": {"get": {"summary": "Resolve any physical unit (SI prefixes, UCUM, QUDT) or NIST CODATA 2022 constant (?q=...&online=false)"}},
            "/v1/verify": {
                "post": {
                    "summary": "Verify a single algebraic engineering equation",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["equation", "variables"],
                                    "properties": {
                                        "equation": {"type": "string"},
                                        "variables": {"type": "object"},
                                        "domain": {"type": "string", "default": "thermo_hvac"},
                                        "assumptions": {"type": "object"},
                                        "custom_rules": {"type": "array"},
                                        "role_bindings": {"type": "array"},
                                        "role_slot_constraints": {"type": "array"},
                                        "governing_law": {"type": "string"},
                                        "law_symbol_map": {"type": "object"},
                                        "allow_external_lookup": {"type": "boolean", "default": False},
                                        "rel_tol": {"type": "number", "default": 0.001},
                                        "timeout_ms": {"type": "number"},
                                        "format": {"type": "string", "enum": ["json", "markdown", "certificate"]},
                                    },
                                }
                            }
                        },
                    },
                }
            },
            "/v1/verify/batch": {
                "post": {
                    "summary": "Verify a bounded batch of engineering equations and return an audit report",
                }
            },
        },
    }


def dispatch_api_request(method: str, path: str, body: bytes = b"") -> Tuple[int, str, bytes]:
    """Pure-function router (also directly unit-testable without binding sockets)."""
    if len(body) > MAX_REQUEST_BYTES:
        return (
            413,
            "application/json",
            json.dumps({
                "error": f"Request payload ({len(body)} bytes) exceeds bounded limit ({MAX_REQUEST_BYTES} bytes)."
            }).encode("utf-8"),
        )

    clean_path = path.split("?", 1)[0].rstrip("/") or "/"
    query_params = urllib.parse.parse_qs(path.split("?", 1)[1]) if "?" in path else {}
    if method == "GET" and clean_path == "/health":
        manifest = get_ruleset_manifest()
        payload = {
            "status": "ok",
            "service": "orthog-physguard",
            "version": __version__,
            "ruleset_version": manifest["ruleset_version"],
            "ruleset_sha256": manifest["ruleset_sha256"],
            "limits": {
                "max_request_bytes": MAX_REQUEST_BYTES,
                "max_equation_chars": MAX_EQUATION_CHARS,
                "max_tokens": MAX_TOKENS,
                "max_ast_depth": MAX_AST_DEPTH,
                "max_batch_items": MAX_BATCH_ITEMS,
            },
        }
        return 200, "application/json", json.dumps(payload).encode("utf-8")

    if method == "GET" and clean_path == "/openapi.json":
        return 200, "application/json", json.dumps(build_openapi_spec(), indent=2).encode("utf-8")

    if method == "GET" and clean_path == "/v1/rules":
        return 200, "application/json", json.dumps(get_ruleset_manifest(), indent=2).encode("utf-8")

    if method == "GET" and clean_path == "/v1/sources":
        return 200, "application/json", json.dumps(get_default_hub().status(), indent=2).encode("utf-8")

    if method == "GET" and clean_path == "/v1/lookup/law":
        q = (query_params.get("q") or [""])[0].strip()
        if not q:
            return 400, "application/json", json.dumps({"error": "Query parameter 'q' is required."}).encode("utf-8")
        online = (query_params.get("online") or ["false"])[0].strip().lower() in ("1", "true", "yes")
        try:
            cand = get_default_hub().lookup_law(q, allow_online=online)
            payload = {"query": q, "found": cand is not None, "law": None if cand is None else cand.to_dict()}
            return 200, "application/json", json.dumps(payload, indent=2).encode("utf-8")
        except Exception as exc:
            return 400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8")

    if method == "GET" and clean_path == "/v1/lookup/unit":
        q = (query_params.get("q") or [""])[0].strip()
        if not q:
            return 400, "application/json", json.dumps({"error": "Query parameter 'q' is required."}).encode("utf-8")
        online = (query_params.get("online") or ["false"])[0].strip().lower() in ("1", "true", "yes")
        try:
            payload = get_default_hub().lookup_unit_or_constant(q, allow_online=online)
            return 200, "application/json", json.dumps(payload, indent=2).encode("utf-8")
        except Exception as exc:
            return 400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8")

    if method == "GET" and clean_path == "/v1/domains":
        domains = {
            name: {
                "description": pkg.description,
                "default_assumptions": pkg.default_assumptions,
                "available_rules": list(pkg.available_rules),
            }
            for name, pkg in DOMAIN_REGISTRY.items()
        }
        return 200, "application/json", json.dumps({"domains": domains}, indent=2).encode("utf-8")

    if method == "POST" and clean_path == "/v1/verify":
        try:
            req = json.loads(body.decode("utf-8") or "{}")
            if "equation" not in req or "variables" not in req:
                return 400, "application/json", json.dumps({"error": "Fields 'equation' and 'variables' are required."}).encode("utf-8")
            crules = load_custom_rules(req["custom_rules"]) if req.get("custom_rules") else None
            assumptions = dict(req.get("assumptions") or {})
            constraints = None
            if req.get("role_bindings"):
                store = OrthogonalStructureStore()
                for b in req["role_bindings"]:
                    store.bind(
                        str(b["component"]), str(b["role"]), str(b["symbol"]), str(b["unit"]),
                        float(b["value_si"]) if b.get("value_si") is not None else None,
                    )
                store.build_superposition()
                assumptions["orthogonal_store"] = store
            if req.get("role_slot_constraints"):
                constraints = []
                for c in req["role_slot_constraints"]:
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
            rep = verify_engineering_answer(
                str(req["equation"]),
                req["variables"],
                assumptions=assumptions if assumptions else None,
                domain=str(req.get("domain", "thermo_hvac")),
                rules=req.get("rules"),
                rel_tol=req.get("rel_tol"),
                abs_tol=req.get("abs_tol"),
                timeout_ms=req.get("timeout_ms"),
                custom_rules=crules,
                role_slot_constraints=constraints,
                governing_law=req.get("governing_law"),
                law_symbol_map=req.get("law_symbol_map"),
                allow_external_lookup=bool(req.get("allow_external_lookup", False)),
            )
            fmt = str(req.get("format", "json")).lower()
            if fmt == "markdown":
                return 200, "text/markdown; charset=utf-8", rep.to_markdown().encode("utf-8")
            if fmt == "certificate":
                cert_html = rep.to_certificate_html(
                    variables=req.get("variables"),
                    component_bindings=req.get("role_bindings"),
                )
                return 200, "text/html; charset=utf-8", cert_html.encode("utf-8")
            return 200, "application/json", rep.to_json().encode("utf-8")
        except Exception as exc:
            return 400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8")

    if method == "POST" and clean_path == "/v1/verify/batch":
        try:
            req = json.loads(body.decode("utf-8") or "{}")
            items = req.get("items")
            if not isinstance(items, list):
                return 400, "application/json", json.dumps({"error": "Field 'items' must be a list of verification requests."}).encode("utf-8")
            if len(items) > MAX_BATCH_ITEMS:
                return 413, "application/json", json.dumps({"error": f"Batch size ({len(items)}) exceeds bounded limit ({MAX_BATCH_ITEMS})."}).encode("utf-8")
            crules = load_custom_rules(req["custom_rules"]) if req.get("custom_rules") else None
            brep = verify_batch(
                items,
                default_domain=str(req.get("default_domain", "thermo_hvac")),
                custom_rules=crules,
                default_timeout_ms=req.get("timeout_ms"),
            )
            if str(req.get("format", "json")).lower() == "markdown":
                return 200, "text/markdown; charset=utf-8", brep.to_markdown().encode("utf-8")
            return 200, "application/json", brep.to_json().encode("utf-8")
        except Exception as exc:
            return 400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8")

    return 404, "application/json", json.dumps({"error": f"Route not found: {method} {clean_path}"}).encode("utf-8")


class _OrthogHandler(BaseHTTPRequestHandler):
    def _send(self, code: int, ctype: str, data: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        code, ctype, data = dispatch_api_request("GET", self.path)
        self._send(code, ctype, data)

    def do_POST(self) -> None:  # noqa: N802
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send(400, "application/json", json.dumps({"error": "Invalid Content-Length header."}).encode("utf-8"))
            return
        if n > MAX_REQUEST_BYTES:
            self._send(
                413,
                "application/json",
                json.dumps({"error": f"Request payload ({n} bytes) exceeds bounded limit ({MAX_REQUEST_BYTES} bytes)."}).encode("utf-8"),
            )
            return
        body = self.rfile.read(n) if n > 0 else b""
        code, ctype, data = dispatch_api_request("POST", self.path, body)
        self._send(code, ctype, data)

    def log_message(self, fmt: str, *args: Any) -> None:
        return  # quiet by default for clean production logs


class _BoundedThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 128


def create_server(host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    return _BoundedThreadingHTTPServer((host, port), _OrthogHandler)


def serve_forever(host: str = "127.0.0.1", port: int = 8080) -> None:
    srv = create_server(host, port)
    print(f"Orthog-PhysGuard REST API v{__version__} listening on http://{host}:{port} (OpenAPI: /openapi.json)", flush=True)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()


__all__ = [
    "MAX_REQUEST_BYTES",
    "build_openapi_spec",
    "create_server",
    "dispatch_api_request",
    "serve_forever",
]
