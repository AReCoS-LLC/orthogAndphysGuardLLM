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

from . import __version__
from .batch import load_custom_rules, verify_batch
from .domains import DOMAIN_REGISTRY
from .verifier import verify_engineering_answer


def build_openapi_spec() -> Dict[str, Any]:
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "Orthog-PhysGuard Engineering Verification API",
            "version": __version__,
            "description": "4-stage rational 7D SI, AST component-role, and domain-physics verification API (AReCoS LLC).",
        },
        "paths": {
            "/health": {"get": {"summary": "Service health & version"}},
            "/v1/domains": {"get": {"summary": "List registered engineering domain packages"}},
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
                                        "rel_tol": {"type": "number", "default": 0.001},
                                        "format": {"type": "string", "enum": ["json", "markdown"]},
                                    },
                                }
                            }
                        },
                    },
                }
            },
            "/v1/verify/batch": {
                "post": {
                    "summary": "Verify a batch of engineering equations and return an audit report",
                }
            },
        },
    }


def dispatch_api_request(method: str, path: str, body: bytes = b"") -> Tuple[int, str, bytes]:
    """Pure-function router (also directly unit-testable without binding sockets)."""
    clean_path = path.split("?", 1)[0].rstrip("/") or "/"
    if method == "GET" and clean_path == "/health":
        payload = {"status": "ok", "service": "orthog-physguard", "version": __version__}
        return 200, "application/json", json.dumps(payload).encode("utf-8")

    if method == "GET" and clean_path == "/openapi.json":
        return 200, "application/json", json.dumps(build_openapi_spec(), indent=2).encode("utf-8")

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
            rep = verify_engineering_answer(
                str(req["equation"]),
                req["variables"],
                assumptions=req.get("assumptions"),
                domain=str(req.get("domain", "thermo_hvac")),
                rules=req.get("rules"),
                rel_tol=req.get("rel_tol"),
                abs_tol=req.get("abs_tol"),
                timeout_ms=req.get("timeout_ms"),
                custom_rules=crules,
            )
            if str(req.get("format", "json")).lower() == "markdown":
                return 200, "text/markdown; charset=utf-8", rep.to_markdown().encode("utf-8")
            return 200, "application/json", rep.to_json().encode("utf-8")
        except Exception as exc:
            return 400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8")

    if method == "POST" and clean_path == "/v1/verify/batch":
        try:
            req = json.loads(body.decode("utf-8") or "{}")
            items = req.get("items")
            if not isinstance(items, list):
                return 400, "application/json", json.dumps({"error": "Field 'items' must be a list of verification requests."}).encode("utf-8")
            crules = load_custom_rules(req["custom_rules"]) if req.get("custom_rules") else None
            brep = verify_batch(
                items,
                default_domain=str(req.get("default_domain", "thermo_hvac")),
                custom_rules=crules,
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
        n = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(n) if n > 0 else b""
        code, ctype, data = dispatch_api_request("POST", self.path, body)
        self._send(code, ctype, data)

    def log_message(self, fmt: str, *args: Any) -> None:
        return  # quiet by default for clean production logs


def create_server(host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), _OrthogHandler)


def serve_forever(host: str = "127.0.0.1", port: int = 8080) -> None:
    srv = create_server(host, port)
    print(f"Orthog-PhysGuard REST API v{__version__} listening on http://{host}:{port} (OpenAPI: /openapi.json)", flush=True)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()


__all__ = ["build_openapi_spec", "create_server", "dispatch_api_request", "serve_forever"]
