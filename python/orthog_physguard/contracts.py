# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Runtime Python Engineering Contracts (@physguard_verified) & Cryptographic Certificate Verifier.

1. ``@physguard_verified`` attaches first-principles dimensional, symbolic-law,
   and physical-constraint verification directly to Python engineering functions:
     - Decoration time (once): verifies 7D rational SI dimensions, unit scales,
       affine/gauge rules, and optional Stage 5 governing-law equivalence.
     - Call time (optional, ``check_runtime=True``): verifies numeric agreement
       between the function's actual return value and the declared physical
       equation, plus domain physics laws (Carnot, SF>=1, eta_p<=1, CoolProp).
2. ``verify_certificate_html`` / ``verify_certificate_file`` cryptographically
   validates the embedded canonical JSON payload and SHA-256 digest of any
   Orthog-PhysGuard HTML Verification Certificate, detecting post-hoc tampering.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import functools
import hashlib
import html as _html
import inspect
import json
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, TypeVar, Union

from .batch import CustomRule
from .role_binding import OrthogonalStructureStore, RoleSlotConstraint
from .verifier import VerificationReport, verify_engineering_answer

F = TypeVar("F", bound=Callable[..., Any])


class PhysicsVerificationError(ValueError):
    """Raised when a ``@physguard_verified`` contract fails static or runtime physical verification."""

    def __init__(self, message: str, report: VerificationReport) -> None:
        super().__init__(message)
        self.report = report


def physguard_verified(
    *,
    equation: str,
    units: Mapping[str, str],
    domain: str = "thermo_hvac",
    return_var: Optional[str] = None,
    governing_law: Optional[str] = None,
    law_symbol_map: Optional[Mapping[str, str]] = None,
    assumptions: Optional[Mapping[str, Any]] = None,
    custom_rules: Optional[Sequence[CustomRule]] = None,
    role_slot_constraints: Optional[Sequence[RoleSlotConstraint]] = None,
    rel_tol: float = 1e-3,
    check_runtime: bool = True,
) -> Callable[[F], F]:
    """Decorator enforcing Orthog-PhysGuard physics contracts on Python engineering functions."""
    static_report = verify_engineering_answer(
        equation,
        units,
        assumptions=assumptions,
        domain=domain,
        rel_tol=rel_tol,
        custom_rules=custom_rules,
        role_slot_constraints=role_slot_constraints,
        governing_law=governing_law,
        law_symbol_map=law_symbol_map,
    )
    if static_report.status in ("ERROR_DETECTED", "MISSING_DEFINITIONS", "UNSUPPORTED_EXPRESSION", "TIMEOUT"):
        raise PhysicsVerificationError(
            f"Static physics contract failed for `{equation}` ({static_report.status}): {static_report.explanation}",
            static_report,
        )

    # Infer return_var from LHS if equation is `lhs_sym = ...`
    inferred_ret = return_var
    if inferred_ret is None and "=" in equation:
        lhs_cand = equation.split("=", 1)[0].strip()
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", lhs_cand) and lhs_cand in units:
            inferred_ret = lhs_cand

    def _decorator(fn: F) -> F:
        sig = inspect.signature(fn)

        @functools.wraps(fn)
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            result = fn(*args, **kwargs)
            if not check_runtime:
                return result
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            runtime_vars: Dict[str, Any] = {}
            for sym, unit_str in units.items():
                if sym == inferred_ret and isinstance(result, (int, float)) and not isinstance(result, bool):
                    runtime_vars[sym] = {"unit": unit_str, "value": float(result)}
                elif sym in bound.arguments and isinstance(bound.arguments[sym], (int, float)) and not isinstance(bound.arguments[sym], bool):
                    runtime_vars[sym] = {"unit": unit_str, "value": float(bound.arguments[sym])}
                else:
                    runtime_vars[sym] = unit_str

            # Skip redundant Stage 5 SymPy re-evaluation on every call (already proven at decoration time!)
            rt_report = verify_engineering_answer(
                equation,
                runtime_vars,
                assumptions=assumptions,
                domain=domain,
                rel_tol=rel_tol,
                custom_rules=custom_rules,
                role_slot_constraints=role_slot_constraints,
            )
            if rt_report.status in ("ERROR_DETECTED", "MISSING_DEFINITIONS", "UNSUPPORTED_EXPRESSION", "TIMEOUT"):
                raise PhysicsVerificationError(
                    f"Runtime physics contract violated in {fn.__name__}() ({rt_report.status}): {rt_report.explanation}",
                    rt_report,
                )
            return result

        _wrapped.__physguard_spec__ = {  # type: ignore[attr-defined]
            "equation": equation,
            "units": dict(units),
            "domain": domain,
            "return_var": inferred_ret,
            "governing_law": governing_law,
        }
        _wrapped.__physguard_static_report__ = static_report  # type: ignore[attr-defined]
        return _wrapped  # type: ignore[return-value]

    return _decorator


# ---------------------------------------------------------------------------
# Cryptographic Verification Certificate Integrity Check
# ---------------------------------------------------------------------------

@dataclass
class CertificateVerificationResult:
    authentic: bool
    status: Optional[str]
    equation: Optional[str]
    domain: Optional[str]
    sha256_expected: Optional[str]
    sha256_computed: Optional[str]
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "authentic": self.authentic,
            "status": self.status,
            "equation": self.equation,
            "domain": self.domain,
            "sha256_expected": self.sha256_expected,
            "sha256_computed": self.sha256_computed,
            "errors": list(self.errors),
        }


_CERT_PAYLOAD_RE = re.compile(
    r'<script[^>]*id=["\']orthog-physguard-certificate-payload["\'][^>]*>(.*?)</script>',
    re.DOTALL | re.IGNORECASE,
)
_CERT_FULL_SHA_RE = re.compile(r'data-sha256=["\']([0-9a-fA-F]{64})["\']')
_CERT_SHORT_SHA_RE = re.compile(r"SHA-256 Digest:\s*<code>([0-9A-Fa-f]{16})</code>")
_CERT_BADGE_RE = re.compile(r'<span class=["\']badge["\']>([^<]+)</span>')
_CERT_EQ_RE = re.compile(r'<div class=["\']eq["\']>(.*?)</div>', re.DOTALL)


def verify_certificate_html(html_text: str) -> CertificateVerificationResult:
    """Cryptographically verify an Orthog-PhysGuard HTML Verification Certificate."""
    errors: List[str] = []
    m_pay = _CERT_PAYLOAD_RE.search(html_text)
    if not m_pay:
        return CertificateVerificationResult(
            authentic=False, status=None, equation=None, domain=None,
            sha256_expected=None, sha256_computed=None,
            errors=["Certificate is missing the embedded canonical JSON payload block."],
        )

    raw_json = m_pay.group(1).strip()
    try:
        payload = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        return CertificateVerificationResult(
            authentic=False, status=None, equation=None, domain=None,
            sha256_expected=None, sha256_computed=None,
            errors=[f"Embedded certificate payload is not valid JSON: {exc}"],
        )

    canonical_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    computed_full = hashlib.sha256(canonical_bytes).hexdigest()
    computed_short = computed_full[:16].upper()

    m_full = _CERT_FULL_SHA_RE.search(html_text)
    m_short = _CERT_SHORT_SHA_RE.search(html_text)
    expected_full = m_full.group(1).lower() if m_full else None
    expected_short = m_short.group(1).upper() if m_short else None

    if expected_full is None:
        errors.append("Certificate is missing full 64-hex data-sha256 attribute.")
    elif expected_full != computed_full:
        errors.append(
            f"SHA-256 mismatch (tampering detected): header data-sha256={expected_full[:16]}... "
            f"!= computed {computed_full[:16]}..."
        )

    if expected_short is None:
        errors.append("Certificate is missing visible 16-hex SHA-256 Digest field.")
    elif expected_short != computed_short:
        errors.append(f"Visible SHA-256 Digest mismatch: displayed {expected_short} != computed {computed_short}.")

    # Verify displayed status badge & equation match the signed payload (prevents visual spoofing!)
    m_badge = _CERT_BADGE_RE.search(html_text)
    if m_badge and _html.unescape(m_badge.group(1).strip()) != str(payload.get("status", "")):
        errors.append(
            f"Visual status spoofing detected: badge shows '{m_badge.group(1).strip()}' "
            f"but signed payload status is '{payload.get('status')}'."
        )
    m_eq = _CERT_EQ_RE.search(html_text)
    if m_eq and _html.unescape(m_eq.group(1).strip()) != str(payload.get("equation", "")):
        errors.append(
            f"Visual equation spoofing detected: displayed equation differs from signed payload."
        )

    return CertificateVerificationResult(
        authentic=(len(errors) == 0),
        status=payload.get("status"),
        equation=payload.get("equation"),
        domain=payload.get("domain"),
        sha256_expected=expected_full,
        sha256_computed=computed_full,
        errors=errors,
    )


def verify_certificate_file(path: Union[str, Path]) -> CertificateVerificationResult:
    """Read an HTML Verification Certificate file from disk and validate its SHA-256 integrity."""
    return verify_certificate_html(Path(path).read_text(encoding="utf-8"))


__all__ = [
    "CertificateVerificationResult",
    "PhysicsVerificationError",
    "physguard_verified",
    "verify_certificate_file",
    "verify_certificate_html",
]
