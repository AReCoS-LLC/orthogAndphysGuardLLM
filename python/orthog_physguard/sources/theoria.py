# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Optional TheorIA Open Theoretical Physics Dataset Connector.

Source:
    ``https://github.com/theoria-dataset/theoria-dataset`` (JSON entries under ``entries/``).

Design invariants:
  - Never bundles TheorIA files into Orthog-PhysGuard (live/user-cached connector only).
  - Applies strict algebraic-only filtering (refuses ODEs/PDEs/vectors like
    ``(d vec L)/(dt) = vec tau`` honestly rather than silently stripping operators).
  - Preserves full GitHub source URL, assumptions, and SHA-256 cache provenance.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from .cache import ExternalFetchError, OfflineModeError, SourceCache, fetch_url_json, sha256_text
from .wikidata import ExternalLawCandidate

THEORIA_RAW_BASE: str = "https://raw.githubusercontent.com/theoria-dataset/theoria-dataset/main/entries/"
THEORIA_INDEX_API: str = "https://api.github.com/repos/theoria-dataset/theoria-dataset/contents/entries"

_UNSUPPORTED_ASCIIMATH_RE = re.compile(
    r"\b(?:vec|hat|int|oint|sum|prod|lim|partial|nabla|grad|div|curl)\b"
    r"|=>|<=>|approx|propto"
    r"|\(d(?:\s+[A-Za-z_]+)?\)\s*/\s*\(d[A-Za-z_]+\)"
    r"|\bd(?:[A-Za-z_]+)?\s*/\s*d[A-Za-z_]+\b"
)


def _normalize_theoria_asciimath(eq_str: str) -> Optional[str]:
    s = eq_str.strip()
    if not s or "=" not in s:
        return None
    if _UNSUPPORTED_ASCIIMATH_RE.search(s):
        return None
    if s.count("=") != 1:
        return None
    # Normalize AsciiMath subscripts x_(ab) -> x_ab
    s = re.sub(r"([A-Za-z0-9_]+)_\(([A-Za-z0-9_]+)\)", r"\1_\2", s)
    # Refuse unknown operators/chars outside algebraic grammar
    if not re.fullmatch(r"[A-Za-z0-9_+\-*/^=(),.\s]+", s):
        return None
    # Insert explicit '*' for space-separated juxtaposition between adjacent operands (e.g. 'm c^2' -> 'm * c^2')
    funcs = {"sin", "cos", "tan", "ln", "log", "log10", "exp", "sqrt", "cbrt", "abs"}
    s = re.sub(r"\s+", " ", s).strip()
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|[+\-*/^=(),]", s)
    out_toks: List[str] = []
    for tk in tokens:
        if out_toks:
            prev = out_toks[-1]
            prev_is_val = (
                prev == ")"
                or re.fullmatch(r"\d+(?:\.\d+)?", prev) is not None
                or (re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", prev) is not None and prev.lower() not in funcs)
            )
            curr_is_val = (
                tk == "("
                or re.fullmatch(r"\d+(?:\.\d+)?", tk) is not None
                or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", tk) is not None
            )
            if prev_is_val and curr_is_val:
                out_toks.append("*")
        out_toks.append(tk)
    rendered = " ".join(out_toks)
    rendered = rendered.replace(" ^ ", "^").replace("( ", "(").replace(" )", ")")
    for fn in funcs:
        rendered = rendered.replace(f"{fn} (", f"{fn}(")
    return rendered.strip()


def parse_theoria_entry(entry: Dict[str, Any], *, entry_slug: str = "") -> Optional[ExternalLawCandidate]:
    rid = str(entry.get("result_id") or entry_slug).strip()
    if not rid:
        return None
    name = str(entry.get("result_name") or rid)
    domain = str(entry.get("domain") or "general_physics")
    url = f"{THEORIA_RAW_BASE}{rid}.json"

    raw_eqs = entry.get("result_equations") or []
    chosen_eq = ""
    raw_src_eq = ""
    for item in raw_eqs:
        if not isinstance(item, dict):
            continue
        eq_txt = str(item.get("equation") or "").strip()
        if not raw_src_eq and eq_txt:
            raw_src_eq = eq_txt
        norm = _normalize_theoria_asciimath(eq_txt)
        if norm:
            chosen_eq = norm
            raw_src_eq = eq_txt
            break

    defs = {}
    for d_item in entry.get("definitions") or []:
        if isinstance(d_item, dict) and d_item.get("symbol"):
            sym = re.sub(r"[^A-Za-z0-9_]", "", str(d_item["symbol"]))
            if sym:
                defs[sym] = str(d_item.get("definition") or sym)

    if not chosen_eq:
        return ExternalLawCandidate(
            law_id=rid,
            qid=f"theoria:{rid}",
            name=name,
            description=str(entry.get("explanation") or "")[:240],
            domain=domain,
            canonical_equation="",
            alternate_equations=(),
            canonical_symbols=defs,
            symbol_dimensions={},
            raw_latex=raw_src_eq,
            revision_id="main",
            source_url=url,
            dimensional_self_check="unverified",
            dimensional_self_check_notes=("TheorIA entry contains non-algebraic (differential/vector) equation(s).",),
            trust_tier="external_unsupported_non_algebraic",
            supported=False,
            unsupported_reason="TheorIA entry uses differential, vector, or symbolic calculus notation outside algebraic scope.",
            source="theoria",
        )

    for m in re.finditer(r"[A-Za-z_][A-Za-z0-9_]*", chosen_eq):
        tok = m.group(0)
        if tok.lower() not in {"sin", "cos", "tan", "ln", "log", "log10", "exp", "sqrt", "cbrt", "abs"} and tok not in {"pi", "e"}:
            defs.setdefault(tok, tok)

    return ExternalLawCandidate(
        law_id=rid,
        qid=f"theoria:{rid}",
        name=name,
        description=str(entry.get("explanation") or "")[:240],
        domain=domain,
        canonical_equation=chosen_eq,
        alternate_equations=(),
        canonical_symbols=defs,
        symbol_dimensions={},
        raw_latex=raw_src_eq,
        revision_id="main",
        source_url=url,
        dimensional_self_check="unverified",
        dimensional_self_check_notes=("TheorIA JSON entry does not include formal ISQ P4020 dimensions.",),
        trust_tier="external_unverified_dimensions",
        supported=True,
        source="theoria",
    )


class TheoriaEquationSource:
    """Optional cached + live TheorIA physics equation connector."""

    def __init__(self, cache: Optional[SourceCache] = None) -> None:
        self._cache = cache or SourceCache()

    def lookup(self, query: str, *, allow_online: bool = False, timeout: float = 15.0) -> Optional[ExternalLawCandidate]:
        q = query.strip()
        if q.lower().startswith("theoria:"):
            q = q[8:].strip()
        slug = re.sub(r"[^a-z0-9]+", "_", q.lower()).strip("_")
        if not slug:
            return None

        cached = self._cache.get_json("theoria_laws", slug)
        if cached and isinstance(cached.get("payload"), dict):
            return ExternalLawCandidate.from_dict(cached["payload"])

        if not allow_online:
            return None

        url = f"{THEORIA_RAW_BASE}{slug}.json"
        try:
            entry = fetch_url_json(url, timeout=timeout)
        except OfflineModeError:
            raise
        except ExternalFetchError:
            return None
        cand = parse_theoria_entry(entry, entry_slug=slug)
        if cand is not None:
            self._cache.put_json(
                "theoria_laws",
                slug,
                cand.to_dict(),
                source_url=url,
                source_version="main",
                raw_sha256=sha256_text(cand.raw_latex),
            )
        return cand


__all__ = [
    "THEORIA_INDEX_API",
    "THEORIA_RAW_BASE",
    "TheoriaEquationSource",
    "parse_theoria_entry",
]
