# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Declarative Custom Knowledge Pack Loader (Units & Governing Laws).

Allows any engineering team, university, or standards body to connect their own
versioned JSON source of truth (local file or HTTPS URL) containing domain
equations and custom units without modifying Orthog-PhysGuard source code.

JSON Schema (``schema_version: "1.0"``):
```json
{
  "schema_version": "1.0",
  "pack_name": "aerospace_propulsion_v1",
  "source_url": "https://example.org/propulsion-pack.json",
  "units": [
    {"symbol": "lbf_s", "dims": [1, 1, -1, 0, 0, 0, 0], "si_scale": 4.4482216152605, "name": "pound-force second"}
  ],
  "laws": [
    {
      "law_id": "tsiolkovsky_rocket",
      "name": "Tsiolkovsky Rocket Equation",
      "domain": "mechanics_structures",
      "canonical_equation": "Delta_v = I_sp * g_0 * ln(m_0 / m_f)",
      "canonical_symbols": {"Delta_v": "velocity change", "I_sp": "specific impulse", "g_0": "standard gravity", "m_0": "initial mass", "m_f": "final mass"},
      "required_assumptions": ["field_free_vacuum", "constant_exhaust_velocity"],
      "positive_symbols": ["I_sp", "g_0", "m_0", "m_f"]
    }
  ]
}
```
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from ..law_verifier import GoverningLaw, register_governing_law
from ..units import RationalDimVec, UnitSpec, register_unit
from .cache import fetch_url_bytes, sha256_bytes


def load_knowledge_pack(
    source: Union[str, Path, Dict[str, Any]],
    *,
    register: bool = True,
    allow_http: bool = False,
    timeout: float = 15.0,
) -> Dict[str, Any]:
    """Load and optionally register units and governing laws from a JSON file, HTTPS URL, or dict."""
    raw_sha = ""
    default_url = ""
    if isinstance(source, dict):
        data = source
        raw_sha = sha256_bytes(json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    elif isinstance(source, str) and source.strip().lower().startswith(("http://", "https://")):
        default_url = source.strip()
        if default_url.lower().startswith("http://") and not allow_http:
            raise ValueError(
                f"Unencrypted HTTP knowledge pack URL '{default_url}' rejected by default; use HTTPS or pass allow_http=True."
            )
        raw, _ = fetch_url_bytes(default_url, timeout=timeout)
        raw_sha = sha256_bytes(raw)
        data = json.loads(raw.decode("utf-8"))
    else:
        p = Path(source)
        raw = p.read_bytes()
        raw_sha = sha256_bytes(raw)
        default_url = str(p.resolve())
        data = json.loads(raw.decode("utf-8"))

    if not isinstance(data, dict):
        raise ValueError("Knowledge pack JSON root must be an object.")

    pack_name = str(data.get("pack_name") or "custom_pack")
    pack_url = str(data.get("source_url") or default_url)

    loaded_units: List[str] = []
    for u in data.get("units") or []:
        sym = str(u["symbol"]).strip()
        if not sym:
            raise ValueError("Custom unit symbol must be non-empty.")
        dims_raw = u["dims"]
        if len(dims_raw) != 7:
            raise ValueError(f"Custom unit '{sym}' dims must have exactly 7 rational/integer SI exponents.")
        si_scale = float(u.get("si_scale", 1.0))
        if not math.isfinite(si_scale) or si_scale <= 0.0:
            raise ValueError(f"Custom unit '{sym}' si_scale must be finite and > 0, got {si_scale}.")
        pre_off = float(u.get("affine_pre_offset", 0.0))
        post_off = float(u.get("affine_post_offset", 0.0))
        if not (math.isfinite(pre_off) and math.isfinite(post_off)):
            raise ValueError(f"Custom unit '{sym}' affine offsets must be finite.")
        spec = UnitSpec(
            symbol=sym,
            dims=RationalDimVec(tuple(dims_raw)),  # type: ignore[arg-type]
            si_scale=si_scale,
            is_affine_temp=bool(u.get("is_affine_temp", False)),
            affine_pre_offset=pre_off,
            affine_post_offset=post_off,
            is_gauge_pressure=bool(u.get("is_gauge_pressure", False)),
        )
        if register:
            register_unit(
                sym,
                spec,
                source=f"custom_pack:{pack_name}",
                source_id=sym,
                source_url=pack_url,
                name=str(u.get("name", sym)),
                ucum_code=str(u.get("ucum_code", "")),
            )
        loaded_units.append(sym)

    loaded_laws: List[GoverningLaw] = []
    for item in data.get("laws") or []:
        lid = str(item["law_id"]).strip()
        eq = str(item["canonical_equation"]).strip()
        if not lid:
            raise ValueError("Custom GoverningLaw.law_id must be non-empty.")
        if "=" not in eq:
            raise ValueError(f"Custom GoverningLaw '{lid}' canonical_equation must contain '='.")
        law = GoverningLaw(
            law_id=lid,
            name=str(item.get("name", lid)),
            domain=str(item.get("domain", "general_physics")),
            canonical_equation=eq,
            canonical_symbols={str(k): str(v) for k, v in (item.get("canonical_symbols") or {}).items()},
            required_assumptions=tuple(str(a) for a in (item.get("required_assumptions") or ())),
            positive_symbols=tuple(str(p) for p in (item.get("positive_symbols") or ())),
            source=f"custom_pack:{pack_name}",
            source_id=str(item.get("source_id", item["law_id"])),
            source_url=str(item.get("source_url", pack_url)),
            trust_tier="custom_pack",
            alternate_equations=tuple(str(a) for a in (item.get("alternate_equations") or ())),
        )
        if register:
            register_governing_law(law)
        loaded_laws.append(law)

    return {
        "pack_name": pack_name,
        "source_url": pack_url,
        "sha256": raw_sha,
        "units_loaded": len(loaded_units),
        "laws_loaded": len(loaded_laws),
        "unit_symbols": loaded_units,
        "law_ids": [l.law_id for l in loaded_laws],
    }


__all__ = ["load_knowledge_pack"]
