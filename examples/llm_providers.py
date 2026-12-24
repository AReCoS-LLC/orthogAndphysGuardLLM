#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Provider Integration Examples: OpenAI, Anthropic Claude, and Google Gemini.

Zero-dependency stdlib adapters connecting Orthog-PhysGuard's bounded
generate -> check -> revise -> recheck loop to major hosted LLM providers.
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Optional

from orthog_physguard import (
    EngineeringVerificationLoop,
    VerificationReport,
    make_openai_compatible_adapter,
)


def make_anthropic_adapter(
    *,
    model: str = "claude-sonnet-4-20250514",
    api_key: Optional[str] = None,
    timeout_s: float = 30.0,
):
    key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        raise ValueError("Set ANTHROPIC_API_KEY or pass api_key.")

    def _call(prompt: str, attempt: int, prev_report: Optional[VerificationReport]) -> str:
        payload = json.dumps({
            "model": model,
            "max_tokens": 256,
            "temperature": 0.0,
            "system": "Output ONLY one algebraic engineering equation using exact declared variable names.",
            "messages": [{"role": "user", "content": prompt}],
        }).encode("utf-8")
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return str(body["content"][0]["text"])

    return _call


def make_gemini_adapter(
    *,
    model: str = "gemini-2.5-flash",
    api_key: Optional[str] = None,
    timeout_s: float = 30.0,
):
    key = api_key or os.environ.get("GEMINI_API_KEY", "")
    if not key:
        raise ValueError("Set GEMINI_API_KEY or pass api_key.")

    def _call(prompt: str, attempt: int, prev_report: Optional[VerificationReport]) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        payload = json.dumps({
            "contents": [{"parts": [{"text": f"Output ONLY one algebraic equation:\n{prompt}"}]}],
            "generationConfig": {"temperature": 0.0},
        }).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return str(body["candidates"][0]["content"]["parts"][0]["text"])

    return _call


if __name__ == "__main__":
    # Auto-select whichever provider API key is present in the environment
    if os.environ.get("OPENAI_API_KEY"):
        adapter = make_openai_compatible_adapter(model="gpt-4o-mini")
    elif os.environ.get("ANTHROPIC_API_KEY"):
        adapter = make_anthropic_adapter()
    elif os.environ.get("GEMINI_API_KEY"):
        adapter = make_gemini_adapter()
    else:
        print("Set OPENAI_API_KEY, ANTHROPIC_API_KEY, or GEMINI_API_KEY to run a live provider loop.")
        raise SystemExit(0)

    loop = EngineeringVerificationLoop(adapter, domain="thermo_hvac", max_retries=2)
    res = loop.run(
        "Compute convective heat transfer rate Q_dot from h_conv, A_area, T1, T2.",
        {
            "Q_dot": {"unit": "W", "value": 5000.0},
            "h_conv": {"unit": "W/(m^2*K)", "value": 50.0},
            "A_area": {"unit": "m^2", "value": 2.0},
            "T1": {"unit": "K", "value": 350.0},
            "T2": {"unit": "K", "value": 300.0},
        },
    )
    print(res.final_report.to_markdown())
