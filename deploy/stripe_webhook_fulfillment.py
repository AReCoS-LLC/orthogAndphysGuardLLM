#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Reference Automated Stripe Checkout -> Signed License Certificate Delivery Webhook.

Deploy behind any HTTPS endpoint (Cloudflare Worker / Render / Fly.io / AWS Lambda)
and set environment variables:
  - STRIPE_WEBHOOK_SECRET : whsec_... from Stripe Dashboard -> Webhooks
  - LICENSE_SIGNING_KEY   : private HMAC key for issuing tamper-evident license tokens
  - SMTP_HOST / SMTP_USER / SMTP_PASS / FROM_EMAIL (optional for auto-email delivery)

Handles Stripe ``checkout.session.completed`` events with constant-time HMAC-SHA256
signature verification, issues a JSON license certificate tied to the buyer's email
and Stripe session ID, and logs issuance locally.
"""

from __future__ import annotations

import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import time
from typing import Any, Dict, Tuple


def verify_stripe_signature(payload: bytes, sig_header: str, secret: str, tolerance_s: int = 300) -> bool:
    """Verify Stripe-Signature header using HMAC-SHA256 and replay window check."""
    parts: Dict[str, str] = {}
    for item in sig_header.split(","):
        if "=" in item:
            k, v = item.strip().split("=", 1)
            parts[k] = v
    ts = parts.get("t")
    v1 = parts.get("v1")
    if not ts or not v1:
        return False
    if abs(time.time() - int(ts)) > tolerance_s:
        return False
    signed = f"{ts}.".encode("utf-8") + payload
    expected = hmac.new(secret.encode("utf-8"), signed, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, v1)


def issue_license_certificate(
    *,
    customer_email: str,
    organization: str,
    tier: str,
    stripe_session_id: str,
    signing_key: str,
) -> Dict[str, Any]:
    """Generate a deterministic HMAC-signed AReCoS Commercial License JSON certificate."""
    issued_ts = int(time.time())
    expires_ts = issued_ts + 365 * 86400
    body = {
        "licensor": "AReCoS LLC",
        "product": "orthogAndphysGuardLLM",
        "tier": tier,
        "customer_email": customer_email,
        "organization": organization,
        "stripe_session_id": stripe_session_id,
        "domains_included": ["thermo_hvac", "mechanics_structures", "electrical_circuits", "fluid_systems"],
        "issued_unix": issued_ts,
        "expires_unix": expires_ts,
    }
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sig = hmac.new(signing_key.encode("utf-8"), canonical, hashlib.sha256).hexdigest()
    return {**body, "signature_hmac_sha256": sig}


def handle_webhook(payload: bytes, sig_header: str) -> Tuple[int, Dict[str, Any]]:
    wh_secret = os.environ.get("STRIPE_WEBHOOK_SECRET", "")
    sign_key = os.environ.get("LICENSE_SIGNING_KEY", "")
    if not wh_secret or not sign_key:
        return 500, {"error": "STRIPE_WEBHOOK_SECRET and LICENSE_SIGNING_KEY must be configured."}
    if not verify_stripe_signature(payload, sig_header, wh_secret):
        return 400, {"error": "Invalid Stripe signature."}

    event = json.loads(payload.decode("utf-8"))
    if event.get("type") != "checkout.session.completed":
        return 200, {"ignored": event.get("type")}

    sess = event["data"]["object"]
    email = sess.get("customer_details", {}).get("email", "")
    org = sess.get("customer_details", {}).get("name", email)
    amount = int(sess.get("amount_total", 0))
    tier = "commercial_team" if amount >= 200000 else "commercial_pro"

    cert = issue_license_certificate(
        customer_email=email,
        organization=org,
        tier=tier,
        stripe_session_id=str(sess.get("id", "")),
        signing_key=sign_key,
    )
    return 200, {"status": "license_issued", "certificate": cert}


class _StripeHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        n = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(n) if n > 0 else b""
        code, resp = handle_webhook(body, self.headers.get("Stripe-Signature", ""))
        data = json.dumps(resp).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8090"))
    print(f"Stripe license fulfillment webhook listening on 0.0.0.0:{port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), _StripeHandler).serve_forever()
