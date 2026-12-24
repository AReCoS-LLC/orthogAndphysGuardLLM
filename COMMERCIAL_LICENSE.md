# AReCoS LLC Commercial License, Enterprise Pilot & Support Agreement

**Effective Software:** `orthogAndphysGuardLLM` (`orthog-physguard` v0.2.1+ — C++17 Core, CLI, C ABI, REST API Server, Docker Deployment Image, Python/PyTorch SDK, Batch Audit Engine, Declarative Custom Rules, and All Four Maintained Domain Packages)  
**Licensor:** AReCoS LLC (Ahmed Hussein) · [https://arecos.net](https://arecos.net) · [`info@arecos.net`](mailto:info@arecos.net)  
**License Model:** Dual License — `AGPL-3.0-only OR Commercial`

---

## 1. Commercial Tiers & Concrete Deliverables

| Tier | Eligibility & License Scope | What Is Included | Price & Checkout |
| :--- | :--- | :--- | :--- |
| **Open-Source / Academic** | GNU AGPL-3.0 (`LICENSE`) — universities, research, and AGPL-compliant open-source projects | Full C++17 & Python/PyTorch source, REST API, Dockerfile, 4 reference domain kits, benchmarks, and pre-publish gate (AGPL-3.0 source-disclosure applies to network/SaaS derivatives). | **Free** |
| **Commercial Developer Pro** | **1 developer** at a solo practice or company with **< 10 employees** | Closed-source, SaaS, and private Docker deployment rights (no AGPL-3.0 disclosure), 12 months of updates for **all 4 maintained domain packages** (`thermo_hvac`, `mechanics_structures`, `electrical_circuits`, `fluid_systems`), batch audit reports, declarative JSON custom rules, and email support (3 business-day response). | **$299 / year** — [Buy Pro License (Stripe)](https://buy.stripe.com/4gMcN53q506jbY62U000000) |
| **Commercial Team / Growth** | **Up to 10 developers** within an organization of **≤ 50 total employees** | Everything in Pro, plus: multi-developer internal & commercial SaaS/product rights, **2 hours of guided LLM / REST API integration assistance** (OpenAI / Claude / Gemini retry loop or local BPE-trie/PyTorch wiring), maintained CoolProp bridge & domain updates, and priority engineering support (1 business-day response). | **$2,500 / year** — [Buy Team License (Stripe)](https://buy.stripe.com/7sYdR9bWB4mz2nw52800001) |
| **Enterprise Evaluation Pilot** | **Fixed-scope 2–4 week engineering pilot** for commercial AI/engineering teams | AReCoS LLC integrates `orthog-physguard` directly into your existing engineering AI workflow, authors custom domain rules & AST component-role specs for your equipment, deploys a private Docker container, and delivers a measured before-and-after accuracy & error-reduction benchmark on your own internal problems. | **$5,000–$10,000** — [Book Pilot via `info@arecos.net`](mailto:info@arecos.net?subject=Orthog-PhysGuard%20Enterprise%20Evaluation%20Pilot) |
| **Enterprise Unlimited & Custom Engineering** | Organizations with **> 50 employees or > 10 developers** | Unlimited internal teams & products, ongoing custom domain rule & property-bridge engineering (CoolProp / REFPROP / internal tables), air-gapped private/on-prem C++17 / Docker / vLLM deployment, version-pinned releases, and contractual SLA. | **Custom Pricing** — [Contact `info@arecos.net`](mailto:info@arecos.net?subject=Orthog-PhysGuard%20Enterprise%20License) |

---

## 2. Four Maintained Domain Packages Included in Commercial Licenses

1. **`thermo_hvac` (HVAC-R & Heat Transfer):** Mass & 1st-Law energy balances, steady-state vs. transient storage terms, compressor shaft power & isentropic efficiency, 2nd-Law Carnot ceilings, HX LMTD/pinch/crossflow `F`-factor, gauge/absolute pressure, affine temperature guards, AST component-role checks, and optional **CoolProp** refrigerant state verification.
2. **`mechanics_structures` (Mechanics & Structures):** Static vs. dynamic equilibrium, axial/bending stress & safety-factor yield limits, elastic vs. plastic regime guards, and AST `Cl(N,0)` component-role verification (catching same-unit force/moment/length swaps).
3. **`electrical_circuits` (DC Electrical Circuits):** Ohm's law, KCL/KVL node & loop balances, passive Joule power conservation, linear DC vs. nonlinear/reactive guards, mA/kOhm/mV/kV unit conversions, and AST node/branch role verification.
4. **`fluid_systems` (Fluid Systems & Pump-Pipe Networks):** Extended Bernoulli + Darcy-Weisbach head loss, incompressible continuity, pump hydraulic vs. shaft 2nd-Law efficiency, Reynolds laminar/turbulent friction guards, gauge vs. absolute pressure, and AST pipe/pump role verification.

Plus **Customer-Defined Declarative JSON Rules** (`CustomRule` / `load_custom_rules`), **Batch Equation Verification & Downloadable Audit Reports** (`verify_batch` -> JSON/Markdown), **Standardized HTTP REST API** (`python -m orthog_physguard serve`), and **Air-Gapped Private Docker Image** (`Dockerfile`).

---

## 3. Purchase & Automated License Delivery

1. **Instant Stripe Checkout:** Purchase **Pro ($299/yr)** or **Team ($2,500/yr)** via Stripe, or contact [`info@arecos.net`](mailto:info@arecos.net) for an **Enterprise Evaluation Pilot ($5,000–$10,000)** SOW, W-9, or Purchase Order.
2. **Automated Webhook Fulfillment:** Our reference HMAC-SHA256 Stripe webhook handler ([`deploy/stripe_webhook_fulfillment.py`](deploy/stripe_webhook_fulfillment.py)) issues signed JSON commercial license certificates automatically upon `checkout.session.completed` (with direct email backup via [`info@arecos.net`](mailto:info@arecos.net) within 1 business day for PDF certificates, W-9s, and Team/Pilot kickoff scheduling).

---

*Copyright (c) 2026 Ahmed Hussein (AReCoS LLC). All rights reserved.*
