# AReCoS LLC Commercial License & Enterprise Support Agreement

**Effective Software:** `orthogAndphysGuardLLM` (`orthog-physguard` C++17 Core, CLI, C ABI, and Python/PyTorch SDK)  
**Licensor:** AReCoS LLC (Ahmed Hussein)  
**License Model:** Dual License — `AGPL-3.0-only OR Commercial`

---

## 1. Licensing Tiers

| Tier | License | Who It Covers | Cost / Checkout |
| :--- | :--- | :--- | :--- |
| **Open-Source / Academic** | **GNU AGPL-3.0** (`LICENSE`) | Universities, open-source projects, and non-commercial research that disclose full modified source code (including network/SaaS services under Section 13 of AGPL-3.0). | **Free** (optional [GitHub Sponsors](.github/FUNDING.yml)) |
| **Commercial Developer Pro** | **AReCoS Commercial License** | Individual commercial developers and startups shipping closed-source products, proprietary AI pipelines, or commercial SaaS APIs without AGPL-3.0 copyleft disclosure obligations. | `PLACEHOLDER_STRIPE_PAYMENT_LINK_PRO` *(replace with live Stripe Payment Link)* |
| **Enterprise Site License & Custom Verification** | **AReCoS Enterprise License + SLA** | Organization-wide closed-source deployment across unlimited internal teams/products, priority SLA support, custom physics/control/thermal dimensional catalogs, and bespoke C++/PyTorch/ONNX integration. | `PLACEHOLDER_STRIPE_PAYMENT_LINK_ENTERPRISE` *(or invoice via email below)* |

> **Commercial Sales & Invoicing Contact:** [`ahmed.hussein@arecos.net`](mailto:ahmed.hussein@arecos.net) | **Website:** [https://arecos.net](https://arecos.net)

---

## 2. Key Commercial License Terms (Summary)

Upon full payment of the applicable tier fee (or execution of a countersigned Enterprise Order Form referencing this document), AReCoS LLC grants Licensee a non-exclusive, non-transferable, worldwide license under the selected commercial tier to:

1. **Closed-Source Distribution & SaaS Operation:** Embed, compile, link, modify, distribute, and operate `orthog-physguard` (C++17 shared library, CLI, headers, Python/PyTorch SDK) inside proprietary software products, commercial edge/on-prem appliances, and hosted network/SaaS services **free of GNU AGPL-3.0 source-disclosure obligations**.
2. **No Redistribution as a Competing Standalone SDK:** Licensee may not resell or sublicense `orthog-physguard` as a standalone dimensional-verification or orthogonal-subspace SDK competing directly with AReCoS LLC.
3. **Attribution & Copyright Integrity:** Licensee must retain AReCoS LLC copyright notices in source distributions and build documentation.
4. **Intellectual Property & Warranty:** All core patents, trademarks, physical formulations, and underlying IP remain exclusively owned by AReCoS LLC. Unless specified otherwise in an Enterprise SLA Order Form, software is provided *"AS IS"* without implied warranties, and liability is capped at fees paid in the preceding 12 months.
5. **Custom Physics / Control / Thermal Engineering:** Enterprise agreements may include dedicated engineering hours from AReCoS LLC for custom SI/engineering unit ontologies, coupled thermodynamic/fluid/control constraint grammars, and high-throughput C++17 / CUDA / ONNX deployment tuning.

---

## 3. Owner Payment Setup Guide (3 Steps — AReCoS LLC)

Follow these three steps before publishing the repository publicly to wire revenue directly to AReCoS LLC's business bank account (never commit secret API keys, webhook signing secrets, or bank routing numbers to Git):

1. **Create AReCoS LLC Stripe Payment Links:**
   - Sign in to the **AReCoS LLC Stripe Dashboard** (connected to AReCoS LLC's business bank account under *Settings → Payouts*).
   - Create two products under *Product catalog*:
     - **Orthog-PhysGuard Commercial Developer Pro** (annual or one-time seat license).
     - **Orthog-PhysGuard Enterprise Site License** (annual site license; enable invoicing / tax ID collection as desired).
   - Generate a **Payment Link** for each product, then paste those public `https://buy.stripe.com/...` URLs into the `PLACEHOLDER_STRIPE_PAYMENT_LINK_PRO` and `PLACEHOLDER_STRIPE_PAYMENT_LINK_ENTERPRISE` fields above and into `README.md`.
2. **Enable GitHub Sponsors for AReCoS LLC:**
   - Enroll `AReCoS-LLC` (and/or `ahmedaaahussein`) at GitHub Sponsors and link the **AReCoS LLC** Stripe Connect payout account.
   - Uncomment the `custom:` entry in [`.github/FUNDING.yml`](.github/FUNDING.yml) with your live Stripe Payment Link URL so the repository's **Sponsor** button exposes both GitHub Sponsors and direct commercial checkout.
3. **Configure Commercial Invoice Email & Automated Fulfillment:**
   - Replace `PLACEHOLDER_INVOICE_EMAIL` in this file and `README.md` with AReCoS LLC's dedicated billing/licensing address (for purchase orders, W-9 requests, and signed Enterprise Order Forms).
   - In Stripe Payment Link settings, add a post-payment confirmation message instructing buyers to email their Stripe receipt ID and legal entity name to that address to receive a countersigned PDF Commercial License certificate.

---

*Copyright (c) 2026 Ahmed Hussein (AReCoS LLC). All rights reserved.*
