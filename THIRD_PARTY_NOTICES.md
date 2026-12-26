# Third-Party Data & Standards Notices

Orthog-PhysGuard connects to and/or derives metadata from the following authoritative open metrology standards and scientific knowledge sources:

1. **BIPM International System of Units (SI Brochure, 9th ed., 2022 Resolution 3)**
   - Exact 7D SI base dimensions `[M, L, T, Θ, I, N, J]` and all 24 official SI decimal prefixes (`Q` through `q`).
   - Source: https://www.bipm.org/en/publications/si-brochure

2. **NIST CODATA 2022 Fundamental Physical Constants** *(bundled offline snapshot: `python/orthog_physguard/data/codata_2022.json`)*
   - E. Tiesinga, P. J. Mohr, D. B. Newell, and B. N. Taylor, *CODATA Recommended Values of the Fundamental Physical Constants: 2022*, National Institute of Standards and Technology (NIST).
   - Source: https://physics.nist.gov/cuu/Constants/Table/allascii.txt
   - License: US Federal Government Work (Public Domain).

3. **Wikidata Knowledge Graph (`P2534` / `P7235` / `P9758` / `P4020`)** *(opt-in live/cached connector; not bundled)*
   - Source: https://www.wikidata.org/
   - License: Creative Commons CC0 1.0 Universal Public Domain Dedication.

4. **QUDT (Quantities, Units, Dimensions and Data Types Ontologies)** *(opt-in live/cached connector; not bundled)*
   - QUDT.org (`qudt/qudt-public-repo`, `VOCAB_QUDT-UNITS-ALL.ttl`).
   - Source: https://qudt.org/ · https://github.com/qudt/qudt-public-repo
   - License: Creative Commons Attribution 4.0 International (CC-BY-4.0).

5. **UCUM (Unified Code for Units of Measure, v2.3)** *(opt-in live/cached connector; NOT bundled or redistributed)*
   - Copyright © Regenstrief Institute, Inc. and the UCUM Organization.
   - Source: https://ucum.org/ · https://github.com/ucum-org/ucum
   - Orthog-PhysGuard does not redistribute `ucum-essence.xml`; users may sync it directly from the official UCUM repository into their local cache under the UCUM License.

6. **TheorIA Theoretical Physics Dataset** *(optional live/cached connector; NOT bundled)*
   - Source: https://github.com/theoria-dataset/theoria-dataset
