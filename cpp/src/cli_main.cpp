// SPDX-License-Identifier: AGPL-3.0-only OR Commercial
// Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)

#include "orthog_physguard/bpe_trie.hpp"
#include "orthog_physguard/clifford.hpp"
#include "orthog_physguard/si_dimensions.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
    std::cout
        << "physguard_cli - Orthog-PhysGuard C++17 Verification CLI (AReCoS LLC)\n"
        << "Usage:\n"
        << "  " << prog << " --verify \"<equation>\"\n"
        << "  " << prog << " --demo\n";
}

int run_demo() {
    using namespace orthog_physguard::clifford;
    using namespace orthog_physguard::si;

    std::cout << "=== Orthog-PhysGuard C++17 First-Principles Demo ===\n\n";

    // 1. Clifford Cl(N,0) two-stage orthogonal subspace recovery demo
    const Multivector O0 = Multivector::basis(0);
    const Multivector O1 = Multivector::basis(1);
    const Multivector r0 = Multivector::basis(2);
    const Multivector r1 = Multivector::basis(3);
    const Multivector v_target = Multivector::basis(4, 0.6) + Multivector::basis(5, 0.8);
    const Multivector v_other1 = Multivector::basis(4, -0.8) + Multivector::basis(5, 0.6);
    const Multivector v_other2 = Multivector::basis(4, 1.0);

    const Multivector state =
        O0 * (r0 * v_target + r1 * v_other1) +
        O1 * (r0 * v_other2 + r1 * v_target);
    const Multivector recovered = recover_two_stage(O0, r0, state, 2);
    const double err = recovered.distance_to(v_target);

    std::cout << "[Clifford Cl(6,0)] 2-stage back-product recovery error: "
              << std::scientific << std::setprecision(3) << err << "\n";
    if (err > 1e-12) {
        std::cerr << "FAIL: Clifford recovery error exceeded tolerance\n";
        return 1;
    }

    // 2. SI dimensional verification demo
    const std::vector<std::pair<std::string, bool>> samples = {
        {"P1 + 0.5*rho*v1^2 + rho*g*z1 = P2 + 0.5*rho*v2^2 + rho*g*z2", true},
        {"P*V_vol = n*R_gas*T", true},
        {"Q_dot = h_conv*A_area*(T1 - T2) + sigma_SB*A_area*(T1^4 - T2^4)", true},
        {"P1 + 0.5*rho*v1 + rho*g*z1 = P2 + 0.5*rho*v2^2 + rho*g*z2", false},
        {"Q_dot = sigma_SB*A_area*(T1^3 - T2^3)", false}
    };

    std::cout << "\n[SI 7D Verifier]\n";
    int passed = 0;
    for (const auto& item : samples) {
        const auto res = verify_equation(item.first);
        const bool ok = (res.valid == item.second);
        if (ok) {
            ++passed;
        }
        std::cout << "  " << (ok ? "[OK]  " : "[ERR] ")
                  << (res.valid ? "VALID   " : "REJECT  ")
                  << item.first;
        if (res.valid) {
            std::cout << "  => " << res.dims.to_string();
        } else {
            std::cout << "  => " << res.error;
        }
        std::cout << "\n";
    }

    std::cout << "\nDemo summary: " << passed << "/" << samples.size() << " checks passed.\n";
    return (passed == static_cast<int>(samples.size())) ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }
    const std::string mode = argv[1];
    if (mode == "--demo") {
        return run_demo();
    }
    if (mode == "--verify") {
        if (argc < 3) {
            std::cerr << "Error: --verify requires an equation string.\n";
            return 1;
        }
        const std::string expr = argv[2];
        const auto res = orthog_physguard::si::verify_equation(expr);
        if (res.valid) {
            std::cout << "VALID " << res.dims.to_string() << "\n";
            return 0;
        }
        std::cout << "INVALID " << res.error << "\n";
        return 2;
    }
    print_usage(argv[0]);
    return 1;
}
