// SPDX-License-Identifier: AGPL-3.0-only OR Commercial
// Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)

#include "orthog_physguard/bpe_trie.hpp"
#include "orthog_physguard/clifford.hpp"
#include "orthog_physguard/si_dimensions.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

int g_failures = 0;

void expect_true(bool cond, const std::string& label) {
    if (!cond) {
        std::cerr << "FAIL: " << label << "\n";
        ++g_failures;
    }
}

void expect_near(double actual, double expected, double tol, const std::string& label) {
    if (std::abs(actual - expected) > tol) {
        std::cerr << "FAIL: " << label << " (actual=" << actual
                  << ", expected=" << expected << ", tol=" << tol << ")\n";
        ++g_failures;
    }
}

void test_clifford() {
    using namespace orthog_physguard::clifford;
    std::cout << "[Test] Clifford Cl(N,0) algebra...\n";

    // Basis anticommutation and e_i^2 = +1
    for (int i = 0; i < 6; ++i) {
        const auto ei = Multivector::basis(i);
        expect_near((ei * ei).scalar_part(), 1.0, 1e-14, "e_i^2 == +1");
        expect_near((ei * ei).norm(), 1.0, 1e-14, "||e_i^2|| == 1");
        for (int j = i + 1; j < 6; ++j) {
            const auto ej = Multivector::basis(j);
            expect_near((ei * ej + ej * ei).norm(), 0.0, 1e-14, "e_i e_j + e_j e_i == 0");
            expect_near(ei.wedge(ej).distance_to(ei * ej), 0.0, 1e-14, "wedge matches product for orth vectors");
        }
    }

    // High-bit axis safety (bit 63)
    const auto p_same = blade_product(1ULL << 63, 1ULL << 63);
    expect_near(p_same.first, 1.0, 1e-15, "e_63^2 sign == +1");
    expect_true(p_same.second == 0ULL, "e_63^2 mask == 0");
    const auto p_swap = blade_product(1ULL << 63, 1ULL << 0);
    expect_near(p_swap.first, -1.0, 1e-15, "e_63 e_0 sign == -1");
    expect_true(p_swap.second == ((1ULL << 63) | 1ULL), "e_63 e_0 mask");

    // Unit norm preservation across arbitrary unit vector products & reversion
    const Multivector u0 = (Multivector::basis(0, 3.0) + Multivector::basis(1, 4.0)).normalized();
    const Multivector u1 = (Multivector::basis(1, -1.0) + Multivector::basis(2, 2.0)).normalized();
    const Multivector u2 = (Multivector::basis(3, 1.0) + Multivector::basis(4, 1.0)).normalized();
    const Multivector rotor_like = u0 * u1 * u2;
    expect_near(rotor_like.norm(), 1.0, 1e-13, "product of unit vectors has unit norm");
    expect_near((rotor_like.reverse() * rotor_like).distance_to(Multivector::scalar(1.0)),
                0.0, 1e-13, "M^dagger M == 1 for unit versor");

    // Single-level outer back-product with zero crosstalk
    const int num_roles = 4;
    const std::vector<Multivector> roles = {
        Multivector::basis(0),
        Multivector::basis(1),
        Multivector::basis(2),
        Multivector::basis(3)
    };
    const std::vector<Multivector> vals = {
        (Multivector::basis(4, 0.6) + Multivector::basis(5, 0.8)).normalized(),
        (Multivector::basis(4, -0.8) + Multivector::basis(5, 0.6)).normalized(),
        (Multivector::basis(5, 1.0) + Multivector::basis(6, 2.0)).normalized(),
        (Multivector::basis(4, 0.5) - Multivector::basis(6, 0.5)).normalized()
    };
    Multivector sup;
    for (int i = 0; i < num_roles; ++i) {
        sup += roles[static_cast<size_t>(i)] * vals[static_cast<size_t>(i)];
    }
    for (int i = 0; i < num_roles; ++i) {
        const auto rec = recover_grade1(roles[static_cast<size_t>(i)], sup);
        expect_near(rec.distance_to(vals[static_cast<size_t>(i)]), 0.0, 1e-13,
                    "single-level back-product zero crosstalk");
    }

    // 2-level constituent collapse and 2-stage inner clause back-product (zero crosstalk)
    const std::vector<Multivector> outer_roles = {Multivector::basis(0), Multivector::basis(1)};
    const std::vector<Multivector> inner_roles = {Multivector::basis(2), Multivector::basis(3)};
    const std::vector<std::vector<Multivector>> table = {
        {vals[0], vals[1]},
        {vals[2], vals[3]}
    };
    Multivector nested_sup;
    for (size_t c = 0; c < outer_roles.size(); ++c) {
        Multivector inner;
        for (size_t a = 0; a < inner_roles.size(); ++a) {
            inner += inner_roles[a] * table[c][a];
        }
        nested_sup += outer_roles[c] * inner;
    }
    for (size_t c = 0; c < outer_roles.size(); ++c) {
        for (size_t a = 0; a < inner_roles.size(); ++a) {
            const auto rec = recover_two_stage(outer_roles[c], inner_roles[a], nested_sup, 2);
            expect_near(rec.distance_to(table[c][a]), 0.0, 1e-13,
                        "2-stage back-product zero crosstalk");
            const auto key_blade = outer_roles[c] * inner_roles[a];
            const auto rec_direct = recover_grade1(key_blade, nested_sup);
            expect_near(rec_direct.distance_to(table[c][a]), 0.0, 1e-13,
                        "direct composite key back-product matches 2-stage");
        }
    }

    // Recursive tree blade collapse (3 levels) + positional recovery
    const auto tree = ConstituentNode::group({
        ConstituentNode::group({
            ConstituentNode::from_mv(Multivector::basis(0)),
            ConstituentNode::from_mv(Multivector::basis(1))
        }),
        ConstituentNode::from_mv(vals[0]),
        ConstituentNode::group({
            ConstituentNode::from_mv(Multivector::basis(2)),
            ConstituentNode::from_mv(Multivector::basis(3))
        })
    });
    const Multivector collapsed = collapse_recursive(tree);
    const Multivector two_lvl = collapse_two_level(
        {{Multivector::basis(0), Multivector::basis(1)},
         {vals[0]},
         {Multivector::basis(2), Multivector::basis(3)}},
        true);
    expect_near(collapsed.distance_to(two_lvl), 0.0, 1e-13, "recursive == two-level collapse");
    expect_near(collapsed.norm(), 1.0, 1e-13, "collapsed blade unit norm");

    const Multivector prefix = Multivector::basis(0) * Multivector::basis(1);
    const Multivector suffix = Multivector::basis(2) * Multivector::basis(3);
    const Multivector mid = recover_between(prefix, collapsed, suffix);
    expect_near(mid.distance_to(vals[0]), 0.0, 1e-13, "recover_between exact");
}

void test_si_equations() {
    using namespace orthog_physguard::si;
    std::cout << "[Test] SI 7D dimensional verifier (20 multi-step equations)...\n";

    struct EqCase {
        std::string expr;
        bool expected_valid;
        std::string label;
    };

    const std::vector<EqCase> cases = {
        // 10 Valid multi-step physics equations
        {"P1 + 0.5*rho*v1^2 + rho*g*z1 = P2 + 0.5*rho*v2^2 + rho*g*z2", true, "Full Bernoulli"},
        {"V_s - I*R1 - I*R2 - L_ind*I/t = 0", true, "Kirchhoff KVL"},
        {"m1*v1 + m2*v2 = (m1 + m2)*v", true, "Momentum conservation"},
        {"0.5*m*v^2 + m*g*h + 0.5*k_spring*x^2 = E", true, "Mechanical energy conservation"},
        {"P*V_vol = n*R_gas*T", true, "Ideal gas law"},
        {"Q_dot = h_conv*A_area*(T1 - T2) + k_th*A_area*(T1 - T2)/L + sigma_SB*A_area*(T1^4 - T2^4)", true, "Combined heat transfer"},
        {"1/(mu_0*eps_0) = c^2", true, "EM wave speed identity"},
        {"P + rho*v^2 + mu*v/y = P_t", true, "Fluid momentum flux balance"},
        {"(k_e*q1*q2/r^2)/(G_grav*m1*m2/r^2) = 1", true, "Coulomb/gravity dimensionless ratio"},
        {"I = I1 + I2 + C_cap*V/t", true, "Kirchhoff KCL with capacitor"},

        // 10 Subtle dimensional hallucinations
        {"P1 + 0.5*rho*v1 + rho*g*z1 = P2 + 0.5*rho*v2^2 + rho*g*z2", false, "Bernoulli missing v^2"},
        {"P1 + 0.5*rho*v1^2 + g*z1 = P2 + 0.5*rho*v2^2 + rho*g*z2", false, "Bernoulli missing rho"},
        {"V_s - I*R1 - R2 = 0", false, "KVL missing I on R2"},
        {"m1*v1 + 0.5*m2*v2^2 = (m1 + m2)*v", false, "Momentum mixed with KE"},
        {"0.5*m*v^2 + m*g*h + 0.5*k_spring*x = E", false, "Spring energy missing x^2"},
        {"P*V_vol = n*R_gas*T^2", false, "Ideal gas T^2 hallucination"},
        {"Q_dot = sigma_SB*A_area*(T1^3 - T2^3)", false, "Stefan-Boltzmann T^3 hallucination"},
        {"mu_0*eps_0 = c^2", false, "EM speed missing reciprocal"},
        {"rho*v*D/nu = Re", false, "Reynolds wrong viscosity (nu vs mu)"},
        {"Q_dot = k_th*(T1 - T2)/L", false, "Fourier conduction missing area"}
    };

    int passed = 0;
    for (const auto& c : cases) {
        const auto res = verify_equation(c.expr);
        if (res.valid == c.expected_valid) {
            ++passed;
        } else {
            std::cerr << "FAIL [SI]: " << c.label << " -> got valid=" << res.valid
                      << " err='" << res.error << "'\n";
            ++g_failures;
        }
    }
    expect_true(passed == 20, "20/20 SI equation suite");

    // Additional edge-case checks
    expect_true(verify_equation("F = m*a = m*v/t").valid, "chained equality valid");
    expect_true(!verify_equation("F = m*a = m*v").valid, "chained equality catches mismatch");
    expect_true(!verify_equation("x^1.5 = y").valid, "non-integer exponent rejected");
    expect_true(!verify_equation("x/0 = y").valid, "division by zero rejected");
    expect_true(!verify_equation("unknown_sym = 1").valid, "unknown symbol rejected");
    expect_true(!verify_equation("(m*a = F").valid, "unmatched paren rejected");
    expect_true(!verify_equation("V_s - I*R1 = 1").valid, "nonzero 1 != voltage rejected");
    expect_true(verify_equation("1 + 2 = 3").valid, "dimensionless arithmetic valid");

    // Custom override check
    std::unordered_map<std::string, DimVec> overrides = {
        {"my_flux", DimVec{{1, 0, -3, 0, 0, 0, 0}}}
    };
    expect_true(verify_equation("my_flux*A_area = Q_dot", &overrides).valid, "custom symbol override");
}

void test_bpe_trie() {
    using namespace orthog_physguard::bpe;
    std::cout << "[Test] BPE prefix trie & Soft/Hard logit projection...\n";

    constexpr int32_t kVocab = 16;
    constexpr int32_t kEos = 15;
    BPEPrefixTrie trie(kVocab, kEos);
    trie.insert({1, 2});
    trie.insert({1, 2, 5});
    trie.insert({1, 4, 7});
    trie.insert({3, 8});

    expect_true(trie.contains({1, 2}), "contains [1,2]");
    expect_true(!trie.contains({1}), "prefix [1] is not terminal");
    expect_true(trie.is_valid_prefix({1, 4}), "valid prefix [1,4]");

    const auto root_allowed = trie.allowed_next_tokens();
    expect_true(root_allowed == std::vector<int32_t>({1, 3}), "root allowed tokens");

    // Soft logit projection: allowed shifted by +lambda, disallowed unchanged
    std::vector<double> logits(kVocab, 0.5);
    logits[1] = 1.0;
    logits[3] = 2.0;
    const int32_t soft_cnt = trie.apply_logit_mask(logits.data(), kVocab, 4.5, false);
    expect_true(soft_cnt == 2, "soft allowed count == 2");
    expect_near(logits[1], 5.5, 1e-12, "soft boost token 1");
    expect_near(logits[3], 6.5, 1e-12, "soft boost token 3");
    expect_near(logits[0], 0.5, 1e-12, "soft leaves disallowed unchanged");
    expect_near(logits[3] - logits[1], 1.0, 1e-12, "soft preserves relative log-odds");

    // Hard logit projection via lambda = +inf
    std::vector<double> hlogits(kVocab, 2.0);
    const int32_t hard_cnt = trie.apply_logit_mask(
        hlogits.data(), kVocab, std::numeric_limits<double>::infinity(), false);
    expect_true(hard_cnt == 2, "hard allowed count == 2");
    expect_near(hlogits[1], 2.0, 1e-12, "hard keeps allowed token 1");
    expect_near(hlogits[3], 2.0, 1e-12, "hard keeps allowed token 3");
    expect_near(hlogits[2], -1e9, 1e-3, "hard masks disallowed token 2");
    expect_near(hlogits[15], -1e9, 1e-3, "hard masks EOS at non-terminal root");

    // Advance along [1, 2]: both continuation 5 and EOS 15 must be allowed
    expect_true(trie.advance(1), "advance 1");
    expect_true(trie.advance(2), "advance 2");
    expect_true(trie.is_terminal(), "[1,2] is terminal");
    expect_true(trie.allowed_next_tokens() == std::vector<int32_t>({5, 15}),
                "after [1,2], allowed {5, EOS}");

    // Float32 hard mask path
    std::vector<float> flogits(kVocab, 1.25f);
    expect_true(trie.apply_logit_mask_f32(flogits.data(), kVocab, 0.0f, true) == 2,
                "f32 hard mask count");
    expect_near(flogits[5], 1.25, 1e-6, "f32 keeps 5");
    expect_near(flogits[15], 1.25, 1e-6, "f32 keeps EOS");
    expect_near(flogits[0], -1e9, 1e-1, "f32 masks 0");

    // EOS completes cleanly
    expect_true(trie.advance(kEos), "advance EOS at terminal");
    expect_true(trie.is_dead(), "cursor completed after EOS");
    expect_true(trie.allowed_next_tokens().empty(), "no tokens after EOS");

    // Reset & invalid transition -> dead state; hard mask must safely stop on EOS
    trie.reset();
    expect_true(!trie.advance(9), "invalid token 9 fails");
    expect_true(trie.is_dead(), "invalid token moves cursor to dead");
    expect_true(!trie.has_valid_continuation(), "dead cursor has no valid continuation");
    {
        std::vector<double> dead_logits(kVocab, 3.0);
        dead_logits[kEos] = -2.0;
        const int32_t dead_cnt = trie.apply_logit_mask(dead_logits.data(), kVocab, 0.0, true);
        expect_true(dead_cnt == 0, "dead hard mask returns 0 valid continuations");
        expect_near(dead_logits[kEos], -2.0, 1e-12, "dead hard mask keeps EOS unmasked");
        expect_near(dead_logits[0], -1e9, 1e-3, "dead hard mask suppresses token 0");
    }

    // Invalid prefix with no EOS configured must throw explicitly under hard mask
    {
        BPEPrefixTrie no_eos_trie(kVocab, -1);
        no_eos_trie.insert({1, 2});
        no_eos_trie.advance(9);
        bool threw_dead = false;
        try {
            std::vector<double> dl(kVocab, 1.0);
            no_eos_trie.apply_logit_mask(dl.data(), kVocab, 0.0, true);
        } catch (const std::runtime_error&) {
            threw_dead = true;
        }
        expect_true(threw_dead, "invalid prefix without EOS throws under hard mask");
    }

    // Negative lambda must throw (no silent fallback)
    trie.reset();
    bool threw = false;
    try {
        std::vector<double> bad(kVocab, 0.0);
        trie.apply_logit_mask(bad.data(), kVocab, -1.0, false);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    expect_true(threw, "negative lambda rejected");
}

}  // namespace

int main() {
    test_clifford();
    test_si_equations();
    test_bpe_trie();

    if (g_failures == 0) {
        std::cout << "ALL C++17 CORE TESTS PASSED.\n";
        return 0;
    }
    std::cerr << g_failures << " TEST CHECK(S) FAILED.\n";
    return 1;
}
