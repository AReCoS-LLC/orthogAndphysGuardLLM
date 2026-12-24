// SPDX-License-Identifier: AGPL-3.0-only OR Commercial
// Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
#ifndef ORTHOG_PHYSGUARD_CLIFFORD_HPP
#define ORTHOG_PHYSGUARD_CLIFFORD_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace orthog_physguard {
namespace clifford {

constexpr double kZeroTol = 1e-15;

// Portable exact 64-bit popcount (zero compiler-intrinsic portability issues).
inline int popcount64(uint64_t x) noexcept {
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return static_cast<int>((x * 0x0101010101010101ULL) >> 56);
}

// Exact blade grade = number of active generator indices in the blade bitmask.
inline int blade_grade(uint64_t mask) noexcept {
    return popcount64(mask);
}

// Exact basis-blade multiplication in Euclidean Cl(N, 0):
// e_i^2 = +1, e_i e_j = -e_j e_i (i != j).
// Number of transpositions equals |{(i, j) : i in a, j in b, i > j}|.
// Uses ~(lsb | (lsb - 1)) so bit 63 never triggers shift overflow.
inline std::pair<double, uint64_t> blade_product(uint64_t a, uint64_t b) noexcept {
    int parity = 0;
    uint64_t rem = b;
    while (rem != 0ULL) {
        const uint64_t lsb = rem & (~rem + 1ULL);
        const uint64_t strictly_above = ~(lsb | (lsb - 1ULL));
        parity ^= (popcount64(a & strictly_above) & 1);
        rem ^= lsb;
    }
    return {parity ? -1.0 : 1.0, a ^ b};
}

// Reversion sign for a grade-k blade: (-1)^{k(k-1)/2}.
inline double reversion_sign(int grade) noexcept {
    const int swaps = (grade * (grade - 1)) / 2;
    return (swaps & 1) ? -1.0 : 1.0;
}

inline void validate_axis(int index) {
    if (index < 0 || index >= 64) {
        throw std::out_of_range("Cl(N,0) basis index must be in [0, 63]");
    }
}

// Sparse multivector in Euclidean Clifford algebra Cl(N, 0) (up to N = 64).
class Multivector {
public:
    using Storage = std::map<uint64_t, double>;

    Multivector() = default;

    explicit Multivector(double scalar) {
        if (std::abs(scalar) > kZeroTol) {
            terms_[0ULL] = scalar;
        }
    }

    static Multivector scalar(double value) {
        return Multivector(value);
    }

    static Multivector basis(int index, double coeff = 1.0) {
        validate_axis(index);
        Multivector mv;
        if (std::abs(coeff) > kZeroTol) {
            mv.terms_[1ULL << index] = coeff;
        }
        return mv;
    }

    static Multivector blade(uint64_t mask, double coeff = 1.0) {
        Multivector mv;
        if (std::abs(coeff) > kZeroTol) {
            mv.terms_[mask] = coeff;
        }
        return mv;
    }

    static Multivector from_vector(const std::vector<double>& coords) {
        if (coords.size() > 64) {
            throw std::out_of_range("Cl(N,0) vector dimension exceeds 64");
        }
        Multivector mv;
        for (size_t i = 0; i < coords.size(); ++i) {
            if (std::abs(coords[i]) > kZeroTol) {
                mv.terms_[1ULL << i] = coords[i];
            }
        }
        return mv;
    }

    const Storage& terms() const noexcept { return terms_; }

    double coeff(uint64_t mask) const noexcept {
        const auto it = terms_.find(mask);
        return (it == terms_.end()) ? 0.0 : it->second;
    }

    double scalar_part() const noexcept {
        return coeff(0ULL);
    }

    bool is_zero(double tol = kZeroTol) const noexcept {
        for (const auto& kv : terms_) {
            if (std::abs(kv.second) > tol) {
                return false;
            }
        }
        return true;
    }

    size_t num_terms() const noexcept { return terms_.size(); }

    void add_term(uint64_t mask, double value, double tol = kZeroTol) {
        if (std::abs(value) <= tol) {
            return;
        }
        auto it = terms_.find(mask);
        if (it == terms_.end()) {
            terms_[mask] = value;
        } else {
            const double updated = it->second + value;
            if (std::abs(updated) <= tol) {
                terms_.erase(it);
            } else {
                it->second = updated;
            }
        }
    }

    Multivector operator+() const { return *this; }

    Multivector operator-() const {
        Multivector res;
        for (const auto& kv : terms_) {
            res.terms_[kv.first] = -kv.second;
        }
        return res;
    }

    Multivector operator+(const Multivector& rhs) const {
        Multivector res = *this;
        for (const auto& kv : rhs.terms_) {
            res.add_term(kv.first, kv.second);
        }
        return res;
    }

    Multivector operator-(const Multivector& rhs) const {
        Multivector res = *this;
        for (const auto& kv : rhs.terms_) {
            res.add_term(kv.first, -kv.second);
        }
        return res;
    }

    Multivector& operator+=(const Multivector& rhs) {
        for (const auto& kv : rhs.terms_) {
            add_term(kv.first, kv.second);
        }
        return *this;
    }

    Multivector& operator-=(const Multivector& rhs) {
        for (const auto& kv : rhs.terms_) {
            add_term(kv.first, -kv.second);
        }
        return *this;
    }

    Multivector operator*(double s) const {
        if (std::abs(s) <= kZeroTol) {
            return Multivector();
        }
        Multivector res;
        for (const auto& kv : terms_) {
            res.add_term(kv.first, kv.second * s);
        }
        return res;
    }

    friend Multivector operator*(double s, const Multivector& mv) {
        return mv * s;
    }

    // Exact geometric product in Cl(N, 0).
    Multivector operator*(const Multivector& rhs) const {
        Multivector res;
        for (const auto& a : terms_) {
            for (const auto& b : rhs.terms_) {
                const auto prod = blade_product(a.first, b.first);
                res.add_term(prod.second, prod.first * a.second * b.second);
            }
        }
        return res;
    }

    // Outer (wedge) product: retains terms with disjoint blade masks (g = g_a + g_b).
    Multivector wedge(const Multivector& rhs) const {
        Multivector res;
        for (const auto& a : terms_) {
            for (const auto& b : rhs.terms_) {
                if ((a.first & b.first) == 0ULL) {
                    const auto prod = blade_product(a.first, b.first);
                    res.add_term(prod.second, prod.first * a.second * b.second);
                }
            }
        }
        return res;
    }

    // Inner product (symmetric grade-lowering contraction |g_a - g_b|).
    Multivector inner(const Multivector& rhs) const {
        Multivector res;
        for (const auto& a : terms_) {
            const int ga = blade_grade(a.first);
            for (const auto& b : rhs.terms_) {
                const int gb = blade_grade(b.first);
                const auto prod = blade_product(a.first, b.first);
                if (blade_grade(prod.second) == std::abs(ga - gb)) {
                    res.add_term(prod.second, prod.first * a.second * b.second);
                }
            }
        }
        return res;
    }

    // Reversion M^\dagger: reverses generator order in every blade.
    Multivector reverse() const {
        Multivector res;
        for (const auto& kv : terms_) {
            const double sign = reversion_sign(blade_grade(kv.first));
            res.terms_[kv.first] = sign * kv.second;
        }
        return res;
    }

    // Grade-k projection <M>_k.
    Multivector grade(int k) const {
        Multivector res;
        if (k < 0 || k > 64) {
            return res;
        }
        for (const auto& kv : terms_) {
            if (blade_grade(kv.first) == k) {
                res.terms_[kv.first] = kv.second;
            }
        }
        return res;
    }

    // Exact squared Euclidean multivector norm: <M^\dagger M>_0 = sum_I c_I^2.
    double norm_sq() const noexcept {
        double acc = 0.0;
        for (const auto& kv : terms_) {
            acc += kv.second * kv.second;
        }
        return acc;
    }

    double norm() const noexcept {
        return std::sqrt(norm_sq());
    }

    Multivector normalized() const {
        const double n = norm();
        if (n <= kZeroTol) {
            throw std::domain_error("Cannot normalize zero multivector");
        }
        return (*this) * (1.0 / n);
    }

    // Extract dense grade-1 vector coordinates of length dim.
    std::vector<double> to_vector(int dim) const {
        if (dim < 0 || dim > 64) {
            throw std::out_of_range("Vector dimension must be in [0, 64]");
        }
        std::vector<double> out(static_cast<size_t>(dim), 0.0);
        for (int i = 0; i < dim; ++i) {
            out[static_cast<size_t>(i)] = coeff(1ULL << i);
        }
        return out;
    }

    double distance_to(const Multivector& rhs) const {
        return (*this - rhs).norm();
    }

    std::string to_string() const {
        if (terms_.empty()) {
            return "0";
        }
        std::ostringstream oss;
        bool first = true;
        for (const auto& kv : terms_) {
            if (!first) {
                oss << (kv.second >= 0.0 ? " + " : " - ");
            } else if (kv.second < 0.0) {
                oss << "-";
            }
            oss << std::abs(kv.second);
            if (kv.first != 0ULL) {
                oss << "*e";
                for (int i = 0; i < 64; ++i) {
                    if ((kv.first >> i) & 1ULL) {
                        oss << "_" << i;
                    }
                }
            }
            first = false;
        }
        return oss.str();
    }

private:
    Storage terms_;
};

// Recursive constituent tree node for multi-level Clifford blade collapse:
// leaves hold multivectors (typically unit vectors), internal nodes fold
// children by geometric product (left-to-right, preserving exact order).
struct ConstituentNode {
    bool is_leaf = true;
    Multivector leaf;
    std::vector<ConstituentNode> children;

    static ConstituentNode from_mv(const Multivector& mv) {
        ConstituentNode node;
        node.is_leaf = true;
        node.leaf = mv;
        return node;
    }

    static ConstituentNode group(std::vector<ConstituentNode> items) {
        ConstituentNode node;
        node.is_leaf = false;
        node.children = std::move(items);
        return node;
    }
};

// Sequential geometric product of ordered multivectors: M_0 * M_1 * ... * M_{k-1}.
inline Multivector collapse_sequence(const std::vector<Multivector>& factors) {
    Multivector acc = Multivector::scalar(1.0);
    for (const auto& f : factors) {
        acc = acc * f;
    }
    return acc;
}

// 2-level constituent blade collapse: each inner clause is collapsed first,
// then the outer sequence of clause blades is collapsed left-to-right.
inline Multivector collapse_two_level(
    const std::vector<std::vector<Multivector>>& clauses,
    bool normalize_clauses = false
) {
    Multivector outer = Multivector::scalar(1.0);
    for (const auto& clause : clauses) {
        Multivector inner = collapse_sequence(clause);
        if (normalize_clauses && !inner.is_zero()) {
            inner = inner.normalized();
        }
        outer = outer * inner;
    }
    return outer;
}

// Recursive constituent blade collapse over an arbitrary nested tree.
inline Multivector collapse_recursive(const ConstituentNode& node) {
    if (node.is_leaf) {
        return node.leaf;
    }
    Multivector acc = Multivector::scalar(1.0);
    for (const auto& child : node.children) {
        acc = acc * collapse_recursive(child);
    }
    return acc;
}

// Closed-form grade-k back-product recovery: <K^\dagger * S>_k.
// For unit key blade K = R_1 * R_2 * ... * R_d and orthogonal subspace
// encoding S = sum_j K_j * v_j, <K^\dagger * S>_1 recovers v identically
// with zero crosstalk because all unmatched terms lie at odd grades >= 3.
inline Multivector back_product(
    const Multivector& key_blade,
    const Multivector& encoded,
    int target_grade = 1
) {
    return (key_blade.reverse() * encoded).grade(target_grade);
}

inline Multivector recover_grade1(
    const Multivector& key_blade,
    const Multivector& encoded
) {
    return back_product(key_blade, encoded, 1);
}

// Two-stage hierarchical recovery:
//   Stage 1: inner = <outer_key^\dagger * encoded>_{inner_grade}
//   Stage 2: value = <inner_key^\dagger * inner>_1
inline Multivector recover_two_stage(
    const Multivector& outer_key,
    const Multivector& inner_key,
    const Multivector& encoded,
    int inner_grade = 2
) {
    const Multivector inner = back_product(outer_key, encoded, inner_grade);
    return recover_grade1(inner_key, inner);
}

// Exact positional recovery from an ordered blade B = prefix * v * suffix
// where prefix and suffix are products of unit vectors:
//   <prefix^\dagger * B * suffix^\dagger>_1 == v.
inline Multivector recover_between(
    const Multivector& prefix,
    const Multivector& encoded,
    const Multivector& suffix
) {
    return (prefix.reverse() * encoded * suffix.reverse()).grade(1);
}

}  // namespace clifford
}  // namespace orthog_physguard

#endif  // ORTHOG_PHYSGUARD_CLIFFORD_HPP
