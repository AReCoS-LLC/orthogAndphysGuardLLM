// SPDX-License-Identifier: AGPL-3.0-only OR Commercial
// Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
#ifndef ORTHOG_PHYSGUARD_BPE_TRIE_HPP
#define ORTHOG_PHYSGUARD_BPE_TRIE_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace orthog_physguard {
namespace bpe {

constexpr double kHardMaskValue = -1e9;
constexpr float kHardMaskValueF32 = -1e9f;

// High-speed Multi-Token BPE Prefix Trie for orthogonal subspace decoding.
// Supports arbitrary vocab_size, stateful cursor tracking, stateless prefix
// lookup, Hard masking (lambda = +inf -> -1e9 on disallowed tokens), and Soft
// orthogonal coupling (finite lambda >= 0 -> +lambda on allowed tokens).
class BPEPrefixTrie {
public:
    explicit BPEPrefixTrie(int32_t vocab_size, int32_t eos_token_id = -1)
        : vocab_size_(vocab_size), eos_token_id_(eos_token_id), cursor_(0) {
        if (vocab_size_ <= 0) {
            throw std::invalid_argument("vocab_size must be positive");
        }
        if (eos_token_id_ >= vocab_size_) {
            throw std::out_of_range("eos_token_id must be < vocab_size");
        }
        nodes_.emplace_back();
    }

    int32_t vocab_size() const noexcept { return vocab_size_; }
    int32_t eos_token_id() const noexcept { return eos_token_id_; }
    int32_t num_nodes() const noexcept { return static_cast<int32_t>(nodes_.size()); }
    int32_t cursor() const noexcept { return cursor_; }
    bool is_dead() const noexcept { return cursor_ < 0; }
    bool has_valid_continuation() const { return !allowed_next_tokens().empty(); }

    void insert(const std::vector<int32_t>& token_seq) {
        if (token_seq.empty()) {
            throw std::invalid_argument("Cannot insert empty token sequence");
        }
        int32_t node_id = 0;
        for (int32_t tok : token_seq) {
            if (tok < 0 || tok >= vocab_size_) {
                throw std::out_of_range("Token ID out of [0, vocab_size)");
            }
            const int32_t child = find_child(node_id, tok);
            if (child >= 0) {
                node_id = child;
            } else {
                const int32_t next_id = static_cast<int32_t>(nodes_.size());
                nodes_.emplace_back();
                insert_child(node_id, tok, next_id);
                node_id = next_id;
            }
        }
        nodes_[static_cast<size_t>(node_id)].is_terminal = true;
    }

    void reset() noexcept {
        cursor_ = 0;
    }

    bool is_terminal() const noexcept {
        if (cursor_ < 0) {
            return false;
        }
        return nodes_[static_cast<size_t>(cursor_)].is_terminal;
    }

    // Advance the decoding cursor along token_id.
    // If token_id matches eos_token_id on a terminal node, transitions remain
    // valid and move to the dead state (sequence completed).
    // Returns true iff the transition belonged to the allowed subspace.
    bool advance(int32_t token_id) noexcept {
        if (cursor_ < 0 || token_id < 0 || token_id >= vocab_size_) {
            cursor_ = -1;
            return false;
        }
        const int32_t child = find_child(cursor_, token_id);
        if (child >= 0) {
            cursor_ = child;
            return true;
        }
        if (eos_token_id_ >= 0 && token_id == eos_token_id_ &&
            nodes_[static_cast<size_t>(cursor_)].is_terminal) {
            cursor_ = -1;
            return true;
        }
        cursor_ = -1;
        return false;
    }

    // Returns sorted allowed next token IDs at the current cursor node.
    std::vector<int32_t> allowed_next_tokens() const {
        return allowed_at(cursor_);
    }

    // Stateless lookup of allowed next token IDs after a prefix sequence.
    std::vector<int32_t> allowed_after_prefix(const std::vector<int32_t>& prefix) const {
        const int32_t node_id = walk_prefix(prefix);
        return allowed_at(node_id);
    }

    bool is_valid_prefix(const std::vector<int32_t>& prefix) const noexcept {
        return walk_prefix(prefix) >= 0;
    }

    bool contains(const std::vector<int32_t>& seq) const noexcept {
        const int32_t node_id = walk_prefix(seq);
        return node_id >= 0 && nodes_[static_cast<size_t>(node_id)].is_terminal;
    }

    // In-place orthogonal subspace logit projection (double precision).
    // - hard == true or lambda == +inf: disallowed logits set to -1e9.
    // - finite lambda >= 0: allowed logits shifted by +lambda.
    // Safe invalid-prefix handling: when no valid continuation exists at the
    // current cursor (dead state / invalid prefix), if eos_token_id >= 0 we
    // mask all non-EOS tokens to -1e9 and preserve/set EOS so generation stops
    // safely instead of emitting arbitrary argmax(-1e9) garbage tokens.
    // Returns the number of valid trie continuations (0 signals stop/invalid).
    int32_t apply_logit_mask(
        double* logits,
        int32_t size,
        double lambda,
        bool hard
    ) const {
        if (logits == nullptr) {
            throw std::invalid_argument("logits pointer is null");
        }
        if (size != vocab_size_) {
            throw std::invalid_argument("logits length does not match vocab_size");
        }
        if (std::isnan(lambda) || lambda < 0.0) {
            throw std::invalid_argument("lambda must be non-negative (or +inf for hard mask)");
        }
        const bool use_hard = hard || (std::isinf(lambda) && lambda > 0.0);
        const std::vector<int32_t> allowed = allowed_next_tokens();
        if (allowed.empty()) {
            // Safe stop on invalid prefix / dead state: never leave all logits equal
            // to -1e9 (which silently selects token 0). Route strictly to EOS if set.
            if (use_hard && eos_token_id_ >= 0) {
                const std::vector<int32_t> stop_only = {eos_token_id_};
                apply_hard_impl(logits, size, stop_only, kHardMaskValue);
                if (logits[eos_token_id_] <= kHardMaskValue) {
                    logits[eos_token_id_] = 0.0;
                }
            } else if (use_hard) {
                throw std::runtime_error(
                    "BPEPrefixTrie has no valid continuation at current cursor and no eos_token_id is configured to stop generation safely");
            }
            return 0;
        }
        if (use_hard) {
            apply_hard_impl(logits, size, allowed, kHardMaskValue);
        } else {
            for (int32_t tok : allowed) {
                logits[tok] += lambda;
            }
        }
        return static_cast<int32_t>(allowed.size());
    }

    // In-place orthogonal subspace logit projection (float32, zero-copy for PyTorch).
    int32_t apply_logit_mask_f32(
        float* logits,
        int32_t size,
        float lambda,
        bool hard
    ) const {
        if (logits == nullptr) {
            throw std::invalid_argument("logits pointer is null");
        }
        if (size != vocab_size_) {
            throw std::invalid_argument("logits length does not match vocab_size");
        }
        if (std::isnan(lambda) || lambda < 0.0f) {
            throw std::invalid_argument("lambda must be non-negative (or +inf for hard mask)");
        }
        const bool use_hard = hard || (std::isinf(lambda) && lambda > 0.0f);
        const std::vector<int32_t> allowed = allowed_next_tokens();
        if (allowed.empty()) {
            if (use_hard && eos_token_id_ >= 0) {
                const std::vector<int32_t> stop_only = {eos_token_id_};
                apply_hard_impl(logits, size, stop_only, kHardMaskValueF32);
                if (logits[eos_token_id_] <= kHardMaskValueF32) {
                    logits[eos_token_id_] = 0.0f;
                }
            } else if (use_hard) {
                throw std::runtime_error(
                    "BPEPrefixTrie has no valid continuation at current cursor and no eos_token_id is configured to stop generation safely");
            }
            return 0;
        }
        if (use_hard) {
            apply_hard_impl(logits, size, allowed, kHardMaskValueF32);
        } else {
            for (int32_t tok : allowed) {
                logits[tok] += lambda;
            }
        }
        return static_cast<int32_t>(allowed.size());
    }

private:
    struct Node {
        // Sorted by token_id for compact memory and O(log deg) lookup.
        std::vector<std::pair<int32_t, int32_t>> children;
        bool is_terminal = false;
    };

    int32_t find_child(int32_t node_id, int32_t token_id) const noexcept {
        const auto& kids = nodes_[static_cast<size_t>(node_id)].children;
        auto it = std::lower_bound(
            kids.begin(), kids.end(), token_id,
            [](const std::pair<int32_t, int32_t>& edge, int32_t key) {
                return edge.first < key;
            });
        if (it != kids.end() && it->first == token_id) {
            return it->second;
        }
        return -1;
    }

    void insert_child(int32_t node_id, int32_t token_id, int32_t child_id) {
        auto& kids = nodes_[static_cast<size_t>(node_id)].children;
        auto it = std::lower_bound(
            kids.begin(), kids.end(), token_id,
            [](const std::pair<int32_t, int32_t>& edge, int32_t key) {
                return edge.first < key;
            });
        kids.insert(it, {token_id, child_id});
    }

    int32_t walk_prefix(const std::vector<int32_t>& prefix) const noexcept {
        int32_t node_id = 0;
        for (int32_t tok : prefix) {
            if (tok < 0 || tok >= vocab_size_) {
                return -1;
            }
            node_id = find_child(node_id, tok);
            if (node_id < 0) {
                return -1;
            }
        }
        return node_id;
    }

    std::vector<int32_t> allowed_at(int32_t node_id) const {
        std::vector<int32_t> out;
        if (node_id < 0) {
            return out;
        }
        const auto& node = nodes_[static_cast<size_t>(node_id)];
        out.reserve(node.children.size() + (node.is_terminal && eos_token_id_ >= 0 ? 1u : 0u));
        bool has_eos = false;
        for (const auto& edge : node.children) {
            out.push_back(edge.first);
            if (edge.first == eos_token_id_) {
                has_eos = true;
            }
        }
        if (node.is_terminal && eos_token_id_ >= 0 && !has_eos) {
            auto it = std::lower_bound(out.begin(), out.end(), eos_token_id_);
            out.insert(it, eos_token_id_);
        }
        return out;
    }

    template <typename T>
    static void apply_hard_impl(
        T* logits,
        int32_t size,
        const std::vector<int32_t>& sorted_allowed,
        T mask_value
    ) noexcept {
        size_t j = 0;
        const size_t n = sorted_allowed.size();
        for (int32_t i = 0; i < size; ++i) {
            if (j < n && sorted_allowed[j] == i) {
                ++j;
            } else {
                logits[i] = mask_value;
            }
        }
    }

    int32_t vocab_size_;
    int32_t eos_token_id_;
    int32_t cursor_;
    std::vector<Node> nodes_;
};

}  // namespace bpe
}  // namespace orthog_physguard

#endif  // ORTHOG_PHYSGUARD_BPE_TRIE_HPP
