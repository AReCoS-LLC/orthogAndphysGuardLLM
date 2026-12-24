// SPDX-License-Identifier: AGPL-3.0-only OR Commercial
// Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)

#include "orthog_physguard/bpe_trie.hpp"
#include "orthog_physguard/si_dimensions.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(OPG_BUILDING_SHARED)
#    define OPG_API __declspec(dllexport)
#  else
#    define OPG_API __declspec(dllimport)
#  endif
#else
#  define OPG_API __attribute__((visibility("default")))
#endif

namespace {

void copy_error(const std::string& msg, char* buf, int buf_len) noexcept {
    if (buf == nullptr || buf_len <= 0) {
        return;
    }
    const size_t max_copy = static_cast<size_t>(buf_len - 1);
    const size_t n = std::min(msg.size(), max_copy);
    if (n > 0) {
        std::memcpy(buf, msg.data(), n);
    }
    buf[n] = '\0';
}

}  // namespace

extern "C" {

OPG_API const char* opg_version(void) {
    return "0.1.0";
}

// Verify a physical equation using exact 7D SI dimensional analysis.
// Returns:
//   1  -> dimensionally valid (writes 7 exponents to out_dims_7 if non-null)
//   0  -> dimensionally invalid or syntax error (writes message to out_error)
//  -1  -> invalid argument (null expr) or internal failure
OPG_API int opg_si_verify(
    const char* expr,
    int* out_dims_7,
    char* out_error,
    int error_buf_len
) {
    if (expr == nullptr) {
        copy_error("expr pointer is null", out_error, error_buf_len);
        return -1;
    }
    try {
        const auto res = orthog_physguard::si::verify_equation(std::string(expr));
        if (out_dims_7 != nullptr) {
            for (int i = 0; i < 7; ++i) {
                out_dims_7[i] = res.dims.exp[static_cast<size_t>(i)];
            }
        }
        if (res.valid) {
            copy_error("", out_error, error_buf_len);
            return 1;
        }
        copy_error(res.error, out_error, error_buf_len);
        return 0;
    } catch (const std::exception& ex) {
        copy_error(ex.what(), out_error, error_buf_len);
        return -1;
    } catch (...) {
        copy_error("Unknown native exception", out_error, error_buf_len);
        return -1;
    }
}

OPG_API void* opg_trie_create(int32_t vocab_size, int32_t eos_token_id) {
    try {
        return static_cast<void*>(
            new orthog_physguard::bpe::BPEPrefixTrie(vocab_size, eos_token_id));
    } catch (...) {
        return nullptr;
    }
}

OPG_API void opg_trie_destroy(void* handle) {
    if (handle != nullptr) {
        delete static_cast<orthog_physguard::bpe::BPEPrefixTrie*>(handle);
    }
}

OPG_API int opg_trie_insert(void* handle, const int32_t* tokens, int32_t length) {
    if (handle == nullptr || tokens == nullptr || length <= 0) {
        return -1;
    }
    try {
        auto* trie = static_cast<orthog_physguard::bpe::BPEPrefixTrie*>(handle);
        std::vector<int32_t> seq(tokens, tokens + length);
        trie->insert(seq);
        return 0;
    } catch (...) {
        return -2;
    }
}

OPG_API int opg_trie_reset(void* handle) {
    if (handle == nullptr) {
        return -1;
    }
    static_cast<orthog_physguard::bpe::BPEPrefixTrie*>(handle)->reset();
    return 0;
}

OPG_API int opg_trie_advance(void* handle, int32_t token_id) {
    if (handle == nullptr) {
        return -1;
    }
    auto* trie = static_cast<orthog_physguard::bpe::BPEPrefixTrie*>(handle);
    return trie->advance(token_id) ? 1 : 0;
}

OPG_API int opg_trie_is_terminal(void* handle) {
    if (handle == nullptr) {
        return -1;
    }
    auto* trie = static_cast<orthog_physguard::bpe::BPEPrefixTrie*>(handle);
    return trie->is_terminal() ? 1 : 0;
}

// Writes up to max_count allowed next token IDs into out_tokens.
// Always returns the full count of allowed tokens (or negative on bad handle).
OPG_API int32_t opg_trie_allowed_tokens(
    void* handle,
    int32_t* out_tokens,
    int32_t max_count
) {
    if (handle == nullptr) {
        return -1;
    }
    try {
        auto* trie = static_cast<orthog_physguard::bpe::BPEPrefixTrie*>(handle);
        const auto allowed = trie->allowed_next_tokens();
        if (out_tokens != nullptr && max_count > 0) {
            const size_t n = std::min(allowed.size(), static_cast<size_t>(max_count));
            if (n > 0) {
                std::memcpy(out_tokens, allowed.data(), n * sizeof(int32_t));
            }
        }
        return static_cast<int32_t>(allowed.size());
    } catch (...) {
        return -2;
    }
}

// Applies Hard (hard != 0 or lambda == +inf -> -1e9) or Soft (+lambda)
// orthogonal subspace logit projection in-place on double[vocab_size].
// Returns allowed token count (>= 0), or negative on error.
OPG_API int32_t opg_trie_apply_mask(
    void* handle,
    double* logits,
    int32_t vocab_size,
    double lambda,
    int hard
) {
    if (handle == nullptr) {
        return -1;
    }
    try {
        auto* trie = static_cast<orthog_physguard::bpe::BPEPrefixTrie*>(handle);
        return trie->apply_logit_mask(logits, vocab_size, lambda, hard != 0);
    } catch (...) {
        return -2;
    }
}

// Applies Hard or Soft orthogonal subspace logit projection in-place on float[vocab_size].
OPG_API int32_t opg_trie_apply_mask_f32(
    void* handle,
    float* logits,
    int32_t vocab_size,
    float lambda,
    int hard
) {
    if (handle == nullptr) {
        return -1;
    }
    try {
        auto* trie = static_cast<orthog_physguard::bpe::BPEPrefixTrie*>(handle);
        return trie->apply_logit_mask_f32(logits, vocab_size, lambda, hard != 0);
    } catch (...) {
        return -2;
    }
}

}  // extern "C"
