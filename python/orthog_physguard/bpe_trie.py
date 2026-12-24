# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Multi-Token BPE Prefix Trie for orthogonal subspace decoding.

Compatible with plain Python lists, NumPy arrays, PyTorch tensors, and
HuggingFace ``LogitsProcessor`` callbacks. Automatically accelerates through
the compiled C++17 native library when available.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

HARD_MASK_VALUE = -1e9


class InvalidPrefixError(RuntimeError):
    """Raised when a BPE prefix has no valid continuation and cannot stop safely via EOS."""


@dataclass(frozen=True)
class TrieMaskStepResult:
    """Explicit outcome of applying a BPE prefix-trie mask at a generation step."""
    masked_logits: Any
    allowed_count: int
    has_valid_continuation: bool
    should_stop: bool
    reason: str = ""


class _TrieNode:
    __slots__ = ("children", "is_terminal")

    def __init__(self) -> None:
        self.children: Dict[int, _TrieNode] = {}
        self.is_terminal: bool = False


class BPEPrefixTrie:
    """Prefix trie enforcing exact multi-token subspace membership."""

    def __init__(self, vocab_size: int, eos_token_id: int = -1) -> None:
        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if eos_token_id >= vocab_size:
            raise ValueError("eos_token_id must be < vocab_size")
        self.vocab_size = int(vocab_size)
        self.eos_token_id = int(eos_token_id)
        self._root = _TrieNode()
        self._cursor: Optional[_TrieNode] = self._root

        from .native_bridge import get_native_library

        native = get_native_library()
        self._native = native
        self._native_handle = native.trie_create(self.vocab_size, self.eos_token_id) if native else None

    def __del__(self) -> None:
        handle = getattr(self, "_native_handle", None)
        native = getattr(self, "_native", None)
        if handle is not None and native is not None:
            native.trie_destroy(handle)
            self._native_handle = None

    @property
    def is_dead(self) -> bool:
        return self._cursor is None

    def insert(self, token_seq: Sequence[int]) -> None:
        seq = [int(t) for t in token_seq]
        if not seq:
            raise ValueError("Cannot insert empty token sequence")
        node = self._root
        for tok in seq:
            if tok < 0 or tok >= self.vocab_size:
                raise ValueError(f"Token ID {tok} out of [0, {self.vocab_size})")
            nxt = node.children.get(tok)
            if nxt is None:
                nxt = _TrieNode()
                node.children[tok] = nxt
            node = nxt
        node.is_terminal = True
        if self._native_handle is not None and self._native is not None:
            self._native.trie_insert(self._native_handle, seq)

    @classmethod
    def from_phrases(
        cls,
        phrases: Iterable[str],
        tokenizer: Any,
        *,
        vocab_size: Optional[int] = None,
        eos_token_id: Optional[int] = None,
    ) -> "BPEPrefixTrie":
        """Build a prefix trie from text phrases and any tokenizer object."""
        if vocab_size is None:
            vocab_size = getattr(tokenizer, "vocab_size", None)
            if vocab_size is None:
                vocab_size = getattr(tokenizer, "n_vocab", None)
            if vocab_size is None:
                raise ValueError("vocab_size must be provided when tokenizer has no vocab_size/n_vocab attribute")
        if eos_token_id is None:
            eos_val = getattr(tokenizer, "eos_token_id", None)
            eos_token_id = int(eos_val) if eos_val is not None else -1
        trie = cls(int(vocab_size), int(eos_token_id))
        for phrase in phrases:
            ids = _encode_phrase(tokenizer, phrase)
            if ids:
                trie.insert(ids)
        return trie

    def reset(self) -> None:
        self._cursor = self._root
        if self._native_handle is not None and self._native is not None:
            self._native.trie_reset(self._native_handle)

    def is_terminal(self) -> bool:
        return self._cursor is not None and self._cursor.is_terminal

    def advance(self, token_id: int) -> bool:
        tok = int(token_id)
        if self._native_handle is not None and self._native is not None:
            self._native.trie_advance(self._native_handle, tok)
        if self._cursor is None or tok < 0 or tok >= self.vocab_size:
            self._cursor = None
            return False
        nxt = self._cursor.children.get(tok)
        if nxt is not None:
            self._cursor = nxt
            return True
        if self.eos_token_id >= 0 and tok == self.eos_token_id and self._cursor.is_terminal:
            self._cursor = None
            return True
        self._cursor = None
        return False

    def _allowed_at(self, node: Optional[_TrieNode]) -> List[int]:
        if node is None:
            return []
        allowed = set(node.children.keys())
        if node.is_terminal and self.eos_token_id >= 0:
            allowed.add(self.eos_token_id)
        return sorted(allowed)

    def _walk(self, prefix: Sequence[int]) -> Optional[_TrieNode]:
        node: Optional[_TrieNode] = self._root
        for raw_tok in prefix:
            tok = int(raw_tok)
            if node is None or tok < 0 or tok >= self.vocab_size:
                return None
            node = node.children.get(tok)
        return node

    def allowed_next_tokens(self) -> List[int]:
        return self._allowed_at(self._cursor)

    def allowed_after_prefix(self, prefix: Sequence[int]) -> List[int]:
        return self._allowed_at(self._walk(prefix))

    def is_valid_prefix(self, prefix: Sequence[int]) -> bool:
        return self._walk(prefix) is not None

    def contains(self, seq: Sequence[int]) -> bool:
        node = self._walk(seq)
        return node is not None and node.is_terminal

    def has_valid_continuation(self, prefix: Optional[Sequence[int]] = None) -> bool:
        allowed = self.allowed_after_prefix(prefix) if prefix is not None else self.allowed_next_tokens()
        return len(allowed) > 0

    def apply_logit_mask(
        self,
        logits: Any,
        lam: float = math.inf,
        *,
        hard: bool = False,
        prefix: Optional[Sequence[int]] = None,
        on_invalid_prefix: str = "stop_eos",
    ) -> Any:
        """Apply Hard (``hard=True`` or ``lam=+inf`` -> ``-1e9``) or Soft (``+lam``) mask.

        Safe invalid-prefix handling (``on_invalid_prefix``):
          - ``"stop_eos"`` (default): when no valid continuation exists in hard mode,
            route generation strictly to ``eos_token_id`` so decoding halts cleanly
            instead of emitting arbitrary ``argmax(-1e9) == token 0`` garbage. If
            ``eos_token_id < 0``, raises :class:`InvalidPrefixError`.
          - ``"raise"``: always raise :class:`InvalidPrefixError` on any invalid/dead prefix.

        Supports Python lists (returns new list), NumPy 1D arrays (returns copy),
        and PyTorch 1D tensors (returns copy, preserving dtype/device/grad).
        """
        if on_invalid_prefix not in ("stop_eos", "raise"):
            raise ValueError("on_invalid_prefix must be 'stop_eos' or 'raise'")
        lam_f = float(lam)
        if math.isnan(lam_f) or lam_f < 0.0:
            raise ValueError("lam must be non-negative (or +inf for hard masking)")
        use_hard = hard or (math.isinf(lam_f) and lam_f > 0.0)
        allowed = self.allowed_after_prefix(prefix) if prefix is not None else self.allowed_next_tokens()

        if not allowed:
            if on_invalid_prefix == "raise":
                raise InvalidPrefixError(
                    "No valid continuation exists in BPEPrefixTrie for the current prefix."
                )
            if use_hard:
                if self.eos_token_id < 0:
                    raise InvalidPrefixError(
                        "No valid continuation exists in BPEPrefixTrie and no eos_token_id is "
                        "configured to stop generation safely."
                    )
                # Force safe immediate stop by allowing strictly EOS
                allowed = [self.eos_token_id]

        # PyTorch tensor support without hard import dependency
        if type(logits).__module__.startswith("torch"):
            import torch

            if logits.ndim != 1 or logits.shape[0] != self.vocab_size:
                raise ValueError(f"Expected 1D tensor of length {self.vocab_size}, got {tuple(logits.shape)}")
            if use_hard:
                mask = torch.full_like(logits, float(HARD_MASK_VALUE))
                if allowed:
                    idx = torch.tensor(allowed, dtype=torch.long, device=logits.device)
                    mask.index_copy_(0, idx, logits.index_select(0, idx))
                    if len(allowed) == 1 and allowed[0] == self.eos_token_id and float(mask[self.eos_token_id]) <= HARD_MASK_VALUE:
                        mask[self.eos_token_id] = 0.0
                return mask
            out = logits.clone()
            if allowed and lam_f > 0.0:
                idx = torch.tensor(allowed, dtype=torch.long, device=logits.device)
                out.index_add_(0, idx, torch.full((len(allowed),), lam_f, dtype=logits.dtype, device=logits.device))
            return out

        # NumPy array support without hard import dependency
        if type(logits).__module__.startswith("numpy"):
            import numpy as np

            if logits.ndim != 1 or logits.shape[0] != self.vocab_size:
                raise ValueError(f"Expected 1D array of length {self.vocab_size}, got {logits.shape}")
            if use_hard:
                out = np.full_like(logits, HARD_MASK_VALUE)
                if allowed:
                    idx = np.asarray(allowed, dtype=np.intp)
                    out[idx] = logits[idx]
                    if len(allowed) == 1 and allowed[0] == self.eos_token_id and float(out[self.eos_token_id]) <= HARD_MASK_VALUE:
                        out[self.eos_token_id] = 0.0
                return out
            out = np.array(logits, copy=True)
            if allowed and lam_f > 0.0:
                out[np.asarray(allowed, dtype=np.intp)] += lam_f
            return out

        # Plain Python sequence
        if len(logits) != self.vocab_size:
            raise ValueError(f"Expected logits of length {self.vocab_size}, got {len(logits)}")
        if use_hard:
            allowed_set = set(allowed)
            out_hard = [float(logits[i]) if i in allowed_set else float(HARD_MASK_VALUE) for i in range(self.vocab_size)]
            if len(allowed) == 1 and allowed[0] == self.eos_token_id and out_hard[self.eos_token_id] <= HARD_MASK_VALUE:
                out_hard[self.eos_token_id] = 0.0
            return out_hard
        out_list = [float(v) for v in logits]
        if lam_f > 0.0:
            for tok in allowed:
                out_list[tok] += lam_f
        return out_list

    def apply_logit_mask_checked(
        self,
        logits: Any,
        lam: float = math.inf,
        *,
        hard: bool = False,
        prefix: Optional[Sequence[int]] = None,
        on_invalid_prefix: str = "stop_eos",
    ) -> TrieMaskStepResult:
        """Apply logit mask and return explicit continuation / safe-stop diagnostics."""
        raw_allowed = self.allowed_after_prefix(prefix) if prefix is not None else self.allowed_next_tokens()
        if not raw_allowed:
            masked = self.apply_logit_mask(
                logits, lam=lam, hard=hard, prefix=prefix, on_invalid_prefix=on_invalid_prefix
            )
            return TrieMaskStepResult(
                masked_logits=masked,
                allowed_count=0,
                has_valid_continuation=False,
                should_stop=True,
                reason="Invalid or dead prefix: no valid trie continuation; routed safely to EOS.",
            )
        masked = self.apply_logit_mask(
            logits, lam=lam, hard=hard, prefix=prefix, on_invalid_prefix=on_invalid_prefix
        )
        return TrieMaskStepResult(
            masked_logits=masked,
            allowed_count=len(raw_allowed),
            has_valid_continuation=True,
            should_stop=False,
            reason="",
        )

    def make_logits_processor(
        self,
        prompt_length: int,
        *,
        lam: float = math.inf,
        hard: bool = False,
    ) -> Callable[[Any, Any], Any]:
        """Create a HuggingFace-compatible ``LogitsProcessor(input_ids, scores)``."""
        def _processor(input_ids: Any, scores: Any) -> Any:
            batch_size = len(scores)
            out_rows = []
            for b in range(batch_size):
                seq = input_ids[b][prompt_length:]
                prefix = seq.tolist() if hasattr(seq, "tolist") else list(seq)
                out_rows.append(self.apply_logit_mask(scores[b], lam=lam, hard=hard, prefix=prefix))
            if type(scores).__module__.startswith("torch"):
                import torch
                return torch.stack(out_rows, dim=0)
            if type(scores).__module__.startswith("numpy"):
                import numpy as np
                return np.stack(out_rows, axis=0)
            return out_rows

        return _processor


def _encode_phrase(tokenizer: Any, phrase: str) -> List[int]:
    if hasattr(tokenizer, "encode"):
        try:
            ids = tokenizer.encode(phrase, add_special_tokens=False)
        except TypeError:
            ids = tokenizer.encode(phrase)
        return [int(t) for t in ids]
    if callable(tokenizer):
        result = tokenizer(phrase)
        if isinstance(result, dict) and "input_ids" in result:
            return [int(t) for t in result["input_ids"]]
        return [int(t) for t in result]
    raise TypeError("tokenizer must provide an .encode() method or be callable")
