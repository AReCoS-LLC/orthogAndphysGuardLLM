# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Automatic ctypes bridge for the native C++17 orthog_physguard_core library.

Falls back cleanly to pure-Python implementations when the shared library has
not yet been compiled for the current platform.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple


def _library_candidates() -> List[Path]:
    names: List[str]
    if sys.platform.startswith("win"):
        names = ["orthog_physguard_core.dll", "liborthog_physguard_core.dll"]
    elif sys.platform == "darwin":
        names = ["liborthog_physguard_core.dylib", "orthog_physguard_core.dylib"]
    else:
        names = ["liborthog_physguard_core.so", "orthog_physguard_core.so"]

    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent.parent
    search_dirs = [
        pkg_dir,
        repo_root / "build",
        repo_root / "build" / "Release",
        repo_root / "build" / "Debug",
        repo_root / "build" / "lib",
        repo_root / "cpp" / "build",
        repo_root / "cpp" / "build" / "Release",
    ]
    env_override = os.environ.get("ORTHOG_PHYSGUARD_LIB")
    candidates: List[Path] = []
    if env_override:
        candidates.append(Path(env_override))
    for directory in search_dirs:
        for name in names:
            candidates.append(directory / name)
    return candidates


class NativeLibrary:
    """Thin typed wrapper over the extern \"C\" ABI in cpp/src/c_api.cpp."""

    def __init__(self, path: Path) -> None:
        self.path = path
        lib = ctypes.CDLL(str(path))
        self._lib = lib

        lib.opg_version.argtypes = []
        lib.opg_version.restype = ctypes.c_char_p

        lib.opg_si_verify.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        lib.opg_si_verify.restype = ctypes.c_int

        lib.opg_trie_create.argtypes = [ctypes.c_int32, ctypes.c_int32]
        lib.opg_trie_create.restype = ctypes.c_void_p

        lib.opg_trie_destroy.argtypes = [ctypes.c_void_p]
        lib.opg_trie_destroy.restype = None

        lib.opg_trie_insert.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
        ]
        lib.opg_trie_insert.restype = ctypes.c_int

        lib.opg_trie_reset.argtypes = [ctypes.c_void_p]
        lib.opg_trie_reset.restype = ctypes.c_int

        lib.opg_trie_advance.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.opg_trie_advance.restype = ctypes.c_int

        lib.opg_trie_is_terminal.argtypes = [ctypes.c_void_p]
        lib.opg_trie_is_terminal.restype = ctypes.c_int

        lib.opg_trie_allowed_tokens.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
        ]
        lib.opg_trie_allowed_tokens.restype = ctypes.c_int32

        lib.opg_trie_apply_mask.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_int,
        ]
        lib.opg_trie_apply_mask.restype = ctypes.c_int32

        lib.opg_trie_apply_mask_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_int,
        ]
        lib.opg_trie_apply_mask_f32.restype = ctypes.c_int32

    def version(self) -> str:
        raw = self._lib.opg_version()
        return raw.decode("utf-8") if raw else ""

    def si_verify(self, expr: str) -> Tuple[bool, Tuple[int, int, int, int, int, int, int], str]:
        dims = (ctypes.c_int * 7)()
        err_buf = ctypes.create_string_buffer(512)
        rc = self._lib.opg_si_verify(expr.encode("utf-8"), dims, err_buf, len(err_buf))
        if rc < 0:
            raise RuntimeError(f"Native opg_si_verify failed (rc={rc}): {err_buf.value.decode('utf-8', 'replace')}")
        dim_tuple = tuple(int(dims[i]) for i in range(7))
        return (rc == 1, dim_tuple, err_buf.value.decode("utf-8", "replace"))  # type: ignore[return-value]

    def trie_create(self, vocab_size: int, eos_token_id: int = -1) -> int:
        handle = self._lib.opg_trie_create(ctypes.c_int32(vocab_size), ctypes.c_int32(eos_token_id))
        if not handle:
            raise RuntimeError("Native opg_trie_create returned NULL")
        return int(handle)

    def trie_destroy(self, handle: int) -> None:
        self._lib.opg_trie_destroy(ctypes.c_void_p(handle))

    def trie_insert(self, handle: int, tokens: Sequence[int]) -> None:
        arr = (ctypes.c_int32 * len(tokens))(*[int(t) for t in tokens])
        rc = self._lib.opg_trie_insert(ctypes.c_void_p(handle), arr, ctypes.c_int32(len(tokens)))
        if rc != 0:
            raise RuntimeError(f"Native opg_trie_insert failed (rc={rc})")

    def trie_reset(self, handle: int) -> None:
        rc = self._lib.opg_trie_reset(ctypes.c_void_p(handle))
        if rc != 0:
            raise RuntimeError(f"Native opg_trie_reset failed (rc={rc})")

    def trie_advance(self, handle: int, token_id: int) -> bool:
        rc = self._lib.opg_trie_advance(ctypes.c_void_p(handle), ctypes.c_int32(token_id))
        if rc < 0:
            raise RuntimeError(f"Native opg_trie_advance failed (rc={rc})")
        return rc == 1

    def trie_is_terminal(self, handle: int) -> bool:
        rc = self._lib.opg_trie_is_terminal(ctypes.c_void_p(handle))
        if rc < 0:
            raise RuntimeError(f"Native opg_trie_is_terminal failed (rc={rc})")
        return rc == 1

    def trie_allowed_tokens(self, handle: int) -> List[int]:
        count = self._lib.opg_trie_allowed_tokens(ctypes.c_void_p(handle), None, 0)
        if count < 0:
            raise RuntimeError(f"Native opg_trie_allowed_tokens failed (rc={count})")
        if count == 0:
            return []
        buf = (ctypes.c_int32 * count)()
        got = self._lib.opg_trie_allowed_tokens(ctypes.c_void_p(handle), buf, count)
        if got < 0:
            raise RuntimeError(f"Native opg_trie_allowed_tokens failed (rc={got})")
        return [int(buf[i]) for i in range(min(count, got))]

    def trie_apply_mask_f64(
        self, handle: int, buf: ctypes.Array, vocab_size: int, lam: float, hard: bool
    ) -> int:
        rc = self._lib.opg_trie_apply_mask(
            ctypes.c_void_p(handle),
            ctypes.cast(buf, ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int32(vocab_size),
            ctypes.c_double(lam),
            ctypes.c_int(1 if hard else 0),
        )
        if rc < 0:
            raise RuntimeError(f"Native opg_trie_apply_mask failed (rc={rc})")
        return int(rc)

    def trie_apply_mask_f32(
        self, handle: int, buf: ctypes.Array, vocab_size: int, lam: float, hard: bool
    ) -> int:
        rc = self._lib.opg_trie_apply_mask_f32(
            ctypes.c_void_p(handle),
            ctypes.cast(buf, ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int32(vocab_size),
            ctypes.c_float(lam),
            ctypes.c_int(1 if hard else 0),
        )
        if rc < 0:
            raise RuntimeError(f"Native opg_trie_apply_mask_f32 failed (rc={rc})")
        return int(rc)


_CACHE_LOADED = False
_CACHED_LIB: Optional[NativeLibrary] = None


def get_native_library(*, reload: bool = False) -> Optional[NativeLibrary]:
    """Load and cache the native C++17 shared library if present."""
    global _CACHE_LOADED, _CACHED_LIB
    if _CACHE_LOADED and not reload:
        return _CACHED_LIB
    _CACHE_LOADED = True
    _CACHED_LIB = None
    for candidate in _library_candidates():
        if candidate.is_file():
            try:
                _CACHED_LIB = NativeLibrary(candidate)
                return _CACHED_LIB
            except OSError:
                continue
    return None


def is_native_available() -> bool:
    return get_native_library() is not None
