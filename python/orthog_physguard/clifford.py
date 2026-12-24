# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Exact Euclidean Clifford algebra Cl(N, 0) engine.

Basis generators satisfy e_i^2 = +1 and e_i e_j = -e_j e_i (i != j).
Blades are represented canonically by non-negative Python integer bitmasks
(bit i set iff e_i is present in ascending index order), supporting
arbitrary N without fixed bit-width limits.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Mapping, Sequence, Tuple, Union

ZERO_TOL = 1e-15


def blade_grade(mask: int) -> int:
    """Return exact grade k (number of generator indices) of blade bitmask."""
    if mask < 0:
        raise ValueError("Blade bitmask must be non-negative")
    return mask.bit_count()


def blade_product(a: int, b: int) -> Tuple[float, int]:
    """Multiply two canonical Cl(N, 0) basis blades.

    Returns ``(sign, result_mask)`` where ``sign`` is ``+1.0`` or ``-1.0``.
    The transposition count equals ``|{(i, j) : i in a, j in b, i > j}|``,
    and shared axes cancel via ``e_i^2 = +1`` via XOR.
    """
    if a < 0 or b < 0:
        raise ValueError("Blade bitmasks must be non-negative")
    parity = 0
    rem = b
    while rem:
        lsb = rem & -rem
        # Shift right past the lsb bit: all remaining bits in `a` are strictly above lsb.
        shift = lsb.bit_length()
        parity ^= (a >> shift).bit_count() & 1
        rem ^= lsb
    return (-1.0 if parity else 1.0, a ^ b)


def reversion_sign(grade: int) -> float:
    """Return reversion sign ``(-1)^{k(k-1)/2}`` for a grade-k blade."""
    swaps = (grade * (grade - 1)) // 2
    return -1.0 if (swaps & 1) else 1.0


class Multivector:
    """Sparse multivector over R in positive-definite Cl(N, 0)."""

    __slots__ = ("_terms",)

    def __init__(self, terms: Mapping[int, float] | None = None, *, tol: float = ZERO_TOL) -> None:
        self._terms: Dict[int, float] = {}
        if terms:
            for mask, coeff in terms.items():
                if mask < 0:
                    raise ValueError(f"Blade bitmask must be non-negative, got {mask}")
                c = float(coeff)
                if abs(c) > tol:
                    self._terms[int(mask)] = c

    @classmethod
    def scalar(cls, value: float) -> "Multivector":
        return cls({0: float(value)})

    @classmethod
    def basis(cls, index: int, coeff: float = 1.0) -> "Multivector":
        if index < 0:
            raise ValueError(f"Basis index must be non-negative, got {index}")
        return cls({1 << index: float(coeff)})

    @classmethod
    def blade(cls, mask: int, coeff: float = 1.0) -> "Multivector":
        return cls({mask: float(coeff)})

    @classmethod
    def from_vector(cls, coords: Sequence[float]) -> "Multivector":
        terms = {1 << i: float(v) for i, v in enumerate(coords) if abs(float(v)) > ZERO_TOL}
        return cls(terms)

    @property
    def terms(self) -> Dict[int, float]:
        return dict(self._terms)

    def coeff(self, mask: int) -> float:
        return self._terms.get(mask, 0.0)

    def scalar_part(self) -> float:
        return self._terms.get(0, 0.0)

    def is_zero(self, tol: float = ZERO_TOL) -> bool:
        return all(abs(c) <= tol for c in self._terms.values())

    def __bool__(self) -> bool:
        return not self.is_zero()

    def __pos__(self) -> "Multivector":
        return Multivector(self._terms)

    def __neg__(self) -> "Multivector":
        return Multivector({m: -c for m, c in self._terms.items()})

    def __add__(self, other: Union["Multivector", float, int]) -> "Multivector":
        rhs = other if isinstance(other, Multivector) else Multivector.scalar(float(other))
        merged = dict(self._terms)
        for m, c in rhs._terms.items():
            merged[m] = merged.get(m, 0.0) + c
        return Multivector(merged)

    def __radd__(self, other: Union[float, int]) -> "Multivector":
        return self.__add__(other)

    def __sub__(self, other: Union["Multivector", float, int]) -> "Multivector":
        rhs = other if isinstance(other, Multivector) else Multivector.scalar(float(other))
        merged = dict(self._terms)
        for m, c in rhs._terms.items():
            merged[m] = merged.get(m, 0.0) - c
        return Multivector(merged)

    def __rsub__(self, other: Union[float, int]) -> "Multivector":
        return Multivector.scalar(float(other)).__sub__(self)

    def __mul__(self, other: Union["Multivector", float, int]) -> "Multivector":
        if isinstance(other, (int, float)):
            s = float(other)
            if abs(s) <= ZERO_TOL:
                return Multivector()
            return Multivector({m: c * s for m, c in self._terms.items()})
        if not isinstance(other, Multivector):
            return NotImplemented
        acc: Dict[int, float] = {}
        for ma, ca in self._terms.items():
            for mb, cb in other._terms.items():
                sign, mr = blade_product(ma, mb)
                acc[mr] = acc.get(mr, 0.0) + sign * ca * cb
        return Multivector(acc)

    def __rmul__(self, other: Union[float, int]) -> "Multivector":
        if isinstance(other, (int, float)):
            return self.__mul__(other)
        return NotImplemented

    def wedge(self, other: "Multivector") -> "Multivector":
        """Outer (wedge) product retaining disjoint basis blades."""
        acc: Dict[int, float] = {}
        for ma, ca in self._terms.items():
            for mb, cb in other._terms.items():
                if (ma & mb) == 0:
                    sign, mr = blade_product(ma, mb)
                    acc[mr] = acc.get(mr, 0.0) + sign * ca * cb
        return Multivector(acc)

    def inner(self, other: "Multivector") -> "Multivector":
        """Symmetric grade-lowering inner product ``|g_a - g_b|``."""
        acc: Dict[int, float] = {}
        for ma, ca in self._terms.items():
            ga = blade_grade(ma)
            for mb, cb in other._terms.items():
                gb = blade_grade(mb)
                sign, mr = blade_product(ma, mb)
                if blade_grade(mr) == abs(ga - gb):
                    acc[mr] = acc.get(mr, 0.0) + sign * ca * cb
        return Multivector(acc)

    def reverse(self) -> "Multivector":
        """Reversion ``M^dagger``."""
        return Multivector({m: reversion_sign(blade_grade(m)) * c for m, c in self._terms.items()})

    def grade(self, k: int) -> "Multivector":
        """Grade-k projection ``<M>_k``."""
        if k < 0:
            return Multivector()
        return Multivector({m: c for m, c in self._terms.items() if blade_grade(m) == k})

    def norm_sq(self) -> float:
        """Exact squared Euclidean norm ``<M^dagger M>_0``."""
        return sum(c * c for c in self._terms.values())

    def norm(self) -> float:
        return math.sqrt(self.norm_sq())

    def normalized(self) -> "Multivector":
        n = self.norm()
        if n <= ZERO_TOL:
            raise ValueError("Cannot normalize zero multivector")
        return self * (1.0 / n)

    def distance_to(self, other: "Multivector") -> float:
        return (self - other).norm()

    def to_vector(self, dim: int) -> list[float]:
        if dim < 0:
            raise ValueError("dim must be non-negative")
        return [self.coeff(1 << i) for i in range(dim)]

    def __repr__(self) -> str:
        if not self._terms:
            return "Multivector(0)"
        parts = []
        for mask in sorted(self._terms):
            coeff = self._terms[mask]
            if mask == 0:
                parts.append(f"{coeff:g}")
            else:
                axes = "_".join(str(i) for i in range(mask.bit_length()) if (mask >> i) & 1)
                parts.append(f"{coeff:g}*e_{axes}")
        return "Multivector(" + " + ".join(parts) + ")"


def collapse_sequence(factors: Iterable[Multivector]) -> Multivector:
    """Ordered geometric product ``M_0 * M_1 * ... * M_{k-1}``."""
    acc = Multivector.scalar(1.0)
    for factor in factors:
        acc = acc * factor
    return acc


def collapse_two_level(
    clauses: Sequence[Sequence[Multivector]],
    *,
    normalize_clauses: bool = False,
) -> Multivector:
    """Collapse each inner clause into a blade, then collapse clauses left-to-right."""
    outer = Multivector.scalar(1.0)
    for clause in clauses:
        inner = collapse_sequence(clause)
        if normalize_clauses and not inner.is_zero():
            inner = inner.normalized()
        outer = outer * inner
    return outer


def collapse_recursive(node: Union[Multivector, Sequence]) -> Multivector:
    """Recursively collapse a nested tree of multivectors left-to-right."""
    if isinstance(node, Multivector):
        return node
    acc = Multivector.scalar(1.0)
    for child in node:
        acc = acc * collapse_recursive(child)
    return acc


def back_product(key_blade: Multivector, encoded: Multivector, target_grade: int = 1) -> Multivector:
    """Closed-form back-product ``<K^dagger * S>_{target_grade}``."""
    return (key_blade.reverse() * encoded).grade(target_grade)


def recover_grade1(key_blade: Multivector, encoded: Multivector) -> Multivector:
    """Closed-form grade-1 back-product recovery ``<K^dagger * S>_1``."""
    return back_product(key_blade, encoded, target_grade=1)


def recover_two_stage(
    outer_key: Multivector,
    inner_key: Multivector,
    encoded: Multivector,
    inner_grade: int = 2,
) -> Multivector:
    """Two-stage hierarchical back-product recovery with zero orthogonal crosstalk."""
    inner = back_product(outer_key, encoded, target_grade=inner_grade)
    return recover_grade1(inner_key, inner)


def recover_between(
    prefix: Multivector,
    encoded: Multivector,
    suffix: Multivector,
) -> Multivector:
    """Exact positional recovery ``<prefix^dagger * B * suffix^dagger>_1``."""
    return (prefix.reverse() * encoded * suffix.reverse()).grade(1)
