"""Outward-rounded helpers on top of python-flint's Arb balls."""
from __future__ import annotations

from fractions import Fraction
import math

from flint import arb, arb_mat, ctx

__all__ = ["arb", "arb_mat", "ctx", "ball", "rational", "lower_float", "upper_float",
           "matrix", "identity", "norm_bound", "trace"]


def ball(value):
    """Exact Arb lift of a binary64 float, int, decimal string or Fraction."""
    if isinstance(value, arb):
        return value
    if isinstance(value, Fraction):
        return arb(value.numerator) / arb(value.denominator)
    if isinstance(value, (int, str)):
        return arb(value)
    return arb(float(value))


def rational(value):
    """Exact rational value; an Arb ball is represented by its midpoint."""
    if isinstance(value, arb):
        m, e = value.mid().man_exp()
        m, e = int(m), int(e)
        return Fraction(m) * Fraction(2) ** e if e >= 0 else Fraction(m, 2 ** (-e))
    return value if isinstance(value, Fraction) else Fraction(value)


def lower_float(value):
    """Largest binary64 strictly below the lower endpoint."""
    endpoint = ball(value).lower()
    f = float(endpoint)
    if math.isnan(f):
        return -math.inf
    if f == -math.inf:
        return f
    if f == math.inf:
        return math.nextafter(f, -math.inf)
    while arb(f) > endpoint:
        f = math.nextafter(f, -math.inf)
    return math.nextafter(f, -math.inf)


def upper_float(value):
    """Smallest binary64 strictly above the upper endpoint."""
    endpoint = ball(value).upper()
    f = float(endpoint)
    if math.isnan(f):
        return math.inf
    if f == math.inf:
        return f
    if f == -math.inf:
        return math.nextafter(f, math.inf)
    while arb(f) < endpoint:
        f = math.nextafter(f, math.inf)
    return math.nextafter(f, math.inf)


def matrix(values):
    return arb_mat([[ball(x) for x in row] for row in values])


def identity(d):
    return arb_mat([[int(i == j) for j in range(d)] for i in range(d)])


def norm_bound(mat):
    """Induced infinity norm (an upper bound on the spectral norm of a symmetric matrix)."""
    return max((sum((mat[i, j].abs_upper() for j in range(mat.ncols())), arb(0)).upper()
                for i in range(mat.nrows())), default=arb(0))


def trace(mat):
    return sum((mat[i, i] for i in range(mat.nrows())), arb(0))
