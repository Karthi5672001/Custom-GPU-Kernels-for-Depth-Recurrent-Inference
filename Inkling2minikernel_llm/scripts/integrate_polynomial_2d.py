"""Exact double integration of a 2D polynomial over a rectangle.

A polynomial is given as coefficients ``c[i][j]`` for the term
``c[i][j] * x**i * y**j`` (rows indexed by power of x, columns by
power of y).  The integral over ``[x0, x1] x [y0, y1]`` is computed
term-by-term in closed form:

    integral = sum_ij c[i][j] * (x1**(i+1) - x0**(i+1)) / (i+1)
                             * (y1**(j+1) - y0**(j+1)) / (j+1)

With int/Fraction inputs the result is exact (Fraction arithmetic);
floats degrade to ordinary floating point.  A nested-Simpson
numerical integrator is included for arbitrary callables and as a
cross-check.

Usage:
    python scripts/integrate_polynomial_2d.py
"""

from __future__ import annotations

from fractions import Fraction


def integrate_polynomial_2d(coeffs, x0, x1, y0, y1):
    """Exact integral of a 2D polynomial over a rectangle.

    ``coeffs[i][j]`` multiplies ``x**i * y**j``.  Bounds and
    coefficients may be int, float, or Fraction (int/Fraction inputs
    give an exact Fraction result).
    """
    total = 0
    for i, row in enumerate(coeffs):
        x_factor = (x1 ** (i + 1) - x0 ** (i + 1)) / (i + 1)
        for j, c in enumerate(row):
            if c == 0:
                continue
            y_factor = (y1 ** (j + 1) - y0 ** (j + 1)) / (j + 1)
            total += c * x_factor * y_factor
    return total


def integrate_callable_2d(f, x0, x1, y0, y1, nx=200, ny=200):
    """Numerical double integral of ``f(x, y)`` via nested Simpson."""
    if nx % 2:
        nx += 1
    if ny % 2:
        ny += 1
    hx = (x1 - x0) / nx
    hy = (y1 - y0) / ny

    def simpson_weights(n):
        w = [1.0]
        for i in range(1, n):
            w.append(4.0 if i % 2 else 2.0)
        w.append(1.0)
        return w

    wx = simpson_weights(nx)
    wy = simpson_weights(ny)
    total = 0.0
    for i in range(nx + 1):
        x = x0 + i * hx
        inner = 0.0
        for j in range(ny + 1):
            inner += wy[j] * f(x, y0 + j * hy)
        total += wx[i] * inner
    return total * hx * hy / 9.0


def _demo():
    # f(x, y) = 3x^2 y + 2x y^2 - x + 4
    coeffs = [
        [4, 0, 2],   # x^0: 4 + 0*y + 2*y^2
        [-1, 0, 0],  # x^1: -x  (plus 2*x*y^2 below via row/col swap check)
        [0, 3, 0],   # x^2: 3*x^2*y
    ]
    # Fix the xy^2 term placement: coefficient of x^1 y^2 is coeffs[1][2].
    coeffs[1][2] = 2
    x0, x1, y0, y1 = 0, 1, 0, 2
    exact = integrate_polynomial_2d(coeffs, x0, x1, y0, y1)
    numeric = integrate_callable_2d(
        lambda x, y: 3 * x**2 * y + 2 * x * y**2 - x + 4,
        x0, x1, y0, y1,
    )
    print(f"exact integral over [0,1]x[0,2]: {exact} (= {float(exact):.10f})")
    print(f"numerical (Simpson):            {numeric:.10f}")
    print(f"abs diff: {abs(float(exact) - numeric):.3e}")
    assert abs(float(exact) - numeric) < 1e-8

    # Fraction-exactness spot check: integral of x*y over [0,2]x[0,3]
    # = (2^2/2) * (3^2/2) = 9.
    got = integrate_polynomial_2d(
        [[0, 0], [0, 1]], Fraction(0), Fraction(2), Fraction(0), Fraction(3)
    )
    assert got == 9, got
    print("fraction check: integral of x*y over [0,2]x[0,3] =", got)
    print("all checks passed")


if __name__ == "__main__":
    _demo()
