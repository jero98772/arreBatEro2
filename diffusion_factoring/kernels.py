"""Exact heat kernels for diffusion order finding (the 'ideal analog plane').

Two primitives from the factoring paper:

1. Fixed half-lazy walk (Part I, Thm 4.1)
       W = 1/2 I + 1/(4(M+1)) sum_{t=0..M} (T^{2^t} + T^{-2^t})
   p_n(e) -> 1/r, enough to round after n0 = 4(M+1)(log2 N + 2) = O(log^2 N)
   steps.

2. Programmed dyadic diffusion (Part III, Thm 11.1)
       B_t = A_t A_t^*,   A_t = (I + T^{2^t}) / 2
   h_L(e) = 1/r + s(r-s)/(r Q^2),  Q = 2^L, s = Q mod r      (exact)
   L = ceil(3/2 log2 N) layers give round(1/h_L(e)) = r      (Cor 11.2)

Both act on a state with one coordinate per residue (r <= N cells).  The
'cells' are indexed by residues x mod N; the walk never needs r.

The integer counter c_{t+1}(x) = 2c_t(x) + c_t(x b^{2^t}) + c_t(x b^{-2^t})
(eq. 19.4) is the exact, rounding-free golden model of the programmed
device: h_L = c_L / 4^L.
"""
from __future__ import annotations

import math

import numpy as np

from numtheory import bitlen_M, multiplicative_order


# --------------------------------------------------------------------------
# analysis-side formulas (these USE r; the device never does)
# --------------------------------------------------------------------------
def fixed_walk_eigenvalues(r: int, M: int) -> np.ndarray:
    k = np.arange(r)[:, None]
    t = np.arange(M + 1)[None, :]
    mu = np.cos(2 * np.pi * ((k * (2 ** t)) % r) / r).mean(axis=1)
    return (1 + mu) / 2


def fixed_walk_return(r: int, M: int, n: int) -> float:
    """p_n(e) = (1/r) sum_k lambda_k^n  (proof of Thm 4.1)."""
    return float(np.mean(fixed_walk_eigenvalues(r, M) ** n))


def programmed_return_closed_form(r: int, L: int) -> float:
    """Theorem 11.1, eq. (11.2)."""
    Q = 2 ** L
    s = Q % r
    return 1 / r + s * (r - s) / (r * Q * Q)


def programmed_depth(N: int) -> int:
    """Cor 11.2 with B = N: smallest L with Q^2 >= N^3."""
    L = 0
    while 4 ** L < N ** 3:
        L += 1
    return L


def fixed_depth(N: int) -> int:
    """Thm 4.1 sufficient bound n0 = 4(M+1)(log2 N + 2)."""
    M = bitlen_M(N)
    return math.ceil(4 * (M + 1) * (math.log2(N) + 2))


# --------------------------------------------------------------------------
# device-side simulations on residues mod N (no knowledge of r)
# --------------------------------------------------------------------------
def _mulperm(N: int, g: int) -> np.ndarray:
    """Index map for (f o mult_g)(x) = f(x g mod N)."""
    return (np.arange(N, dtype=np.int64) * g) % N


def integer_counter_kernel(N: int, b: int, L: int) -> tuple[int, int]:
    """Eq. (19.4): exact integer programmed diffusion on all N residues.

    Returns (c_L(1), 4^L).  Uses Python ints (object arrays) when 4^L would
    overflow uint64.
    """
    exact_obj = 2 * L + 1 > 63
    dtype = object if exact_obj else np.uint64
    c = np.zeros(N, dtype=dtype)
    c[1] = 1
    g = b % N
    for _ in range(L):
        gi = pow(g, -1, N)
        c = 2 * c + c[_mulperm(N, g)] + c[_mulperm(N, gi)]
        g = g * g % N
    return int(c[1]), 4 ** L


def order_from_programmed_diffusion(N: int, b: int, L: int | None = None) -> int:
    """Step (5) of Algorithm 1 using the exact programmed kernel."""
    L = programmed_depth(N) if L is None else L
    c1, Q2 = integer_counter_kernel(N, b, L)
    # round(4^L / c_L(1)) with exact integer arithmetic
    return (2 * Q2 + c1) // (2 * c1)


def fixed_walk_on_residues(N: int, b: int, n: int) -> np.ndarray:
    """Return the trajectory p_0(e) .. p_n(e) of the fixed half-lazy walk,
    simulated cell by cell on residues mod N (float64)."""
    M = bitlen_M(N)
    perms = []
    g = b % N
    for _ in range(M + 1):
        perms.append(_mulperm(N, g))
        perms.append(_mulperm(N, pow(g, -1, N)))
        g = g * g % N
    p = np.zeros(N)
    p[1] = 1.0
    out = [1.0]
    for _ in range(n):
        p = 0.5 * p + sum(p[q] for q in perms) / (2 * len(perms))
        out.append(p[1])
    return np.array(out)


def programmed_layer_matrix(N: int, b: int, t: int) -> np.ndarray:
    """Dense N x N matrix of B_t on residues (column-stochastic, symmetric
    on units).  Only for small N (used by the thrml/torx back-ends)."""
    g = pow(b, 1 << t, N)
    gi = pow(g, -1, N)
    x = np.arange(N)
    B = 0.5 * np.eye(N)
    np.add.at(B, ((x * g) % N, x), 0.25)
    np.add.at(B, ((x * gi) % N, x), 0.25)
    return B


# --------------------------------------------------------------------------
# self-test
# --------------------------------------------------------------------------
def _selftest() -> None:
    import random

    from numtheory import oddify

    rng = random.Random(1)
    cases = [(21, 2), (299, 3), (1022117, 576)]
    for _ in range(40):
        p, q = rng.choice([(3, 7), (5, 11), (13, 23), (29, 31), (101, 103), (211, 223)])
        N = p * q
        a = rng.randrange(2, N - 1)
        if math.gcd(a, N) == 1:
            cases.append((N, oddify(a, N)))
    for N, b in cases:
        r = multiplicative_order(b, N)
        L = programmed_depth(N)
        c1, Q2 = integer_counter_kernel(N, b, L)
        # closed form (11.2) == integer device readout, exactly
        Q = 2 ** L
        s = Q % r
        assert c1 * r * Q * Q == Q2 * (Q * Q + s * (r - s)), (N, b)
        assert order_from_programmed_diffusion(N, b) == r
    # paper Example 1: N=299, b=3, fixed walk rounds to 33 from n=17 on
    traj = fixed_walk_on_residues(299, 3, 40)
    first = next(n for n in range(41) if all(round(1 / v) == 33 for v in traj[n:]))
    assert multiplicative_order(3, 299) == 33
    assert abs(traj[30] - fixed_walk_return(33, bitlen_M(299), 30)) < 1e-12
    print(f"kernels self-test OK ({len(cases)} (N,b) pairs; closed form == integer device;"
          f" N=299 fixed walk rounds to 33 from n={first}; paper reports n=17)")
    print(f"  depth for N=1022117: programmed L={programmed_depth(1022117)},"
          f" fixed n0={fixed_depth(1022117)}")


if __name__ == "__main__":
    _selftest()
