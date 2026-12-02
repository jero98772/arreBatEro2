"""Digital (classical) half of the diffusion factoring machine.

Everything here is ordinary O(log N)-bit integer arithmetic. It is the part
that the papers always leave to a conventional processor:

  * preprocessing (even N, primes, perfect powers)          -- Remark 5.2
  * the early-collision branch on S(a) = {a^{+-2^t}}          -- Lemma 3.2
  * oddification b = a^(2^M) so that ord_N(b) is odd          -- Lemma 3.5
  * lifting ord_N(b) to ord_N(a)                              -- Prop. 3.6
  * factor extraction from ANY nonzero relation b^D = 1      -- Thm 12.1
  * running gcd of loop relations                             -- Sec. 6.2
  * classical baselines: trial division and Pollard-Brent    -- Sec. 22.2

Paper: "Diffusion Based Integer Factorization: Mathematical Foundations,
Programmed Heat Kernels, Collision Networks and a Feasible Hardware Research
Program".
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Optional


# --------------------------------------------------------------------------
# basic arithmetic
# --------------------------------------------------------------------------
def bitlen_M(N: int) -> int:
    """M = floor(log2 N) + 1 (the paper's dyadic range)."""
    return N.bit_length()  # == floor(log2 N) + 1 for N >= 1


def is_probable_prime(n: int, rounds: int = 32) -> bool:
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    rng = random.Random(n)
    bases = list(small) + [rng.randrange(2, n - 1) for _ in range(max(0, rounds - len(small)))]
    for a in bases:
        a %= n
        if a in (0, 1, n - 1):
            continue
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def integer_root(n: int, k: int) -> int:
    """floor(n ** (1/k)) exactly."""
    if n < 2:
        return n
    x = 1 << ((n.bit_length() + k - 1) // k)
    while True:
        y = ((k - 1) * x + n // x ** (k - 1)) // k
        if y >= x:
            break
        x = y
    while x ** k > n:
        x -= 1
    while (x + 1) ** k <= n:
        x += 1
    return x


def perfect_power(n: int) -> Optional[tuple[int, int]]:
    """Return (u, k) with n = u**k, k >= 2, or None."""
    for k in range(2, n.bit_length() + 1):
        u = integer_root(n, k)
        if u > 1 and u ** k == n:
            return u, k
    return None


def multiplicative_order(b: int, N: int) -> int:
    """Brute-force order. ONLY for verification / tests (exponential time)."""
    if math.gcd(b, N) != 1:
        raise ValueError("b is not a unit")
    x, k = b % N, 1
    while x != 1:
        x = x * b % N
        k += 1
    return k


def odd_part(n: int) -> int:
    n = abs(n)
    while n and n % 2 == 0:
        n //= 2
    return n


# --------------------------------------------------------------------------
# Lemma 3.2: early collision in S(a)
# --------------------------------------------------------------------------
def early_collision_relation(a: int, N: int) -> Optional[int]:
    """Look for a repetition a^{e1 2^t} == a^{e2 2^t'} in S(a).

    Returns a nonzero D with a^D == 1 (mod N), or None.
    """
    M = bitlen_M(N)
    seen: dict[int, int] = {}
    pos = a % N
    neg = pow(a, -1, N)
    for t in range(M + 1):
        for val, exp in ((pos, 1 << t), (neg, -(1 << t))):
            if val in seen and seen[val] != exp:
                return exp - seen[val]
            seen.setdefault(val, exp)
        pos = pos * pos % N
        neg = neg * neg % N
    return None


# --------------------------------------------------------------------------
# Lemma 3.5 / Prop 3.6 / Thm 12.1
# --------------------------------------------------------------------------
def oddify(a: int, N: int) -> int:
    """b = a^(2^M) mod N; ord_N(b) is odd (Lemma 3.5)."""
    return pow(a, 1 << bitlen_M(N), N)


def lift_order(a: int, rb: int, N: int) -> int:
    """Prop 3.6: given rb = ord(a^(2^M)) find ord(a) = 2^k rb."""
    M = bitlen_M(N)
    for k in range(M + 1):
        if pow(a, (1 << k) * rb, N) == 1:
            return (1 << k) * rb
    raise ValueError("rb is not the order of the oddified base")


def factor_from_relation(a: int, D: int, N: int) -> Optional[int]:
    """Theorem 12.1 (any nonzero relation suffices).

    Hypothesis: b^D == 1 with b = a^(2^M), D != 0.  Put q = odd part of |D|.
    Starting from x = a^q, square until the first 1; the preceding value x
    gives d = gcd(x - 1, N).  Also works if D is a relation for a itself.
    """
    if D == 0:
        return None
    q = odd_part(D)
    x = pow(a, q, N)
    if x == 1:
        return None
    for _ in range(bitlen_M(N) + 2):
        y = x * x % N
        if y == 1:
            d = math.gcd(x - 1, N)
            return d if 1 < d < N else None
        x = y
    return None  # D was not a valid relation


def running_gcd(relations: list[int]) -> int:
    g = 0
    for D in relations:
        g = math.gcd(g, abs(D))
    return g


# --------------------------------------------------------------------------
# Algorithm 1 with a pluggable diffusion primitive
# --------------------------------------------------------------------------
# A "relation oracle" receives (N, b, rng) where b already has odd order and
# returns a nonzero D with b^D == 1 (mod N) -- e.g. the order itself from a
# heat-kernel readout, or an exponent difference from a collision -- or None.
RelationOracle = Callable[[int, int, random.Random], Optional[int]]


@dataclass
class FactorResult:
    N: int
    factor: Optional[int]
    trials: int
    route: str
    a: Optional[int] = None
    relation: Optional[int] = None


def preprocess(N: int) -> Optional[FactorResult]:
    if N < 4:
        return FactorResult(N, None, 0, "too-small")
    if N % 2 == 0:
        return FactorResult(N, 2, 0, "even")
    if is_probable_prime(N):
        return FactorResult(N, None, 0, "prime")
    pp = perfect_power(N)
    if pp is not None:
        return FactorResult(N, pp[0], 0, "perfect-power")
    return None


def diffusion_assisted_factoring(
    N: int,
    oracle: RelationOracle,
    seed: int = 0,
    max_trials: int = 200,
    use_early_collision: bool = True,
) -> FactorResult:
    """Algorithm 1 of the paper; step (5) is delegated to `oracle`."""
    pre = preprocess(N)
    if pre is not None:
        return pre
    rng = random.Random(seed)
    for trial in range(1, max_trials + 1):
        a = rng.randrange(2, N - 1)
        d = math.gcd(a, N)
        if 1 < d < N:
            return FactorResult(N, d, trial, "gcd(a,N)", a)
        if use_early_collision:
            D = early_collision_relation(a, N)
            if D is not None:
                d = factor_from_relation(a, D, N)
                if d:
                    return FactorResult(N, d, trial, "early-collision", a, D)
        b = oddify(a, N)
        if b == 1:
            continue  # ord(b) = 1: relation is trivial, this a carries no odd info
        D = oracle(N, b, rng)
        if D is None or pow(b, D, N) != 1:
            continue
        d = factor_from_relation(a, D, N)
        if d:
            return FactorResult(N, d, trial, "diffusion", a, D)
    return FactorResult(N, None, max_trials, "failed")


# --------------------------------------------------------------------------
# classical baselines
# --------------------------------------------------------------------------
def trial_division(N: int) -> Optional[int]:
    if N % 2 == 0:
        return 2
    p = 3
    while p * p <= N:
        if N % p == 0:
            return p
        p += 2
    return None


def pollard_brent(N: int, seed: int = 1) -> Optional[int]:
    if N % 2 == 0:
        return 2
    rng = random.Random(seed)
    for _ in range(20):
        y, c, m = rng.randrange(1, N), rng.randrange(1, N), 128
        g = r = q = 1
        x = ys = y
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % N
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % N
                    q = q * abs(x - y) % N
                g = math.gcd(q, N)
                k += m
            r *= 2
        if g == N:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % N
                g = math.gcd(abs(x - ys), N)
        if 1 < g < N:
            return g
    return None


# --------------------------------------------------------------------------
# self-tests
# --------------------------------------------------------------------------
def _order_oracle_bruteforce(N: int, b: int, rng: random.Random) -> int:
    return multiplicative_order(b, N)


def _selftest() -> None:
    rng = random.Random(7)
    # preprocessing
    assert preprocess(97).route == "prime"
    assert preprocess(98).factor == 2
    assert preprocess(3 ** 7).factor == 3
    assert preprocess(13 ** 2 * 1).route == "perfect-power"
    # Lemma 3.5: oddified base has odd order
    for N in (299, 1022117, 8219999, 21, 15 * 7):
        for _ in range(20):
            a = rng.randrange(2, N - 1)
            if math.gcd(a, N) != 1:
                continue
            r = multiplicative_order(oddify(a, N), N) if N < 10 ** 6 else None
            if r is not None:
                assert r % 2 == 1
                assert lift_order(a, r, N) == multiplicative_order(a, N)
    # Thm 12.1: any multiple of the order works as well as the order
    N = 299
    ok = 0
    for a in range(2, 299):
        if math.gcd(a, N) != 1:
            continue
        rb = multiplicative_order(oddify(a, N), N)
        d1 = factor_from_relation(a, rb, N)
        d7 = factor_from_relation(a, 7 * rb * 4, N)
        assert d1 == d7
        ok += d1 is not None
    assert ok > 0
    # Algorithm 1 vs trial division / Pollard-Brent on all odd semiprimes-ish < 3000
    checked = 0
    for N in range(15, 3000, 2):
        if preprocess(N) is not None:
            continue
        res = diffusion_assisted_factoring(N, _order_oracle_bruteforce, seed=N)
        assert res.factor and N % res.factor == 0 and 1 < res.factor < N, (N, res)
        td = trial_division(N)
        pb = pollard_brent(N)
        assert td and N % td == 0 and pb and N % pb == 0
        checked += 1
    print(f"numtheory self-test OK ({checked} composites factored, all routes agree)")


if __name__ == "__main__":
    _selftest()
