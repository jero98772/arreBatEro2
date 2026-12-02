"""Paper 2: "Computing by Diffusion: Spectral Extraction, Counting, and
Effective Universality" (J. D. Velez), on torx / thrml p-bits.

Run:  python3 paper2_heat_computer.py

  A. Spectral extraction by subtraction and renormalisation (Thm 3.1)
     on a ring Z/12.  The heat device is torx's PditCycle gate, which is
     exactly the half-lazy step 1/2 I + 1/4 (C + C^-1).
  B. Robust NAND by one half-lazy step on K2 plus a 3/4 threshold
     (Lemma 9.1, Example 9.2).  The K2 walker is a single p-bit with
     PNOT(1/2).  XOR is composed from four diffusion NANDs.
  C. Counting #SAT witnesses on {0,1}^m (Sec 12-13):
       - the paper's Table 1 (Phi = (y1 v y2) ^ (~y1 v y3), 4 witnesses)
       - m programmed pair-averaging layers B_m..B_1 f = av(f) (Thm 13.1)
       - fixed operator T_m^{t_m} (Thm 12.2)
       - Walsh coefficients by modulating f with chi_S (Cor 13.2)
       - p-bit sampling: a programmed layer B_j is PNOT(1/2) on bit j (torx)
         or a free spin (thrml).  The sampled readout error is what the
         ideal heat array hides.
  D. Appendix A: multiplicative order from one stationary heat value with
     n = 4(M+1)(M+4).
"""
from __future__ import annotations

import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np

from torx.psc import PNOT, BranchingSimulator, DiscretePCircuit, PditCycle

import kernels as K
import pbit_backends as pb
from numtheory import bitlen_M


# ==========================================================================
# A. spectral extraction on a ring
# ==========================================================================
def ring_T(n: int) -> np.ndarray:
    C = np.roll(np.eye(n), 1, axis=0)
    return 0.5 * np.eye(n) + 0.25 * (C + C.T)


def ring_levels(n: int) -> list[float]:
    return sorted({round((1 + math.cos(2 * math.pi * k / n)) / 2, 12) for k in range(n)}, reverse=True)


def exact_projections(T: np.ndarray, f: np.ndarray, levels) -> list[np.ndarray]:
    w, V = np.linalg.eigh(T)
    out = []
    for th in levels:
        cols = V[:, np.abs(w - th) < 1e-9]
        out.append(cols @ (cols.T @ f))
    return out


def successive_extraction(apply_Tn, f, levels, n) -> list[np.ndarray]:
    """Thm 3.1: f_k = lim theta_k^{-n} T^n r_k,  r_k = f - sum_{j<k} f_j.
    The last level is recovered by subtraction (theta_s = 0 here)."""
    comps, r = [], f.copy()
    for k, th in enumerate(levels):
        if th == 0 or k == len(levels) - 1:
            comps.append(r.copy())
            break
        fk = apply_Tn(r) / th ** n
        comps.append(fk)
        r = r - fk
    return comps


def torx_ring_kernel(n: int, steps: int, samples: int = 40_000, seed: int = 0) -> np.ndarray:
    """K[x, y] = P(walker from y is at x after `steps` PditCycle half-lazy steps)."""
    theta = jnp.array([-math.log(2.0), -math.log(2.0)])  # softmax([0,-ln2,-ln2]) = (1/2, 1/4, 1/4)
    circ = DiscretePCircuit([PditCycle(0, n)], reps=steps)
    sim = BranchingSimulator(num_samples=samples)
    compiled = sim.build_circuit(circ, [theta])
    Kn = np.zeros((n, n))
    for y in range(n):
        s = np.asarray(sim.sample(compiled, jnp.array([y], dtype=jnp.int32), jax.random.key(seed + y)))[:, 0]
        Kn[:, y] = np.bincount(s, minlength=n) / samples
    return Kn


def part_A():
    print("=" * 78)
    print("A. Spectral extraction by half-lazy diffusion (Thm 3.1) on the ring Z/12")
    n = 12
    T = ring_T(n)
    f = np.zeros(n)
    f[[0, 1, 2]] = 1.0  # characteristic function of B = {0,1,2}
    levels = ring_levels(n)
    exact = exact_projections(T, f, levels)
    print(f"  distinct half-lazy levels theta_k = {[round(x, 4) for x in levels]}")
    for steps in (5, 20, 60):
        got = successive_extraction(lambda v: np.linalg.matrix_power(T, steps) @ v, f, levels, steps)
        err = max(np.abs(g - e).max() for g, e in zip(got[:3], exact[:3]))
        print(f"  ideal heat device, n = {steps:3d}: max error on levels 0..2 = {err:.2e}"
              f"  (bound ~ (theta_(k+1)/theta_k)^n)")
    for steps in (20, 60):
        Kn = torx_ring_kernel(n, steps, seed=steps)
        ideal = successive_extraction(lambda v: np.linalg.matrix_power(T, steps) @ v, f, levels, steps)
        got = successive_extraction(lambda v: Kn @ v, f, levels, steps)
        print(f"  torx PditCycle heat kernel (40k walkers per source), n = {steps}:"
              " error added by sampling (vs ideal device at same n)")
        for k in range(3):
            amp = levels[k] ** -steps
            print(f"    level {k}: theta^-n gain = {amp:9.2e}, sampling error = {np.abs(got[k] - ideal[k]).max():.3e}")
    print("  -> sampled heat is fine for the mean, but each deeper level multiplies the")
    print("     sampling noise by theta_k^-n: precision, not depth, becomes the cost.")


# ==========================================================================
# B. NAND from one diffusion step on K2
# ==========================================================================
def diffusion_nand_exact(a: int, b: int) -> int:
    T = np.array([[0.5, 0.5], [0.5, 0.5]])
    z = (T @ np.array([a, b], float))[0]  # observe at vertex u
    return int(z < 0.75)  # guarded Low_{3/4}


def diffusion_nand_pbit(a: int, b: int, samples: int = 64, seed: int = 0) -> tuple[int, float]:
    """Walker on K2 = one p-bit; half-lazy step = PNOT(theta=0).
    (T f)(u) = E[f(X_1) | X_0 = u]  estimated from `samples` walkers."""
    sim = BranchingSimulator(num_samples=samples)
    compiled = sim.build_circuit(DiscretePCircuit([PNOT(0)]), [jnp.zeros(1)])
    x1 = np.asarray(sim.sample(compiled, jnp.array([0], dtype=jnp.int32), jax.random.key(seed)))[:, 0]
    z = float(np.where(x1 == 0, a, b).mean())
    return int(z < 0.75), z


def part_B():
    print("=" * 78)
    print("B. Diffusion NAND (Lemma 9.1 / Example 9.2): K2, one half-lazy step, threshold 3/4")
    seed = 0
    for a, b in itertools.product((0, 1), repeat=2):
        out, z = diffusion_nand_pbit(a, b, seed=seed)
        seed += 1
        assert out == diffusion_nand_exact(a, b) == 1 - (a & b)
        print(f"  NAND({a},{b}) = {out}   (p-bit readout z = {z:.3f}, exact {0.5 * (a + b):.2f})")

    def nand(x, y):
        nonlocal seed
        seed += 1
        return diffusion_nand_pbit(x, y, seed=seed)[0]

    def xor(x, y):
        t = nand(x, y)
        return nand(nand(x, t), nand(y, t))

    table = {(x, y): xor(x, y) for x, y in itertools.product((0, 1), repeat=2)}
    assert all(v == (x ^ y) for (x, y), v in table.items())
    print(f"  XOR from 4 diffusion NANDs: {table}  -> gates compose (effective universality)")


# ==========================================================================
# C. counting witnesses on the Boolean cube
# ==========================================================================
def phi_table():
    def phi(y1, y2, y3):
        return int((y1 or y2) and ((not y1) or y3))

    ys = list(itertools.product((0, 1), repeat=3))
    f = np.array([phi(*y) for y in ys], float)  # index = y1*4 + y2*2 + y3
    return ys, f


def programmed_layer(f: np.ndarray, m: int, j: int) -> np.ndarray:
    """B_j = (I + S_j)/2, S_j flips witness bit j (1-based, y1 = MSB)."""
    F = f.reshape([2] * m)
    return 0.5 * (F + np.flip(F, axis=j - 1)).reshape(-1)


def fixed_operator_steps(m: int) -> int:
    return math.ceil(m * (1.5 * m * math.log(2) + math.log(8)))  # eq. (35)


def fixed_layer(f: np.ndarray, m: int) -> np.ndarray:
    F = f.reshape([2] * m)
    return (0.5 * F + sum(np.flip(F, axis=j) for j in range(m)) / (2 * m)).reshape(-1)


def random_3sat(m: int, clauses: int, rng):
    cls = [(rng.choice(m, 3, replace=False), rng.integers(0, 2, 3)) for _ in range(clauses)]
    Y = np.array(list(itertools.product((0, 1), repeat=m)), dtype=np.int8)
    ok = np.ones(len(Y), bool)
    for var, neg in cls:
        lit = Y[:, var] ^ neg
        ok &= lit.any(axis=1)
    return ok.astype(float), Y


def torx_cube_endpoints(m: int, v: int, samples: int, seed: int) -> np.ndarray:
    """m programmed layers on p-bits: layer j = PNOT(theta=0) on bit j."""
    sim = BranchingSimulator(num_samples=samples)
    compiled = sim.build_circuit(DiscretePCircuit([PNOT(i) for i in range(m)]), [jnp.zeros(1)] * m)
    init = jnp.array([(v >> (m - 1 - i)) & 1 for i in range(m)], dtype=jnp.int32)
    return np.asarray(sim.sample(compiled, init, jax.random.key(seed)))


def bits_to_index(bits: np.ndarray) -> np.ndarray:
    m = bits.shape[1]
    return bits @ (1 << np.arange(m - 1, -1, -1))


def part_C():
    print("=" * 78)
    print("C. Counting witnesses (Sec 12-13)")
    ys, f = phi_table()
    h1 = programmed_layer(f, 3, 1)
    h2 = programmed_layer(h1, 3, 2)
    h3 = programmed_layer(h2, 3, 3)
    print("  Table 1: Phi = (y1 v y2) ^ (~y1 v y3)")
    print("    y1y2y3   f   B1f   B2B1f   B3B2B1f")
    for i, y in enumerate(ys):
        print(f"     {''.join(map(str, y))}    {f[i]:.0f}  {h1[i]:4.2f}   {h2[i]:4.2f}     {h3[i]:4.2f}")
    print(f"  count = 2^3 * {h3[0]} = {round(8 * h3[0])}")

    rng = np.random.default_rng(1)
    m = 14
    f, Y = random_3sat(m, 40, rng)
    brute = int(f.sum())
    g = f.copy()
    for j in range(1, m + 1):
        g = programmed_layer(g, m, j)
    assert np.allclose(g, g[0])
    tm = fixed_operator_steps(m)
    h = f.copy()
    for _ in range(tm):
        h = fixed_layer(h, m)
    print(f"  random 3-SAT, m = {m} vars, 40 clauses: brute-force #SAT = {brute}")
    print(f"    programmed: {m} layers  -> 2^m * z = {2**m * g[5]:.6f} -> {round(2**m * g[5])}")
    print(f"    fixed T_m:  t_m = {tm} steps (Thm 12.2) -> {round(2**m * h[5])}"
          f"  |error| = {abs(2**m * h[5] - brute):.2e}")
    for S in ([1], [1, 2], [3, 7, 9]):
        chi = (-1.0) ** Y[:, [s - 1 for s in S]].sum(axis=1)
        w = f * chi
        for j in range(1, m + 1):
            w = programmed_layer(w, m, j)
        print(f"    Walsh coefficient f^(S={S}) = {w[0]:+.6f}  (direct: {np.mean(f * chi):+.6f})")

    print("  p-bit realisation: the same m programmed layers = m PNOT(1/2) gates (torx),")
    print("  or m free Ising spins (thrml); then evaluate the prepared field at the endpoint.")
    for name, source in (("torx", lambda mm, J, s: torx_cube_endpoints(mm, 0, J, s)),
                         ("thrml", lambda mm, J, s: pb.thrml_spin_bits(mm, J, s))):
        for mm, ff, true in ((3, phi_table()[1], 4), (m, f, brute)):
            J = 100_000
            idx = bits_to_index(source(mm, J, 7))
            z = ff[idx].mean()
            sd = 2**mm * math.sqrt(max(z * (1 - z), 1e-12) / J)
            need = math.ceil(16 * 4**mm * true / 2**mm * (1 - true / 2**mm))
            print(f"    {name:5s} m={mm:2d}: estimate 2^m z = {2**mm * z:9.2f} +- {sd:6.2f} (true {true});"
                  f" rounding needs sd < 1/4 -> J ~ {need:.1e} samples")
    print("  -> on an ideal heat array counting takes m layers; with sampled p-bits the")
    print("     readout needs ~4^m samples, i.e. no better than Monte Carlo #SAT.")


# ==========================================================================
# D. Appendix A
# ==========================================================================
def part_D():
    print("=" * 78)
    print("D. Appendix A: order from one stationary heat value (Thm A.2)")
    for N, b in ((299, 3), (21, pow(2, 64, 21)), (1009 * 13, pow(5, 1 << 14, 1009 * 13))):
        M = bitlen_M(N)
        n = 4 * (M + 1) * (M + 4)
        y = K.fixed_walk_on_residues(N, b, n)[-1]
        r = round(1 / y)
        assert pow(b, r, N) == 1
        print(f"  N = {N:6d}, b = {b:5d}: n = 4(M+1)(M+4) = {n:4d} steps, p_n(1) = {y:.8f} -> r = {r};"
              f" programmed L = {K.programmed_depth(N)} -> r = {K.order_from_programmed_diffusion(N, b)}")


if __name__ == "__main__":
    part_A()
    part_B()
    part_C()
    part_D()
