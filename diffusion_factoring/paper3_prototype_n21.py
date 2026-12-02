"""Paper 3: "Un prototipo minimo del computador de difusion" (N = 21, a = 2).

Run:  python3 paper3_prototype_n21.py            # N=21, a=2 (the paper)
      python3 paper3_prototype_n21.py 299 3      # same machine, other N, a

Two physical planes:

DIGITAL plane (sections 2-8).  Cells C_1..C_{N-1}, each with bits ACTIVE and
NEXT.  There are four hard-wired permutation networks R_g, g in {a, a^-1,
a^2, a^-2} (for N=21: x2, x11, x4, x16), plus one OR gate per destination
cell, and two global pulses:
    ROUND : every active cell fires all four arms of its star at once
            NEXT[g x] |= ACTIVE[x]  for all g simultaneously
    COMMIT: ACTIVE <- ACTIVE or NEXT
This is a cellular automaton written as JAX array ops: no loop over cells.

ANALOG plane (section 9).  The capacitors of the active cells are joined by
resistors along the same networks.  RC dynamics C dV/dt = -G L V (L = graph
Laplacian) take V_1 from 1 to the equilibrium 1/|<a>|, so r = ord_N(a) =
round(1/V_1(inf)).

The same plane is also realised on p-bits:
  torx  : one token on N-1 p-bits, a Trotter layer of PSWAP gates per edge
          (pattern of torx example 02_random_walks_on_graphs)
  thrml : layered categorical Gibbs sampling of the half-lazy walk
"""
from __future__ import annotations

import math
import sys

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm

from torx.psc import PSWAP, BranchingSimulator, DiscretePCircuit

import pbit_backends as pb


# --------------------------------------------------------------------------
# digital growth plane
# --------------------------------------------------------------------------
def networks(N: int, a: int, k: int = 1) -> list[int]:
    """Multipliers a^{+-e}, e = 1..k+1; k=1 gives the paper's a, a^-1, a^2, a^-2."""
    gens = []
    for e in range(1, k + 2):  # exponents 1, 2 for k=1
        g = pow(a, e, N)
        gens += [g, pow(g, -1, N)]
    return gens


def grow(N: int, gens: list[int], max_rounds: int = 64):
    """ROUND/COMMIT automaton.  Returns the list of active sets per round."""
    x = jnp.arange(N)
    # R_g as a gather: NEXT[y] = OR_g ACTIVE[y * g^-1]
    pre = jnp.stack([(x * pow(g, -1, N)) % N for g in gens])  # (4, N)

    @jax.jit
    def round_commit(active):
        nxt = jnp.any(active[pre], axis=0)  # all arms of all stars, then OR
        return active | nxt  # COMMIT

    active = jnp.zeros(N, bool).at[1].set(True)
    history = [active]
    for _ in range(max_rounds):
        new = round_commit(active)
        if bool(jnp.all(new == active)):
            break
        active = new
        history.append(active)
    return [sorted(np.nonzero(np.asarray(h))[0].tolist()) for h in history]


# --------------------------------------------------------------------------
# analog RC plane
# --------------------------------------------------------------------------
def rc_laplacian(N: int, cells: list[int], gens: list[int], G: np.ndarray | None = None):
    idx = {c: i for i, c in enumerate(cells)}
    n = len(cells)
    Lap = np.zeros((n, n))
    k = 0
    for c in cells:
        for g in gens:
            d = c * g % N
            w = 1.0 if G is None else G[k % len(G)]
            k += 1
            i, j = idx[c], idx[d]
            if i != j:  # each resistor appears once per (cell, arm)
                Lap[i, i] += w / 2
                Lap[j, j] += w / 2
                Lap[i, j] -= w / 2
                Lap[j, i] -= w / 2
    return Lap


def rc_voltage_at_identity(N, cells, gens, times, C=None, G=None):
    n = len(cells)
    Cdiag = np.ones(n) if C is None else np.asarray(C)
    Lap = rc_laplacian(N, cells, gens, G)
    A = -Lap / Cdiag[:, None]
    V0 = np.zeros(n)
    V0[cells.index(1)] = 1.0
    return np.array([(expm(A * t) @ V0)[cells.index(1)] for t in times])


# --------------------------------------------------------------------------
# p-bit realisations of the analog plane
# --------------------------------------------------------------------------
def torx_token_walk(N, cells, gens, reps=40, p_swap=0.3, num_samples=50_000, seed=0):
    """One token on N-1 p-bits (cell x <-> p-bit x-1), PSWAP per resistor."""
    edges = sorted({tuple(sorted((c, c * g % N))) for c in cells for g in gens if c * g % N != c})
    layer = [PSWAP([u - 1, v - 1]) for u, v in edges]
    circ = DiscretePCircuit(layer, reps=reps)
    theta = jnp.array([math.log(p_swap / (1 - p_swap))])
    # branch sampling keeps per-gate choices: bound memory by chunking samples
    chunk = int(min(num_samples, max(1000, 5e7 // (len(layer) * reps))))
    sim = BranchingSimulator(num_samples=chunk)
    compiled = sim.build_circuit(circ, [theta for _ in layer])
    init = jnp.zeros(N - 1, dtype=jnp.int32).at[0].set(1)  # token at C_1
    runs = math.ceil(num_samples / chunk)
    occ = sum(np.asarray(sim.expval_all(compiled, init, jax.random.key(seed + i)))[0] for i in range(runs)) / runs
    return occ, edges


def thrml_lazy_walk(N, gens, steps=40, n_walkers=20_000, seed=0):
    P = 0.5 * np.eye(N)
    x = np.arange(N)
    for g in gens:
        np.add.at(P, ((x * g) % N, x), 0.5 / len(gens))
    xs = pb.thrml_markov_layers([P] * steps, 1, n_walkers, seed)
    return float(np.mean(xs == 1)), len(np.unique(xs))


def main(argv):
    N = int(argv[1]) if len(argv) > 1 else 21
    a = int(argv[2]) if len(argv) > 2 else 2
    gens = networks(N, a)
    print(f"N = {N}, a = {a}; physical networks R_g for g in {gens}  (mod {N})")
    print("-- digital plane: simultaneous star growth (ROUND + COMMIT) --")
    hist = grow(N, gens)
    for i, s in enumerate(hist):
        print(f"  after {i} rounds: ACTIVE = {s}")
    cells = hist[-1]
    r_true = next(k for k in range(1, N) if pow(a, k, N) == 1)
    print(f"  fixed point after {len(hist) - 1} rounds: |<a>| = {len(cells)} (true ord = {r_true})")

    print("-- analog plane: RC diffusion on the discovered subgraph, V_1(0) = 1 --")
    lam = np.linalg.eigvalsh(rc_laplacian(N, cells, gens))
    gap = lam[1]  # slowest RC mode; equilibrium error ~ exp(-gap t)
    t_end = max(16.0, math.ceil(20 / gap))
    times = [0, 0.5, 1, 2, 4] + [t_end / 4, t_end / 2, t_end]
    print(f"  RC spectral gap = {gap:.4f} -> run to t = {t_end:.0f} RC")
    V = rc_voltage_at_identity(N, cells, gens, times)
    for t, v in zip(times, V):
        print(f"  t = {t:5.1f} RC:  V_1 = {v:.6f}   1/V_1 = {1 / v:.4f}")
    print(f"  readout: r = round(1/V_1) = {round(1 / V[-1])}")
    rng = np.random.default_rng(0)
    Vg = rc_voltage_at_identity(N, cells, gens, [50], G=rng.uniform(0.9, 1.1, 64))[0]
    Vc = rc_voltage_at_identity(N, cells, gens, [50], C=rng.uniform(0.9, 1.1, len(cells)))[0]
    print(f"  +-10% resistor mismatch:  V_1(inf) = {Vg:.6f} (equilibrium ignores conductances)")
    print(f"  +-10% capacitor mismatch: V_1(inf) = {Vc:.6f} = C_1/sum C, not 1/r (Sec 19.3:"
          " capacitance tolerance is what matters)")

    print("-- the same plane on p-bits --")
    steps = int(min(600, max(40, math.ceil(20 / (gap / len(gens))))))  # lazy walk gap ~ RC gap / degree
    budget = 50_000 if steps * len(cells) <= 2_000 else 8_000  # keep big circuits tractable on a CPU
    occ1, edges = torx_token_walk(N, cells, gens, reps=steps, num_samples=budget)
    print(f"  torx: {len(edges)} PSWAP gates per Trotter layer, {steps} layers -> P(token at C_1) = {occ1:.4f}"
          f"  -> r ~ {1 / occ1:.2f}")
    p1, distinct = thrml_lazy_walk(N, gens, steps=steps)
    print(f"  thrml: layered Gibbs half-lazy walk, {steps} layers -> P(X=1) = {p1:.4f} -> r ~ {1 / p1:.2f};"
          f" distinct cells visited = {distinct}")
    if N == 21 and a == 2:
        assert hist == [[1], [1, 2, 4, 11, 16], [1, 2, 4, 8, 11, 16]]
        assert round(1 / V[-1]) == 6 and len(cells) == 6
        assert abs(occ1 - 1 / 6) < 0.01 and abs(p1 - 1 / 6) < 0.015
        print("prototype checks OK: rounds {1} -> {1,2,4,11,16} -> <2>, r = 6")


if __name__ == "__main__":
    main(sys.argv)
