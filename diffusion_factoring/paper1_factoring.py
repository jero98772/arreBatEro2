"""Paper 1: Diffusion-assisted factoring (Algorithm 1) on thermodynamic back-ends.

Run:  python3 paper1_factoring.py            # full demo
      python3 paper1_factoring.py 1022117    # one number, all feasible back-ends

Step (5) of Algorithm 1 ("use the diffusion primitive to recover ord_N(b)")
can be served by these oracles:

  exact           ideal analog plane: programmed heat kernel on N cells,
                  exact integer counter (19.4), L = ceil(1.5 log2 N) layers
  fixed_walk      Part I fixed half-lazy walk, n0 = O(log^2 N) steps (float)
  torx_cell       torx circuit, one N-state pdit, 2L PditMulMod gates
  torx_exponent   torx circuit, 2L PNOT p-bits (exponent registers E, E')
  thrml_layers    thrml categorical Gibbs program per layer (N-state p-dits)
  torx_collision  torx p-bits -> E_i, digital b^E_i, birthday collision (Sec 13.2)
  thrml_collision thrml free Ising spins -> E_i, same collision pipeline

Every oracle returns a relation D (b^D = 1).  It is checked digitally and
turned into a factor by Theorem 12.1.
"""
from __future__ import annotations

import math
import random
import sys
import time

import numpy as np

import kernels as K
import numtheory as nt
import pbit_backends as pb

CELL_LIMIT = 5000  # largest N for which we simulate one p-dit with N states
SAMPLE_BUDGET = 200_000


# --------------------------------------------------------------------------
# oracles: (N, b, rng) -> relation D or None.  `stats` collects costs.
# --------------------------------------------------------------------------
stats: dict = {}


def _note(**kw):
    for k, v in kw.items():
        stats[k] = stats.get(k, 0) + v if k == "samples" else v  # samples accumulate over trials


def oracle_exact(N, b, rng):
    L = K.programmed_depth(N)
    _note(layers=L, cells=N)
    if N <= 2_000_000:
        return K.order_from_programmed_diffusion(N, b, L)
    # Large N: float64 heat field.  Rounding only needs relative error < 1/(2r),
    # and the candidate is certified digitally below.
    h = np.zeros(N)
    h[1] = 1.0
    g = b % N
    idx = np.arange(N, dtype=np.int64)
    for _ in range(L):
        gi = pow(g, -1, N)
        h = 0.5 * h + 0.25 * (h[(idx * g) % N] + h[(idx * gi) % N])
        g = g * g % N
    r = round(1 / h[1])
    return r if pow(b, r, N) == 1 else None


def oracle_fixed_walk(N, b, rng):
    n0 = K.fixed_depth(N)
    _note(layers=n0, cells=N)
    traj = K.fixed_walk_on_residues(N, b, n0)
    return round(1 / traj[-1])


def _readout_oracle(fn):
    def oracle(N, b, rng):
        L = K.programmed_depth(N)
        ro = fn(N, b, L, SAMPLE_BUDGET, rng.randrange(2**31))
        _note(layers=L, samples=ro.samples, p_hat=ro.p_hat, distinct=ro.distinct_endpoints)
        return pb.relation_from_return_readout(ro, N, b)

    return oracle


oracle_torx_cell = _readout_oracle(pb.torx_cell_walker)
oracle_torx_exponent = _readout_oracle(pb.torx_exponent_return)
oracle_thrml_layers = _readout_oracle(lambda N, b, L, J, s: pb.thrml_cell_layers(N, b, L, min(J, 40_000), s))


def _collision_oracle(fn):
    def oracle(N, b, rng):
        Kbits = nt.bitlen_M(N) + 2  # Q = 2^K >= 4N  =>  T r / (4Q) small (Thm 13.2)
        D, used = fn(N, b, Kbits, batch=512, seed=rng.randrange(2**31))
        _note(samples=used, bits_per_sample=Kbits)
        return D

    return oracle


oracle_torx_collision = _collision_oracle(pb.torx_collision_relation)
oracle_thrml_collision = _collision_oracle(pb.thrml_collision_relation)

ORACLES = {
    "exact": (oracle_exact, 50_000_000),
    "fixed_walk": (oracle_fixed_walk, 20_000),
    "torx_cell": (oracle_torx_cell, CELL_LIMIT),
    "thrml_layers": (oracle_thrml_layers, CELL_LIMIT),
    "torx_exponent": (oracle_torx_exponent, 10**12),
    "torx_collision": (oracle_torx_collision, 10**30),
    "thrml_collision": (oracle_thrml_collision, 10**30),
}


def run(N: int, name: str, seed: int = 0, early_collision: bool = True) -> dict:
    global stats
    stats = {}
    oracle, limit = ORACLES[name]
    if N > limit:
        return {"N": N, "backend": name, "status": f"skipped: needs ~{N:.2e} cells/states"}
    t0 = time.time()
    res = nt.diffusion_assisted_factoring(N, oracle, seed=seed, max_trials=30, use_early_collision=early_collision)
    dt = time.time() - t0
    out = {"N": N, "backend": name, "factor": res.factor, "route": res.route, "trials": res.trials,
           "a": res.a, "relation": res.relation, "seconds": round(dt, 2)}
    out.update(stats)
    ok = res.factor is not None and N % res.factor == 0 and 1 < res.factor < N
    out["status"] = f"OK {res.factor} x {N // res.factor}" if ok else "FAILED"
    return out


def show(row: dict) -> None:
    keys = ["backend", "status", "route", "trials", "relation", "layers", "samples", "distinct", "cells", "seconds"]
    print("  " + "  ".join(f"{k}={row[k]}" for k in keys if k in row))


def paper_examples() -> None:
    print("=" * 78)
    print("Example 1 (Sec 8.1): N = 299, b = 3, r = 33")
    N, b = 299, 3
    traj = K.fixed_walk_on_residues(N, b, 40)
    first = next(n for n in range(41) if all(round(1 / v) == 33 for v in traj[n:]))
    L = K.programmed_depth(N)
    print(f"  fixed walk: round(1/p_n(e)) = 33 for all n >= {first} (paper: 17)")
    print(f"  programmed: L = {L} layers, h_L(e) = {K.programmed_return_closed_form(33, L):.10f}"
          f" -> r = {K.order_from_programmed_diffusion(N, b)}")
    ro = pb.torx_cell_walker(N, b, L, 200_000, seed=1)
    print(f"  torx PditMulMod walker: p_hat = {ro.p_hat:.5f} +- {ro.sigma:.5f}"
          f" -> 1/p_hat = {1 / ro.p_hat:.2f}; distinct endpoints = {ro.distinct_endpoints}")
    ro = pb.thrml_cell_layers(N, b, L, 40_000, seed=1)
    print(f"  thrml layered Gibbs:    p_hat = {ro.p_hat:.5f} +- {ro.sigma:.5f}"
          f" -> 1/p_hat = {1 / max(ro.p_hat, 1e-9):.2f}; distinct endpoints = {ro.distinct_endpoints}")
    ro = pb.thrml_path_gibbs(N, b, 8, n_chains=500)
    print(f"  thrml joint-path Gibbs (negative result): p_hat = {ro.p_hat:.3f},"
          f" distinct endpoints = {ro.distinct_endpoints}  <- frozen by modular constraints")

    print("Example 2 (Sec 8.2): N = 1022117 = 1009 x 1013, b = 576, r = 5313")
    N, b = 1022117, 576
    t = time.time()
    r = K.order_from_programmed_diffusion(N, b)
    print(f"  programmed exact kernel on {N} cells, L = {K.programmed_depth(N)}: r = {r} ({time.time() - t:.1f}s)")
    ro = pb.torx_exponent_return(N, b, K.programmed_depth(N), 200_000, seed=2)
    print(f"  torx exponent p-bits, 200k samples: returns = {ro.returns} (expected {200_000 / r:.0f}),"
          f" distinct endpoints = {ro.distinct_endpoints} (support readout -> r once J >> r ln r)")
    D, used = pb.torx_collision_relation(N, b, nt.bitlen_M(N) + 2, seed=3)
    print(f"  torx collision: relation D = {D} = {D // r} * r after {used} samples (sqrt(r) = {math.isqrt(r)})")

    print("Example 3 (Sec 8.3): F5 = 2^32 + 1 = 641 x 6700417")
    N = 2**32 + 1
    print(f"  cell model would need {N:.2e} cells -> only the collision route is runnable")
    for name in ("torx_collision", "thrml_collision"):
        show(run(N, name, seed=5))

    print("Example 4 (Sec 8.4): N = 8219999 = 251 x 32749")
    for name in ("exact", "torx_exponent", "torx_collision", "thrml_collision"):
        show(run(8219999, name, seed=4, early_collision=False))
    print("  (torx_exponent needs many trials here: r can be ~10^6, so neither the")
    print("   1/p readout (~r^3 samples) nor the support readout (~r ln r) fits 200k samples)")


def main(argv) -> None:
    if len(argv) > 1:
        N = int(argv[1])
        for name in ORACLES:
            show(run(N, name))
        return
    print("Algorithm 1 with every back-end (early-collision shortcut of Lemma 3.2 disabled,")
    print("so that step (5), the diffusion primitive, is what produces the relation)")
    for N in (299, 1022117):
        print(f"N = {N}")
        for name in ORACLES:
            show(run(N, name, seed=11, early_collision=False))
    paper_examples()


if __name__ == "__main__":
    main(sys.argv)
