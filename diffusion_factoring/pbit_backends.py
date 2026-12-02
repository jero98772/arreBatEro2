"""Diffusion primitives realised on probabilistic (p-bit) hardware models.

torx  : parametrised stochastic circuits (Extropic's PSC framework)
thrml : block-Gibbs sampling of energy-based models (Extropic's EBM framework)

Programmed layer of the factoring paper (Part III):

    B_t = A_t A_t^*,   A_t = (I + T^{2^t}) / 2

"apply T^{2^t} with probability 1/2, then T^{-2^t} with probability 1/2".
There are two faithful ways to put this on p-bits:

(a) CELL walker.  One pdit with N states (a residue x mod N) carries the
    heat 'particle'.  A custom torx gate `PditMulMod` applies x -> x*g mod N
    with probability sigma(theta) = 1/2.  2L gates = L programmed layers.
    P(walker back at 1) = h_L(e) exactly.  State size grows like N.

(b) EXPONENT register.  Because all shifts commute, the walker's endpoint is
    b^(E - E'), with E, E' independent uniform L-bit integers.  Each bit is a
    single PNOT(theta=0) p-bit (torx) or a free Ising spin (thrml).  The
    modular exponentiation b^E is digital.  'Return' <=> b^E == b^E'; a return
    with E != E' is a relation b^(E-E') = 1, which already factors N
    (Thm 12.1).  This is the collision route of Sec. 13.2 / 22.4.

The thrml CELL version encodes the walk as a Markov chain of categorical
nodes X_0 .. X_L with factors log B_t(x_{t+1} | x_t) and X_0 clamped to 1.
Block Gibbs sampling of this chain samples walker paths.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from thrml.block_management import Block
from thrml.block_sampling import BlockGibbsSpec, SamplingSchedule, sample_states
from thrml.factor import FactorSamplingProgram
from thrml.models.discrete_ebm import CategoricalEBMFactor, CategoricalGibbsConditional
from thrml.models.ising import IsingEBM, IsingSamplingProgram
from thrml.pgm import CategoricalNode, SpinNode
from torx.psc import PNOT, BranchingSimulator, DiscretePCircuit
from torx.psc.gates._pdit import AbstractSinglePditGate

from kernels import programmed_layer_matrix


# ==========================================================================
# custom torx gate: probabilistic modular multiplication on one pdit
# ==========================================================================
class PditMulMod(AbstractSinglePditGate):
    r"""x -> (g x) mod N with probability sigma(theta), else x.

    This is one 'arm' of the star of Paper 3 (a physical permutation
    network R_g), made probabilistic: a single programmed half-step A_t.
    Transition matrix: (1-p) I + p P_g.
    """

    sites: int
    dims: tuple[int, ...] = eqx.field(converter=lambda d: (d,) if isinstance(d, int) else tuple(d))
    g: int = eqx.field(static=True, default=1)

    @property
    def num_branches(self) -> int:
        return 2

    @property
    def branches(self):
        d = self.dims[0]
        x = jnp.arange(d)
        return jnp.stack([x[:, None], ((x * self.g) % d)[:, None]])

    def get_matrix(self, theta):
        d = self.dims[0]
        P = np.zeros((d, d))
        x = np.arange(d)
        P[(x * self.g) % d, x] = 1.0
        p = self.prob(theta)
        return (1 - p) * jnp.eye(d) + p * jnp.asarray(P)


HALF = jnp.zeros(1)  # theta = logit(1/2) = 0


def torx_programmed_circuit(N: int, b: int, L: int) -> DiscretePCircuit:
    gates = []
    g = b % N
    for _ in range(L):
        gates.append(PditMulMod(0, (N,), g))  # A_t
        gates.append(PditMulMod(0, (N,), pow(g, -1, N)))  # A_t^*
        g = g * g % N
    return DiscretePCircuit(gates)


# ==========================================================================
# readouts
# ==========================================================================
@dataclass
class ReturnReadout:
    samples: int
    returns: int
    distinct_endpoints: int

    @property
    def p_hat(self) -> float:
        return self.returns / self.samples

    @property
    def sigma(self) -> float:
        p = max(self.p_hat, 1 / self.samples)
        return math.sqrt(p * (1 - p) / self.samples)


def relation_from_return_readout(ro: ReturnReadout, N: int, b: int, z: float = 4.0) -> Optional[int]:
    """Turn a sampled heat value into a relation b^k = 1.

    The device returns p_hat ~ h_L(e) ~ 1/r.  We test every integer k with
    1/k inside p_hat +- z*sigma and keep the smallest one with b^k == 1 (a
    cheap digital certificate).  We also try the support size: the walker's
    endpoints cover <b>, so #distinct endpoints <= r, with equality once
    samples >> r log r.
    """
    cands = []
    if ro.distinct_endpoints > 0:
        cands.append(ro.distinct_endpoints)
    if ro.returns > 0:
        lo = max(ro.p_hat - z * ro.sigma, 1.0 / N)
        hi = ro.p_hat + z * ro.sigma
        kmin, kmax = max(1, math.floor(1 / hi)), min(N, math.ceil(1 / lo))
        if kmax - kmin <= 200_000:
            cands.extend(range(kmin, kmax + 1))
    for k in sorted(set(cands)):
        if pow(b, k, N) == 1:
            return k
    return None


# ==========================================================================
# torx back-ends
# ==========================================================================
def torx_cell_walker(N: int, b: int, L: int, num_samples: int, seed: int = 0) -> ReturnReadout:
    """(a) programmed heat walker on N cells, torx BranchingSimulator."""
    circ = torx_programmed_circuit(N, b, L)
    sim = BranchingSimulator(num_samples=num_samples)
    compiled = sim.build_circuit(circ, [HALF for _ in circ.gates])
    s = np.asarray(sim.sample(compiled, jnp.array([1], dtype=jnp.int32), jax.random.key(seed)))[:, 0]
    return ReturnReadout(num_samples, int((s == 1).sum()), int(len(np.unique(s))))


_BITS_CACHE: dict = {}


def torx_exponent_bits(K: int, num_samples: int, seed: int = 0) -> np.ndarray:
    """K fair p-bits per sample: one PNOT(theta=0) per bit from |0...0)."""
    if (K, num_samples) not in _BITS_CACHE:
        circ = DiscretePCircuit([PNOT(i) for i in range(K)])
        sim = BranchingSimulator(num_samples=num_samples)
        _BITS_CACHE[(K, num_samples)] = (sim, sim.build_circuit(circ, [HALF] * K))
    sim, compiled = _BITS_CACHE[(K, num_samples)]
    return np.asarray(sim.sample(compiled, jnp.zeros(K, dtype=jnp.int32), jax.random.key(seed)))


def bits_to_ints(bits: np.ndarray) -> list[int]:
    w = [1 << i for i in range(bits.shape[1])]
    return [sum(w[i] for i in np.nonzero(row)[0]) for row in bits]


def torx_exponent_return(N: int, b: int, L: int, num_samples: int, seed: int = 0) -> ReturnReadout:
    """(b) the same h_L(e) from two L-bit p-bit registers E, E'."""
    bits = torx_exponent_bits(2 * L, num_samples, seed)
    E = bits_to_ints(bits[:, :L])
    Ep = bits_to_ints(bits[:, L:])
    ends = [pow(b, e - ep, N) if e >= ep else pow(pow(b, -1, N), ep - e, N) for e, ep in zip(E, Ep)]
    ends = np.array(ends)
    return ReturnReadout(num_samples, int((ends == 1).sum()), int(len(np.unique(ends))))


def collision_relation(N: int, b: int, bit_source, K: int, batch: int, max_batches: int = 1000, seed: int = 0):
    """Sec. 13.2: sample X_i = b^{E_i}; first X_i == X_j with E_i != E_j gives
    the relation D = E_i - E_j.  Returns (D, samples_used)."""
    seen: dict[int, int] = {}
    used = 0
    for it in range(max_batches):
        bits = bit_source(K, batch, seed + it)
        for E in bits_to_ints(bits):
            used += 1
            X = pow(b, E, N)
            if X in seen and seen[X] != E:
                return E - seen[X], used
            seen.setdefault(X, E)
    return None, used


def torx_collision_relation(N, b, K, batch=256, seed=0):
    return collision_relation(N, b, torx_exponent_bits, K, batch, seed=seed)


# ==========================================================================
# thrml back-ends
# ==========================================================================
def _cat_dtype(N: int):
    return jnp.uint8 if N <= 256 else jnp.uint16


def _node_dtypes(N: int):
    return {CategoricalNode: jax.ShapeDtypeStruct((), _cat_dtype(N)), SpinNode: jax.ShapeDtypeStruct((), jnp.bool_)}


def thrml_markov_layers(matrices, start: int, n_walkers: int = 20000, seed: int = 0) -> np.ndarray:
    """Sample X_L of a layered Markov chain with thrml, one Gibbs program per layer.

    Layer t is a two-node categorical EBM (x_t clamped, x_{t+1} free) with
    energy -log P_t[x_{t+1}, x_t] (P_t column-stochastic).  The Gibbs
    conditional of the free node is exactly P_t(. | x_t), so one sweep per
    layer is an exact draw: the layered p-dit picture of a heat plane.
    """
    n = matrices[0].shape[0]
    dt = _cat_dtype(n)
    x = jnp.full((n_walkers, 1), start, dt)
    key = jax.random.key(seed)
    sched = SamplingSchedule(n_warmup=1, n_samples=1, steps_per_sample=1)
    for P in matrices:
        prev, nxt = CategoricalNode(), CategoricalNode()
        W = np.log(np.maximum(np.asarray(P), 1e-30)).T  # W[x_t, x_{t+1}]
        fac = CategoricalEBMFactor([Block([prev]), Block([nxt])], jnp.asarray(W)[None])
        spec = BlockGibbsSpec([Block([nxt])], [Block([prev])], node_shape_dtypes=_node_dtypes(n))
        prog = FactorSamplingProgram(spec, [CategoricalGibbsConditional(n)], [fac], [])
        key, sub = jax.random.split(key)
        keys = jax.random.split(sub, n_walkers)
        init = [jnp.zeros((n_walkers, 1), dt)]
        out = jax.jit(jax.vmap(lambda i, c, k: sample_states(k, prog, sched, i, c, [Block([nxt])])))(init, [x], keys)
        x = out[0][:, 0, :]
    return np.asarray(x).reshape(-1).astype(np.int64)


def thrml_cell_layers(N: int, b: int, L: int, n_walkers: int = 20000, seed: int = 0) -> ReturnReadout:
    """Programmed heat walker on N cells (layers B_0..B_{L-1}) via thrml.
    P(X_L = 1) = h_L(e)."""
    xL = thrml_markov_layers([programmed_layer_matrix(N, b, t) for t in range(L)], 1, n_walkers, seed)
    return ReturnReadout(len(xL), int((xL == 1).sum()), int(len(np.unique(xL))))


def thrml_path_gibbs(
    N: int,
    b: int,
    L: int,
    n_chains: int = 2000,
    n_samples: int = 40,
    warmup: int = 100,
    steps_per_sample: int = 5,
    seed: int = 0,
) -> ReturnReadout:
    """NEGATIVE RESULT kept on purpose: the whole path X_0..X_L as one EBM.

    Energy: -sum_t log B_t[x_{t+1}, x_t] with X_0 clamped.  Its Boltzmann law
    IS the programmed walk.  But block Gibbs (even/odd layers) barely mixes:
    given x_{t-1} and x_{t+1}, the node x_t must lie in
    {x_{t-1} g^{0,+-1}} AND {x_{t+1} h^{0,+-1}}, usually a single point.
    The modular-multiplication constraints freeze the chain, and only the
    last node moves.  It works for tiny groups (N=21), fails for N=299.
    Local p-bit Gibbs dynamics cannot replace the routing network.
    """
    nodes = [CategoricalNode() for _ in range(L + 1)]
    facs = []
    for t in range(L):
        W = np.log(np.maximum(programmed_layer_matrix(N, b, t), 1e-30)).T  # W[x_t, x_{t+1}]
        facs.append(CategoricalEBMFactor([Block([nodes[t]]), Block([nodes[t + 1]])], jnp.asarray(W)[None]))
    odd, even = Block(nodes[1::2]), Block(nodes[2::2])
    free = [blk for blk in (odd, even) if len(blk.nodes)]
    dt = _cat_dtype(N)
    spec = BlockGibbsSpec(free, [Block([nodes[0]])], node_shape_dtypes=_node_dtypes(N))
    prog = FactorSamplingProgram(spec, [CategoricalGibbsConditional(N) for _ in spec.free_blocks], facs, [])
    init = [jnp.ones((n_chains, len(blk.nodes)), dt) for blk in spec.free_blocks]
    # simplest consistent start: the walker never moved (all lazy branches)
    clamp = [jnp.ones((n_chains, 1), init[0].dtype)]
    sched = SamplingSchedule(n_warmup=warmup, n_samples=n_samples, steps_per_sample=steps_per_sample)
    keys = jax.random.split(jax.random.key(seed), n_chains)
    run = jax.jit(jax.vmap(lambda i, c, k: sample_states(k, prog, sched, i, c, [Block([nodes[L]])])))
    xL = np.asarray(run(init, clamp, keys)[0]).reshape(-1)
    # samples within one chain are correlated: count effective size per chain
    return ReturnReadout(len(xL), int((xL == 1).sum()), int(len(np.unique(xL))))


def thrml_spin_bits(K: int, num_samples: int, seed: int = 0, n_chains: int = 64) -> np.ndarray:
    """K free Ising spins (zero bias, zero coupling) = K fair p-bits.

    This is the 'thermodynamic seed source' of Sec. 22.4: the only part of
    the factoring pipeline that a sparse p-bit chip can do natively.
    """
    nodes = [SpinNode() for _ in range(K)]
    edges = [(nodes[i], nodes[(i + 1) % K]) for i in range(K)] if K > 1 else []
    model = IsingEBM(nodes, edges, jnp.zeros(K), jnp.zeros(len(edges)), jnp.array(1.0))
    blocks = [Block(nodes[0::2]), Block(nodes[1::2])] if K > 1 else [Block(nodes)]
    if K % 2 == 1 and K > 1:  # odd ring is not 2-colourable: give the wrap node its own block
        blocks = [Block(nodes[0:-1:2]), Block(nodes[1::2]), Block([nodes[-1]])]
    prog = IsingSamplingProgram(model, blocks, [])
    per_chain = math.ceil(num_samples / n_chains)
    sched = SamplingSchedule(n_warmup=1, n_samples=per_chain, steps_per_sample=1)
    key = jax.random.key(seed)
    init = [jnp.zeros((n_chains, len(blk.nodes)), bool) for blk in blocks]
    keys = jax.random.split(key, n_chains)
    out = jax.vmap(lambda i, k: sample_states(k, prog, sched, i, [], [Block(nodes)]))(init, keys)[0]
    return np.asarray(out).reshape(-1, K)[:num_samples].astype(np.int64)


def thrml_collision_relation(N, b, K, batch=256, seed=0):
    return collision_relation(N, b, thrml_spin_bits, K, batch, seed=seed)
