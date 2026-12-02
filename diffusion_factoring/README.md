# Diffusion computing on thermodynamic hardware (thrml + torx)

Implementations of the three papers in `/tmp/test/*.pdf` on Extropic's two
frameworks:

* **torx**: parametrised stochastic circuits (p-bit / p-dit gates)
* **thrml**: block-Gibbs sampling of energy-based models

| Script | Paper | What it does |
|---|---|---|
| `numtheory.py` | Factorization paper, §3, §5, §12 | The digital half of Algorithm 1. It covers preprocessing, the S(a) early collision (Lemma 3.2), oddification (Lemma 3.5), order lifting (Prop 3.6) and factor extraction from any relation (Thm 12.1). It also has Pollard–Brent and trial-division baselines. The self-test factors 1037 composites. |
| `kernels.py` | Factorization paper, Thm 4.1, Thm 11.1, eq. 19.4 | Exact heat kernels. The fixed walk needs O(log²N) steps, and the programmed dyadic layers need ⌈1.5·log₂N⌉. The exact integer counter is the golden model of the ideal device. The self-test checks the closed form (11.2) against the device bit for bit. It also reproduces "rounds to 33 from n = 17" for N=299. |
| `pbit_backends.py` | Factorization paper, §11, §13.2, §22.4 | The diffusion primitive on p-bits. A custom torx gate `PditMulMod` makes one N-state p-dit walk by ×g mod N. The torx `PNOT` exponent registers work too. A thrml layered categorical Gibbs sampler and a thrml free-spin seed source complete the set, along with return, support and collision readouts. |
| `paper1_factoring.py` | Diffusion-Based Integer Factorization | Algorithm 1 with 7 interchangeable order oracles: exact, fixed walk, torx cell, thrml layers, torx exponent, torx collision and thrml collision. It runs the paper's examples N = 299, 1022117, F5 = 2³²+1 and 8219999. |
| `paper2_heat_computer.py` | Computing by Diffusion | Covers spectral extraction (Thm 3.1, with a torx `PditCycle` heat kernel) and the diffusion NAND plus an XOR built from it (Lemma 9.1). It also does #SAT counting in m programmed layers (Thm 13.1, Table 1), the fixed operator T_m (Thm 12.2), Walsh coefficients and Appendix A. |
| `paper3_prototype_n21.py` | Un prototipo mínimo (N=21, a=2) | A JAX ROUND/COMMIT cellular automaton with 4 parallel networks and OR gates, followed by the RC diffusion plane and a capacitor/resistor tolerance check. The same plane also runs as a torx PSWAP token walk and as a thrml walk. Pass other values as `python3 paper3_prototype_n21.py 299 3`. |
| `complexity_study.py` | All three papers | Measures how every resource scales from 8-bit to 40-bit N. Writes `scaling.png` and `scaling.csv`. |

Run any script with `python3 <script>.py` from this directory. The total
runtime is about 5 minutes on a CPU.

## Can Extropic hardware factor in O(log n)?

**No. Only the number of diffusion layers is logarithmic. The papers say
this themselves (factoring paper §19.5, §22.5, §23.1), and the
measurements here confirm it.**

What the programmed heat kernel gives you:
`h_L(e) = 1/r + s(r−s)/(r·4^L)`. So L = ⌈1.5·log₂N⌉ layers determine the
order r. That is real and it is verified exactly in `kernels.py`.

That depth comes with three costs that a p-bit machine must pay:

1. **The state has one cell per residue.** The layers act on a vector of r ≤ N
   temperatures, and simulating that plane takes time linear in N (measured
   slope 1.11). A physical plane needs about N cells, which is exponential
   in the bit length of N.
2. **p-bits give samples, not temperatures.** A p-bit chip outputs individual
   walker positions, not the analog field. There are three ways to read r
   from samples:
   * **Return frequency:** reading r this way needs about 64·r³ samples.
     §19.5 proves an Ω(r³) lower bound.
   * **Support size:** this readout needs about r·ln r samples.
   * **Collisions:** the best readout is collisions (b^E = b^E′ with
     E ≠ E′), which needs about √r samples. That is exactly the birthday /
     Pollard-rho scaling (measured slope 0.50).

   Typical bases have r ≈ N (measured slope 0.97). So every readout is
   exponential in the number of bits, and even the best one is a power
   of N.
3. **Z1 cannot route modular multiplication.** Extropic's Z1 is a sparse,
   fixed-degree p-bit graph, and it cannot implement ×b^(2^t) mod N. The
   thrml experiment shows why local Gibbs dynamics don't substitute for
   that routing:
   * `thrml_path_gibbs` writes the whole walk as one EBM. Its Boltzmann law
     is exactly the programmed walk.
   * But block Gibbs on it freezes for N=299 (3 distinct endpoints instead
     of 33). The modular constraints make each single-site conditional
     almost deterministic.

   What a p-bit chip can contribute is the random exponent bits. Those are
   the `PNOT` gates and free Ising spins used here, and they feed digital
   modular arithmetic (§22.4).

So on thrml/torx-style hardware the algorithm becomes **O(log N) depth ×
√r ≈ N^{1/2} samples**: a hardware-randomised Pollard-rho, not a polynomial
factoring algorithm. Paper 2's #SAT counting has the same shape. It needs m
layers on an ideal 2^m array, but about 4^m samples from p-bits (see part C
of `paper2_heat_computer.py`).

![scaling](scaling.png)

| quantity | fitted exponent | meaning |
|---|---|---|
| layers L vs log₂N | 1.00 | logarithmic depth ✔ |
| collision samples vs r | 0.50 | birthday bound |
| r vs N | 0.97 | the order is comparable to N |
| ideal cell-device time vs N | 1.11 | linear in the number of cells |

## Notes on the mapping

* **One programmed layer.** `B_t = A_t A_t*` with `A_t = (I+T^(2^t))/2` is
  two torx gates with p = ½ (θ = 0): `PditMulMod(g)` followed by
  `PditMulMod(g⁻¹)`. All shifts commute, so the walk's endpoint is
  `b^(E−E′)` with E and E′ uniform L-bit integers. In this form a layer is
  just two `PNOT(θ=0)` p-bits.
* **thrml layers.** Each layer is a two-node categorical EBM with energy
  `−log B_t[x′, x]` and the previous layer clamped. The Gibbs conditional is
  then exactly B_t(·|x). Categorical states use `uint16` via
  `node_shape_dtypes` so that N > 256 works.
* **Cell limit.** The cell-level back-ends (one p-dit with N states) are
  limited to N ≤ 5000 in `paper1_factoring.py`. Beyond that, only the
  exponent-register and collision routes run, which is the papers' own
  conclusion.
