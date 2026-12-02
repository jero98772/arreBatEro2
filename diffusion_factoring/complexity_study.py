"""Does diffusion factoring run in O(log N) on thermodynamic (p-bit) hardware?

Run:  python3 complexity_study.py          (writes scaling.png and scaling.csv)

For random semiprimes N of 8..40 bits we record, per oddified base b with
r = ord_N(b) > 1:

  layers      programmed heat depth L = ceil(1.5 log2 N)     <- the "log n"
  cells       state size of the heat plane: one cell per residue (N),
              or at least r after the star-growth of Paper 3
  J_return    samples to read 1/r to +-1/(4r^2) from return indicators
              (what a p-bit sampler outputs): ~64 r^3 at 2 sigma (Sec 19.5)
  J_support   samples for the support readout (#distinct endpoints = r): ~ r H_r
  J_collision MEASURED torx p-bit samples until the first useful collision
              b^E = b^E', E != E' (Sec 13.2): birthday law ~ sqrt(pi r / 2)
  t_cell      MEASURED wall time of the ideal cell-level programmed device
              simulated on a CPU (N <= 2^24)

The layer count is logarithmic.  Every resource a p-bit machine actually pays
(cells, or samples) grows like a power of r, and r grows like N for typical
bases, so it is exponential in the bit length.
"""
from __future__ import annotations

import csv
import math
import random
import time

import numpy as np
from sympy import n_order, randprime

import kernels as K
import numtheory as nt
import pbit_backends as pb

SERIES = [  # (key, label, colour slot in fixed order, marker)
    ("layers", "programmed layers L  (log N)", "#257de0", "o"),
    ("cells", "heat-plane cells (N)", "#f47230", "s"),
    ("J_return", "samples: 1/r readout (~64 r³)", "#00b894", "^"),
    ("J_support", "samples: support readout (~r ln r)", "#f2a600", "D"),
    ("J_collision", "samples: collision, measured (~√r)", "#ee7fac", "v"),
]


def semiprime(bits: int, rng: random.Random) -> int:
    while True:
        h = bits // 2
        p = randprime(2 ** (h - 1), 2**h)
        q = randprime(2 ** (bits - h - 1), 2 ** (bits - h))
        if p != q:
            return p * q


def study(bit_sizes=range(8, 41, 4), bases_per_N=4, seed=0):
    rng = random.Random(seed)
    rows = []
    for bits in bit_sizes:
        N = semiprime(bits, rng)
        got = 0
        while got < bases_per_N:
            a = rng.randrange(2, N - 1)
            if math.gcd(a, N) != 1:
                continue
            b = nt.oddify(a, N)
            r = int(n_order(b, N))
            if r < 3:
                continue
            got += 1
            row = {"bits": bits, "N": N, "b": b, "r": r, "layers": K.programmed_depth(N), "cells": N,
                   "J_return": 64 * r**3, "J_support": r * (math.log(r) + 0.5772)}
            Kbits = nt.bitlen_M(N) + 2
            batch = max(512, min(1 << 16, 2 ** math.ceil(math.log2(math.sqrt(r) + 1))))
            t = time.time()
            D, used = pb.torx_collision_relation(N, b, Kbits, batch=batch, seed=rng.randrange(2**31))
            row["t_collision"] = time.time() - t
            assert D is not None and pow(b, D, N) == 1
            row["J_collision"] = used
            row["birthday"] = math.sqrt(math.pi * r / 2)
            if bits <= 24 and got == 1:
                t = time.time()
                assert K.order_from_programmed_diffusion(N, b) == r
                row["t_cell"] = time.time() - t
            rows.append(row)
            print(f"  {bits:2d} bits  N={N:<14d} r={r:<12d} L={row['layers']:3d}"
                  f"  collision samples={used:<8d} (birthday {row['birthday']:9.1f})"
                  f"  1/r readout needs {row['J_return']:.1e}"
                  + (f"  cell-device {row['t_cell']:.2f}s" if "t_cell" in row else ""))
    return rows


def fit_slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def plot(rows, path="scaling.png"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    text, muted, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    fig, ax = plt.subplots(figsize=(9.5, 5.6), dpi=150)
    bits = sorted({r["bits"] for r in rows})
    for key, label, color, marker in SERIES:
        ys = [np.median([r[key] for r in rows if r["bits"] == bt]) for bt in bits]
        ax.plot(bits, ys, color=color, lw=2, marker=marker, ms=7, label=label,
                markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        ax.annotate(label.split("  ")[0] if key == "layers" else label.split(":")[-1].strip() if key.startswith("J") else "cells (N)",
                    (bits[-1], ys[-1]), xytext=(8, {"cells": 8, "J_support": -8}.get(key, 0)), textcoords="offset points",
                    va="center", fontsize=8.5, color=text)
    ax.set_yscale("log")
    ax.set_xlabel("size of N (bits)", color=text)
    ax.set_ylabel("resource count (median over bases)", color=text)
    ax.set_title("Diffusion factoring on p-bits: only the depth is logarithmic", color=text, loc="left",
                 fontsize=12, pad=12)
    ax.grid(True, which="major", color=grid, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(muted)
    ax.tick_params(colors=muted)
    ax.set_xlim(bits[0] - 1, bits[-1] + 11)
    ax.set_xticks(bits)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=text)
    fig.tight_layout()
    fig.savefig(path)
    print(f"wrote {path}")


def main():
    print("Scaling study (torx p-bits for the measured collision column)")
    rows = study()
    with open("scaling.csv", "w", newline="") as fh:
        keys = sorted({k for r in rows for k in r})
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    r = np.array([x["r"] for x in rows], float)
    logN = np.array([math.log2(x["N"]) for x in rows])
    print("fitted exponents:")
    print(f"  layers      vs log2 N : slope {fit_slope(logN, [x['layers'] for x in rows]):.2f}  (1 = logarithmic depth)")
    print(f"  J_collision vs r      : slope {fit_slope(r, [x['J_collision'] for x in rows]):.2f}  (0.5 = birthday / Pollard-rho)")
    print(f"  r           vs N      : slope {fit_slope([x['N'] for x in rows], r):.2f}  (1 = order comparable to N)")
    tc = [(x["N"], x["t_cell"]) for x in rows if "t_cell" in x]
    if len(tc) > 2:
        print(f"  cell-device time vs N : slope {fit_slope(*zip(*tc)):.2f}  (1 = linear in the number of cells)")
    plot(rows)


if __name__ == "__main__":
    main()
