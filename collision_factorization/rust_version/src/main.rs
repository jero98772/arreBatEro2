//! collide.rs -- Factorization by collision: the sieve-for-local-orders algorithm of
//! Arango Sohm & Velez.  Rust port of collide.cpp.
//!
//! Build:  cargo build --release          (RUSTFLAGS="-C target-cpu=native" for the last few %)
//! Run:    ./target/release/collide 20834298009187501987
//!         ./target/release/collide --selftest
//!         ./target/release/collide --bench 28 --count 10 --threads 2
//!
//! Dependencies: num-bigint / num-integer / num-traits (arbitrary precision, replaces
//! boost::multiprecision) and rayon (replaces OpenMP).  The 128-bit Montgomery layer, the
//! 4-limb Montgomery layer, the NTT and Garner CRT are all in this file.
//!
//! This is the collision algorithm alone: no Pollard rho, no width budget.  The ladder of
//! widths runs until a factor falls out.  The only stops are the machine (memory), the
//! compiled-in transform length 2^NTT_MAXK, and the number of CRT primes MAXCRT.
//!
//! Differences from the C++ original (all deliberate):
//!   * Fix256 tier is 4-limb *Montgomery* instead of Barrett on a 256-bit boost integer.
//!     Same role: fixed-width, inline, no heap node per coefficient (N < 2^254).
//!   * MAXCRT is 16, not 6.  With 6 CRT primes (~366 bits) a convolution over a modulus
//!     above ~170 bits silently wrapped; the C++ clamped need_primes() and carried on.
//!     Here the width guard stops cleanly if more primes would be needed than exist.
//!   * "Stopped by the machine" is a bool on the stats, not the first letter of a string.
//!   * Scratch buffers for the transforms are allocated per CRT prime inside the task
//!     (peak footprint is the same: at most `threads` pairs live at once).
//!   * F_W is converted into L' in place (the chirp multiply) and reversed, rather than
//!     written into a second array at reversed indices.
//!   * Per-thread state that C++ wrote from inside parallel loops (S.e) is returned instead.
//!   * Memory ceiling comes from /proc/meminfo; elsewhere it falls back to 4 GiB.
//!   * Inner NTT loops are not hand-unrolled; LLVM does it.

use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_traits::{FromPrimitive, One, ToPrimitive, Zero};
use rayon::prelude::*;
use std::cmp::{max, min};
use std::sync::{OnceLock, RwLock};
use std::time::Instant;

type Big = BigUint;

// =========================================================================================
// 0. small helpers
// =========================================================================================

fn bitlen(x: &Big) -> u32 {
    x.bits() as u32
}
fn ctz_big(x: &Big) -> u64 {
    x.trailing_zeros().unwrap_or(0)
}
fn limbs_to_big(l: &[u64]) -> Big {
    let mut b = Big::zero();
    for &x in l.iter().rev() {
        b = (b << 64usize) | Big::from(x);
    }
    b
}
fn big_to_limbs<const L: usize>(x: &Big) -> [u64; L] {
    let d = x.to_u64_digits();
    assert!(d.len() <= L, "value does not fit in {} limbs", L);
    let mut out = [0u64; L];
    out[..d.len()].copy_from_slice(&d);
    out
}

/// Extended Euclid on a plain residue.  None when x is not a unit mod n -- which is the
/// signal the algorithm wants: a non-unit exposes a factor.
fn modinv_plain(x: &Big, n: &Big) -> Option<Big> {
    let xi = BigInt::from(x % n);
    let ni = BigInt::from(n.clone());
    let e = xi.extended_gcd(&ni);
    if !e.gcd.is_one() {
        return None;
    }
    e.x.mod_floor(&ni).to_biguint()
}

/// splitmix64.  Deterministic, no external crate.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn rand_big(rng: &mut Rng, lo: &Big, hi: &Big) -> Big {
    let bits = bitlen(hi) as usize + 8;
    let mut x = Big::zero();
    for _ in 0..(bits + 63) / 64 {
        x = (x << 64usize) + Big::from(rng.next());
    }
    lo + x % (hi - lo)
}

// =========================================================================================
// 1. The modulus layer.  Section 3 is written once against `Modulus` and instantiated
//    three times:
//      ModU128    128-bit Montgomery, N < 2^126.
//      ModFix256  4-limb Montgomery, N < 2^254, inline storage.
//      ModBig     arbitrary precision, Barrett.
//    to()/from() are the Montgomery conversions (identities for ModBig).
// =========================================================================================

pub trait Modulus: Default + Send + Sync {
    type V: Clone + PartialEq + Default + Send + Sync;
    /// pessimistic bytes per coefficient, for the width guard
    const COEFF_BYTES: f64;

    fn init(&mut self, n: &Big);
    fn n(&self) -> &Self::V;
    fn r1(&self) -> &Self::V;
    fn mone(&self) -> &Self::V;
    fn mul(&self, a: &Self::V, b: &Self::V) -> Self::V;
    fn add(&self, a: &Self::V, b: &Self::V) -> Self::V;
    fn sub(&self, a: &Self::V, b: &Self::V) -> Self::V;
    fn to(&self, x: &Self::V) -> Self::V;
    fn from(&self, x: &Self::V) -> Self::V;
    /// plain residue <-> Big
    fn from_big(&self, x: &Big) -> Self::V;
    fn to_big(&self, x: &Self::V) -> Big;
    /// plain residue of x mod n
    fn from_u64(&self, x: u64) -> Self::V;
    /// plain residue x, reduced mod p
    fn rem_u64(&self, x: &Self::V, p: u64) -> u64;
    /// gcd(x, n).  Works on internal form too: R is coprime to the odd n.
    fn gcd_n(&self, x: &Self::V) -> Self::V;

    fn zero(&self) -> Self::V {
        Self::V::default()
    }
    /// g is a plain gcd result: a proper factor means g != 1 and g != n
    fn is_proper(&self, g: &Self::V) -> bool {
        *g != self.from_u64(1) && g != self.n()
    }
    fn gcd_gt1(&self, x: &Self::V) -> bool {
        self.gcd_n(x) != self.from_u64(1)
    }
    /// inverse of an internal-form element, internal form out; None when not a unit
    fn minv(&self, xm: &Self::V) -> Option<Self::V> {
        let plain = self.to_big(&self.from(xm));
        let inv = modinv_plain(&plain, &self.to_big(self.n()))?;
        Some(self.to(&self.from_big(&inv)))
    }
    fn pow_u64(&self, a: &Self::V, mut e: u64) -> Self::V {
        let mut r = self.r1().clone();
        let mut a = a.clone();
        while e > 0 {
            if e & 1 == 1 {
                r = self.mul(&r, &a);
            }
            e >>= 1;
            if e > 0 {
                a = self.mul(&a, &a);
            }
        }
        r
    }
    fn pow_big(&self, a: &Self::V, e: &Big) -> Self::V {
        let mut r = self.r1().clone();
        let mut a = a.clone();
        let nb = e.bits();
        for i in 0..nb {
            if e.bit(i) {
                r = self.mul(&r, &a);
            }
            if i + 1 < nb {
                a = self.mul(&a, &a);
            }
        }
        r
    }
}

// ------------------------------------------------------------------ 128-bit Montgomery
struct U256 {
    lo: u128,
    hi: u128,
}
#[inline(always)]
fn mul_wide(a: u128, b: u128) -> U256 {
    let (a0, a1, b0, b1) = (a as u64, (a >> 64) as u64, b as u64, (b >> 64) as u64);
    let p00 = a0 as u128 * b0 as u128;
    let p01 = a0 as u128 * b1 as u128;
    let p10 = a1 as u128 * b0 as u128;
    let p11 = a1 as u128 * b1 as u128;
    let mid = (p00 >> 64) + (p01 as u64) as u128 + (p10 as u64) as u128; // < 3 * 2^64
    U256 {
        lo: (mid << 64) | (p00 as u64) as u128,
        hi: p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64),
    }
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    if a == 0 {
        return b;
    }
    if b == 0 {
        return a;
    }
    let sh = (a | b).trailing_zeros();
    a >>= a.trailing_zeros();
    loop {
        b >>= b.trailing_zeros();
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        b -= a;
        if b == 0 {
            break;
        }
    }
    a << sh
}

#[derive(Default)]
pub struct ModU128 {
    n: u128,
    ninv: u128,
    r1: u128,
    r2: u128,
    mone: u128,
}
impl ModU128 {
    #[inline(always)]
    fn redc(&self, t: &U256) -> u128 {
        let m = t.lo.wrapping_mul(self.ninv);
        let mn = mul_wide(m, self.n);
        let lo = t.lo.wrapping_add(mn.lo);
        let hi = t.hi + mn.hi + (lo < t.lo) as u128; // low 128 bits are zero by construction
        if hi >= self.n {
            hi - self.n
        } else {
            hi
        }
    }
}
impl Modulus for ModU128 {
    type V = u128;
    const COEFF_BYTES: f64 = 16.0;
    fn init(&mut self, nb: &Big) {
        let n = nb.to_u128().expect("modulus too large for ModU128");
        assert!(n & 1 == 1);
        assert!(128 - n.leading_zeros() <= 126); // add/sub and the redc bound need this
        let mut inv = n; // an odd n inverts itself mod 2^3
        for _ in 0..7 {
            inv = inv.wrapping_mul(2u128.wrapping_sub(n.wrapping_mul(inv)));
        }
        self.n = n;
        self.ninv = inv.wrapping_neg(); // -n^{-1} mod 2^128
        let mut r1 = u128::MAX % n + 1; // 2^128 mod n
        if r1 == n {
            r1 = 0;
        }
        let mut r2 = r1; // 2^256 mod n, by 128 doublings
        for _ in 0..128 {
            r2 <<= 1;
            if r2 >= n {
                r2 -= n;
            }
        }
        self.r1 = r1;
        self.r2 = r2;
        self.mone = n - r1;
    }
    fn n(&self) -> &u128 {
        &self.n
    }
    fn r1(&self) -> &u128 {
        &self.r1
    }
    fn mone(&self) -> &u128 {
        &self.mone
    }
    #[inline(always)]
    fn mul(&self, a: &u128, b: &u128) -> u128 {
        self.redc(&mul_wide(*a, *b))
    }
    #[inline(always)]
    fn add(&self, a: &u128, b: &u128) -> u128 {
        let t = a + b;
        if t >= self.n {
            t - self.n
        } else {
            t
        }
    }
    #[inline(always)]
    fn sub(&self, a: &u128, b: &u128) -> u128 {
        if a >= b {
            a - b
        } else {
            a + self.n - b
        }
    }
    fn to(&self, x: &u128) -> u128 {
        self.mul(&(x % self.n), &self.r2)
    }
    fn from(&self, x: &u128) -> u128 {
        self.redc(&U256 { lo: *x, hi: 0 })
    }
    fn from_big(&self, x: &Big) -> u128 {
        x.to_u128().expect("value exceeds 128 bits")
    }
    fn to_big(&self, x: &u128) -> Big {
        Big::from(*x)
    }
    fn from_u64(&self, x: u64) -> u128 {
        x as u128 % self.n
    }
    #[inline(always)]
    fn rem_u64(&self, x: &u128, p: u64) -> u64 {
        (*x % p as u128) as u64
    }
    fn gcd_n(&self, x: &u128) -> u128 {
        gcd_u128(*x, self.n)
    }
}

// ------------------------------------------------------------------ 4-limb Montgomery
type L4 = [u64; 4];

#[inline(always)]
fn ge4(a: &L4, b: &L4) -> bool {
    for i in (0..4).rev() {
        if a[i] != b[i] {
            return a[i] > b[i];
        }
    }
    true
}
#[inline(always)]
fn add4(a: &L4, b: &L4) -> (L4, bool) {
    let mut r = [0u64; 4];
    let mut c = false;
    for i in 0..4 {
        let (s1, c1) = a[i].overflowing_add(b[i]);
        let (s2, c2) = s1.overflowing_add(c as u64);
        r[i] = s2;
        c = c1 | c2;
    }
    (r, c)
}
#[inline(always)]
fn sub4(a: &L4, b: &L4) -> (L4, bool) {
    let mut r = [0u64; 4];
    let mut br = false;
    for i in 0..4 {
        let (s1, b1) = a[i].overflowing_sub(b[i]);
        let (s2, b2) = s1.overflowing_sub(br as u64);
        r[i] = s2;
        br = b1 | b2;
    }
    (r, br)
}

/// Mont over R = 2^256, odd n < 2^254 (so a+b never overflows 256 bits).
#[derive(Default)]
pub struct ModFix256 {
    n: L4,
    ninv: u64,
    r1: L4,
    r2: L4,
    mone: L4,
}
impl ModFix256 {
    #[inline(always)]
    fn mmul(&self, a: &L4, b: &L4) -> L4 {
        let n = &self.n;
        let mut t = [0u64; 6];
        for i in 0..4 {
            let bi = b[i] as u128;
            let mut c: u128 = 0;
            for j in 0..4 {
                let s = t[j] as u128 + a[j] as u128 * bi + c;
                t[j] = s as u64;
                c = s >> 64;
            }
            let s = t[4] as u128 + c;
            t[4] = s as u64;
            t[5] = (s >> 64) as u64;
            let m = t[0].wrapping_mul(self.ninv) as u128;
            let s = t[0] as u128 + m * n[0] as u128;
            let mut c = s >> 64;
            for j in 1..4 {
                let s = t[j] as u128 + m * n[j] as u128 + c;
                t[j - 1] = s as u64;
                c = s >> 64;
            }
            let s = t[4] as u128 + c;
            t[3] = s as u64;
            t[4] = t[5] + (s >> 64) as u64;
        }
        let r = [t[0], t[1], t[2], t[3]];
        if t[4] != 0 || ge4(&r, n) {
            sub4(&r, n).0
        } else {
            r
        }
    }
    fn dbl_mod(&self, x: &L4) -> L4 {
        let t = add4(x, x).0;
        if ge4(&t, &self.n) {
            sub4(&t, &self.n).0
        } else {
            t
        }
    }
}
impl Modulus for ModFix256 {
    type V = L4;
    const COEFF_BYTES: f64 = 32.0;
    fn init(&mut self, nb: &Big) {
        assert!(nb.is_odd());
        assert!(bitlen(nb) <= 254);
        let n: L4 = big_to_limbs(nb);
        let mut inv = n[0];
        for _ in 0..6 {
            inv = inv.wrapping_mul(2u64.wrapping_sub(n[0].wrapping_mul(inv)));
        }
        self.n = n;
        self.ninv = inv.wrapping_neg();
        let mut x: L4 = [1, 0, 0, 0];
        for _ in 0..256 {
            x = self.dbl_mod(&x);
        }
        self.r1 = x; // 2^256 mod n
        for _ in 0..256 {
            x = self.dbl_mod(&x);
        }
        self.r2 = x; // 2^512 mod n
        self.mone = sub4(&n, &self.r1).0;
    }
    fn n(&self) -> &L4 {
        &self.n
    }
    fn r1(&self) -> &L4 {
        &self.r1
    }
    fn mone(&self) -> &L4 {
        &self.mone
    }
    #[inline(always)]
    fn mul(&self, a: &L4, b: &L4) -> L4 {
        self.mmul(a, b)
    }
    #[inline(always)]
    fn add(&self, a: &L4, b: &L4) -> L4 {
        let t = add4(a, b).0;
        if ge4(&t, &self.n) {
            sub4(&t, &self.n).0
        } else {
            t
        }
    }
    #[inline(always)]
    fn sub(&self, a: &L4, b: &L4) -> L4 {
        let (d, br) = sub4(a, b);
        if br {
            add4(&d, &self.n).0
        } else {
            d
        }
    }
    fn to(&self, x: &L4) -> L4 {
        self.mmul(x, &self.r2)
    }
    fn from(&self, x: &L4) -> L4 {
        self.mmul(x, &[1, 0, 0, 0])
    }
    fn from_big(&self, x: &Big) -> L4 {
        big_to_limbs(x)
    }
    fn to_big(&self, x: &L4) -> Big {
        limbs_to_big(x)
    }
    fn from_u64(&self, x: u64) -> L4 {
        if self.n[1] | self.n[2] | self.n[3] == 0 {
            [x % self.n[0], 0, 0, 0]
        } else {
            [x, 0, 0, 0]
        }
    }
    #[inline(always)]
    fn rem_u64(&self, x: &L4, p: u64) -> u64 {
        let mut r: u128 = 0;
        for i in (0..4).rev() {
            r = ((r << 64) | x[i] as u128) % p as u128;
        }
        r as u64
    }
    fn gcd_n(&self, x: &L4) -> L4 {
        big_to_limbs(&limbs_to_big(x).gcd(&limbs_to_big(&self.n)))
    }
}

// ------------------------------------------------------------------ arbitrary precision
#[derive(Default)]
pub struct ModBig {
    n: Big,
    r1: Big,
    mone: Big,
    mu: Big,
    k: usize,
}
impl ModBig {
    /// Barrett: two multiplications and two shifts in place of one division.
    /// Valid for x < n^2, which is the range a product of two residues occupies.
    fn reduce(&self, x: &Big) -> Big {
        let q = ((x >> (self.k - 1)) * &self.mu) >> (self.k + 1);
        let mut r = x - q * &self.n;
        while r >= self.n {
            r -= &self.n;
        }
        r
    }
}
impl Modulus for ModBig {
    type V = Big;
    const COEFF_BYTES: f64 = 80.0;
    fn init(&mut self, nb: &Big) {
        self.n = nb.clone();
        self.r1 = Big::one();
        self.mone = nb - 1u32;
        self.k = bitlen(nb) as usize;
        self.mu = (Big::one() << (2 * self.k)) / nb;
    }
    fn n(&self) -> &Big {
        &self.n
    }
    fn r1(&self) -> &Big {
        &self.r1
    }
    fn mone(&self) -> &Big {
        &self.mone
    }
    fn mul(&self, a: &Big, b: &Big) -> Big {
        self.reduce(&(a * b))
    }
    fn add(&self, a: &Big, b: &Big) -> Big {
        let mut t = a + b;
        if t >= self.n {
            t -= &self.n;
        }
        t
    }
    fn sub(&self, a: &Big, b: &Big) -> Big {
        if a >= b {
            a - b
        } else {
            a + &self.n - b
        }
    }
    fn to(&self, x: &Big) -> Big {
        x % &self.n
    }
    fn from(&self, x: &Big) -> Big {
        x.clone()
    }
    fn from_big(&self, x: &Big) -> Big {
        x.clone()
    }
    fn to_big(&self, x: &Big) -> Big {
        x.clone()
    }
    fn from_u64(&self, x: u64) -> Big {
        Big::from(x) % &self.n
    }
    fn rem_u64(&self, x: &Big, p: u64) -> u64 {
        (x % p).to_u64().unwrap()
    }
    fn gcd_n(&self, x: &Big) -> Big {
        x.gcd(&self.n)
    }
}

// ------------------------------------------------------------------ Miller-Rabin
const MR_SMALL: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
const MR_BASES: [u64; 13] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41];

fn is_prime_big(n: &Big) -> bool {
    if *n < Big::from(2u32) {
        return false;
    }
    for &p in &MR_SMALL {
        if *n == Big::from(p) {
            return true;
        }
        if (n % p).is_zero() {
            return false;
        }
    }
    let nm1 = n - 1u32;
    let s = ctz_big(&nm1);
    let d = &nm1 >> s as usize;
    for &a in &MR_BASES {
        let mut x = Big::from(a).modpow(&d, n);
        if x.is_one() || x == nm1 {
            continue;
        }
        let mut comp = true;
        for _ in 1..s {
            x = (&x * &x) % n;
            if x == nm1 {
                comp = false;
                break;
            }
        }
        if comp {
            return false;
        }
    }
    true // deterministic below 3.3e24, strong-probable-prime above
}

// ------------------------------------------------------------------ Montgomery mod p < 2^62 (NTT primes)
#[derive(Clone, Copy, Default)]
struct Mont64 {
    n: u64,
    ninv: u64,
    r1: u64,
    r2: u64,
}
impl Mont64 {
    fn init(n: u64) -> Mont64 {
        // add()/sub() test the sign of a+b-n by bit 63: valid only while a+b < 2^63
        assert!(n < (1u64 << 62));
        let mut inv = 1u64;
        for _ in 0..6 {
            inv = inv.wrapping_mul(2u64.wrapping_sub(n.wrapping_mul(inv)));
        }
        let r1 = ((1u128 << 64) % n as u128) as u64;
        let r2 = (((r1 as u128) << 64) % n as u128) as u64;
        Mont64 { n, ninv: inv.wrapping_neg(), r1, r2 }
    }
    #[inline(always)]
    fn redc(&self, t: u128) -> u64 {
        let m = (t as u64).wrapping_mul(self.ninv);
        let x = ((t + m as u128 * self.n as u128) >> 64) as u64;
        if x >= self.n {
            x - self.n
        } else {
            x
        }
    }
    #[inline(always)]
    fn mul(&self, a: u64, b: u64) -> u64 {
        self.redc(a as u128 * b as u128)
    }
    #[inline(always)]
    fn add(&self, a: u64, b: u64) -> u64 {
        let t = a.wrapping_add(b).wrapping_sub(self.n);
        t.wrapping_add(self.n & (t >> 63).wrapping_neg())
    }
    #[inline(always)]
    fn sub(&self, a: u64, b: u64) -> u64 {
        let t = a.wrapping_sub(b);
        t.wrapping_add(self.n & (t >> 63).wrapping_neg())
    }
    fn to(&self, x: u64) -> u64 {
        self.mul(x % self.n, self.r2)
    }
    #[inline(always)]
    fn from(&self, x: u64) -> u64 {
        self.redc(x as u128)
    }
    fn pow(&self, mut a: u64, mut e: u64) -> u64 {
        let mut r = self.r1;
        while e > 0 {
            if e & 1 == 1 {
                r = self.mul(r, a);
            }
            a = self.mul(a, a);
            e >>= 1;
        }
        r
    }
}

fn is_prime64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    for &p in &MR_SMALL {
        if n == p {
            return true;
        }
        if n % p == 0 {
            return false;
        }
    }
    let m = Mont64::init(n);
    let s = (n - 1).trailing_zeros();
    let d = (n - 1) >> s;
    let mone = n - m.r1;
    for &a in &MR_SMALL {
        let mut x = m.pow(m.to(a), d);
        if x == m.r1 || x == mone {
            continue;
        }
        let mut comp = true;
        for _ in 1..s {
            x = m.mul(x, x);
            if x == mone {
                comp = false;
                break;
            }
        }
        if comp {
            return false;
        }
    }
    true
}

// =========================================================================================
// 2. Number-theoretic transform and convolution over Z/NZ
// =========================================================================================

const NTT_MAXK: usize = 30; // transform length up to 2^30; memory binds long before this does
const MAXCRT: usize = 16; // CRT primes; see the header for why this is not 6

struct NttPrime {
    p: u64,
    m: Mont64,
    rt: [u64; NTT_MAXK + 1],
    irt: [u64; NTT_MAXK + 1],
    rate2: [u64; NTT_MAXK],
    irate2: [u64; NTT_MAXK],
}

impl NttPrime {
    /// p in (2^61, 2^62)  =>  x/p < 8 for every x < 2^64
    #[inline(always)]
    fn red64(&self, mut x: u64) -> u64 {
        let p = self.p;
        let (p4, p2) = (p << 2, p << 1);
        if x >= p4 {
            x -= p4;
        }
        if x >= p2 {
            x -= p2;
        }
        if x >= p {
            x -= p;
        }
        x
    }
    fn setup(&mut self, top_root: u64) {
        let m = self.m;
        self.rt[NTT_MAXK] = top_root;
        self.irt[NTT_MAXK] = m.pow(top_root, (1u64 << NTT_MAXK) - 1);
        for i in (0..NTT_MAXK).rev() {
            self.rt[i] = m.mul(self.rt[i + 1], self.rt[i + 1]);
            self.irt[i] = m.mul(self.irt[i + 1], self.irt[i + 1]);
        }
        let (mut prod, mut iprod) = (m.r1, m.r1);
        for i in 0..=NTT_MAXK - 2 {
            self.rate2[i] = m.mul(self.rt[i + 2], prod);
            self.irate2[i] = m.mul(self.irt[i + 2], iprod);
            prod = m.mul(prod, self.irt[i + 2]);
            iprod = m.mul(iprod, self.rt[i + 2]);
        }
    }
}

fn make_ntt_primes(s: usize) -> Vec<NttPrime> {
    let mut v = Vec::new();
    let step = 1u64 << NTT_MAXK;
    let mut k = (1u64 << (62 - NTT_MAXK)) - 1; // p < 2^62 so that 4p fits in u64
    let mut rng = Rng(0x5EED);
    while v.len() < s && k > 2 {
        let p = k * step + 1;
        k -= 1;
        if !is_prime64(p) {
            continue;
        }
        let m = Mont64::init(p);
        let e = (p - 1) >> NTT_MAXK;
        let mut g = 0u64;
        for _ in 0..400 {
            let c = m.pow(m.to(2 + rng.next() % (p - 4)), e);
            if m.pow(c, 1u64 << (NTT_MAXK - 1)) != m.r1 {
                g = c;
                break;
            }
        }
        if g == 0 {
            continue;
        }
        let mut np = NttPrime {
            p,
            m,
            rt: [0; NTT_MAXK + 1],
            irt: [0; NTT_MAXK + 1],
            rate2: [0; NTT_MAXK],
            irate2: [0; NTT_MAXK],
        };
        np.setup(g);
        v.push(np);
    }
    v
}

/// ACL-style radix-2: forward leaves bit-reversed order, inverse consumes it.
fn ntt_forward(p: &NttPrime, a: &mut [u64]) {
    let m = &p.m;
    let n = a.len();
    let h = n.trailing_zeros() as usize;
    for len in 0..h {
        let pp = 1usize << (h - len - 1);
        let mut rot = m.r1;
        for s in 0..(1usize << len) {
            let off = s << (h - len);
            let (x, y) = a[off..off + 2 * pp].split_at_mut(pp);
            for (xi, yi) in x.iter_mut().zip(y.iter_mut()) {
                let l = *xi;
                let r = m.mul(*yi, rot);
                *xi = m.add(l, r);
                *yi = m.sub(l, r);
            }
            if s + 1 != (1usize << len) {
                rot = m.mul(rot, p.rate2[(!s).trailing_zeros() as usize]);
            }
        }
    }
}
fn ntt_inverse(p: &NttPrime, a: &mut [u64]) {
    let m = &p.m;
    let n = a.len();
    let h = n.trailing_zeros() as usize;
    for len in (1..=h).rev() {
        let pp = 1usize << (h - len);
        let mut irot = m.r1;
        for s in 0..(1usize << (len - 1)) {
            let off = s << (h - len + 1);
            let (x, y) = a[off..off + 2 * pp].split_at_mut(pp);
            for (xi, yi) in x.iter_mut().zip(y.iter_mut()) {
                let l = *xi;
                let r = *yi;
                *xi = m.add(l, r);
                *yi = m.mul(m.sub(l, r), irot);
            }
            if s + 1 != (1usize << (len - 1)) {
                irot = m.mul(irot, p.irate2[(!s).trailing_zeros() as usize]);
            }
        }
    }
    let ninv = m.pow(m.to(p.red64(n as u64)), p.p - 2);
    for x in a.iter_mut() {
        *x = m.mul(*x, ninv);
    }
}

/// The NTT primes are found once per process.
fn ntt_primes() -> &'static [NttPrime] {
    static V: OnceLock<Vec<NttPrime>> = OnceLock::new();
    V.get_or_init(|| make_ntt_primes(MAXCRT))
}

/// Garner's pairwise inverses p_j^{-1} mod p_i, built once.  Row stride is MAXCRT.
fn garner_inv() -> &'static [u64] {
    static T: OnceLock<Vec<u64>> = OnceLock::new();
    T.get_or_init(|| {
        let pr = ntt_primes();
        let mut v = vec![0u64; MAXCRT * MAXCRT];
        for i in 0..pr.len().min(MAXCRT) {
            for j in 0..i {
                let mi = &pr[i].m;
                v[i * MAXCRT + j] = mi.pow(mi.mul(pr[i].red64(pr[j].p), mi.r2), pr[i].p - 2);
            }
        }
        v
    })
}

fn bitlen_u64(x: u64) -> u32 {
    if x == 0 {
        0
    } else {
        64 - x.leading_zeros()
    }
}

/// How many CRT primes a convolution of `terms` terms over a modulus of `nbits` bits needs.
fn need_primes_for(nbits: u32, terms: usize) -> usize {
    let need = 2 * nbits + bitlen_u64(terms as u64 + 1) + 1;
    max(1, ((need + 60) / 61) as usize)
}

/// What one ladder step at width W really costs, in bytes.
fn width_bytes(w_: u64, sprimes: usize, threads: usize, coeff_bytes: f64) -> f64 {
    let n = 2.0 * w_ as f64; // cyclic transform length
    let pairs = min(threads, sprimes) as f64; // only the threads that run grow one
    let w = w_ as f64;
    sprimes as f64 * n * 8.0 // CRT residue planes
        + pairs * 2.0 * n * 8.0 // fa/fb scratch
        + 5.0 * w * coeff_bytes // Lp + Pp + cv live across conv
        + 0.15 * 5.0 * w * coeff_bytes // allocator slack, measured
}

/// C(a) = a(a-1)/2, the chirp exponent
#[inline]
fn tri(a: u64) -> u64 {
    if a > 0 {
        a * (a - 1) / 2
    } else {
        0
    }
}

/// Polynomial arithmetic over Z/NZ.  Coefficients are plain residues in [0,N).
struct PolyRing<M: Modulus> {
    m: M,
    pr: &'static [NttPrime],
    butterflies: i64,
    pmod: Vec<M::V>, // p_i mod N, internal form; depends only on N
    res: Vec<u64>,
}

impl<M: Modulus> PolyRing<M> {
    fn new() -> Self {
        PolyRing { m: M::default(), pr: ntt_primes(), butterflies: 0, pmod: Vec::new(), res: Vec::new() }
    }
    fn init(&mut self, n: &Big) {
        self.m.init(n);
        let pm: Vec<M::V> = self.pr.iter().map(|p| self.m.to(&self.m.from_u64(p.p))).collect();
        self.pmod = pm;
    }
    fn need_primes(&self, terms: usize) -> usize {
        let k = need_primes_for(bitlen(&self.m.to_big(self.m.n())), terms);
        max(1, min(k, self.pr.len()))
    }

    /// cyc = 0 : linear convolution.  cyc = L : cyclic convolution of length L (a power of two).
    fn conv(&mut self, a: &[M::V], b: &[M::V], cyc: usize, c: &mut Vec<M::V>) {
        let (rl, n) = if cyc > 0 {
            (cyc, cyc)
        } else {
            let rl = a.len() + b.len() - 1;
            (rl, rl.next_power_of_two())
        };
        let s = self.need_primes(min(n, min(a.len(), b.len())));
        assert!(s <= MAXCRT);
        if self.res.len() < s * rl {
            self.res.resize(s * rl, 0);
        }
        let pr = self.pr;
        let m = &self.m;
        // The s transforms are completely independent: one per CRT prime, no shared state.
        let bf: i64 = self.res[..s * rl]
            .par_chunks_mut(rl)
            .enumerate()
            .map(|(t, dst)| {
                let p = &pr[t];
                let mut fa = vec![0u64; n];
                let mut fb = vec![0u64; n];
                for (i, x) in a.iter().enumerate() {
                    let v = p.m.mul(m.rem_u64(x, p.p), p.m.r2);
                    if i < n {
                        fa[i] = v;
                    } else {
                        fa[i % n] = p.m.add(fa[i % n], v);
                    }
                }
                for (i, x) in b.iter().enumerate() {
                    let v = p.m.mul(m.rem_u64(x, p.p), p.m.r2);
                    if i < n {
                        fb[i] = v;
                    } else {
                        fb[i % n] = p.m.add(fb[i % n], v);
                    }
                }
                ntt_forward(p, &mut fa);
                ntt_forward(p, &mut fb);
                for i in 0..n {
                    fa[i] = p.m.mul(fa[i], fb[i]);
                }
                ntt_inverse(p, &mut fa);
                for i in 0..rl {
                    dst[i] = p.m.from(fa[i]);
                }
                3 * n as i64 * n.trailing_zeros() as i64 / 2
            })
            .sum();
        self.butterflies += bf;

        // Garner.
        let invm = garner_inv();
        let pm = &self.pmod;
        let res = &self.res;
        c.clear();
        c.resize(rl, m.zero());
        c.par_iter_mut().enumerate().for_each(|(idx, out)| {
            let mut t = [0u64; MAXCRT];
            for i in 0..s {
                let mi = &pr[i].m;
                let mut cur = res[i * rl + idx];
                for j in 0..i {
                    cur = mi.sub(cur, pr[i].red64(t[j]));
                    cur = mi.mul(cur, invm[i * MAXCRT + j]); // plain * mont = plain
                }
                t[i] = cur;
            }
            let mut acc = m.zero();
            for i in (0..s).rev() {
                acc = m.mul(&acc, &pm[i]); // plain * mont = plain
                acc = m.add(&acc, &m.from_u64(t[i]));
            }
            *out = acc;
        });
    }
}

// =========================================================================================
// 3. The algorithm
// =========================================================================================

#[derive(Clone)]
struct CollideStats {
    how: &'static str,
    w: u64,
    b1: u64,
    e: u64, // exponent of the local return that split N
    butterflies: i64,
    bases_tried: i32,
    stopped: bool, // transform length, CRT primes, or memory ended the ladder
}
impl Default for CollideStats {
    fn default() -> Self {
        CollideStats { how: "none", w: 0, b1: 0, e: 0, butterflies: 0, bases_tried: 0, stopped: false }
    }
}

#[derive(Clone, Copy)]
struct Params {
    threads: usize,
    b1: u64,
    psw: u64,
    max_bytes: f64, // 0 = no ceiling
}

// ------------------------------------------------------------------ prime table (shared, grown once)
struct PrimeTable {
    primes: Vec<u32>,
    cap: u64, // every prime <= cap is in `primes`
}
impl PrimeTable {
    /// extends the table by sieving only (cap, limit] against the primes it already holds
    fn build(&mut self, limit: u64) {
        if limit <= self.cap {
            return;
        }
        if self.primes.is_empty() {
            self.primes.push(2);
        }
        let mut lo = self.cap + 1;
        let hi = limit;
        if lo & 1 == 0 {
            lo += 1; // first odd > cap
        }
        if hi >= lo {
            let cnt = ((hi - lo) / 2) as usize + 1; // lo, lo+2, ... <= hi
            let mut comp = vec![0u8; cnt];
            let mut q = 3u64;
            while q * q <= hi {
                if q > 3 {
                    // q must itself be prime
                    let mut d = 3u64;
                    let mut pr = true;
                    while d * d <= q {
                        if q % d == 0 {
                            pr = false;
                            break;
                        }
                        d += 2;
                    }
                    if !pr {
                        q += 2;
                        continue;
                    }
                }
                let mut start = q * q;
                if start < lo {
                    start = ((lo + q - 1) / q) * q;
                    if start & 1 == 0 {
                        start += q; // keep it odd
                    }
                }
                let mut j = start;
                while j <= hi {
                    comp[((j - lo) / 2) as usize] = 1;
                    j += 2 * q;
                }
                q += 2;
            }
            for i in 0..cnt {
                if comp[i] == 0 {
                    self.primes.push((lo + 2 * i as u64) as u32);
                }
            }
        }
        self.cap = limit;
    }
    /// index of the first prime strictly greater than x -- O(log n)
    fn lower(&self, x: u64) -> usize {
        let x = min(x, u32::MAX as u64);
        self.primes.partition_point(|&p| p as u64 <= x)
    }
}
static G_PT: RwLock<PrimeTable> = RwLock::new(PrimeTable { primes: Vec::new(), cap: 1 });

fn pt_build(limit: u64) {
    G_PT.write().unwrap().build(limit);
}

const MAXGAP: usize = 512;

enum BuildF<V> {
    Factor(V, u64, &'static str),
    Failed,
    Ok(Vec<V>),
}

struct Collider<M: Modulus> {
    m: M,
    n: M::V,
    r: PolyRing<M>,
    s: CollideStats,
    b1_start: u64,
    prime_switch: u64,
    threads: usize,
    max_bytes: f64,
    gp: Vec<M::V>, // c^d for even gaps d, indexed by d/2, kept across calls
    gp_for: Option<M::V>,
    s1_cursor: usize,
    s1_cursor_lo: u64,
}

impl<M: Modulus> Collider<M> {
    fn new(p: &Params) -> Self {
        Collider {
            m: M::default(),
            n: M::V::default(),
            r: PolyRing::new(),
            s: CollideStats::default(),
            b1_start: p.b1,
            prime_switch: p.psw,
            threads: max(1, p.threads),
            max_bytes: p.max_bytes,
            gp: Vec::new(),
            gp_for: None,
            s1_cursor: 0,
            s1_cursor_lo: u64::MAX,
        }
    }

    // ---------------------------------------------------------- stage 1 (serial by nature)
    /// replay a batch one prime-power step at a time to find which step split N
    fn replay(&self, c0: &M::V, steps: &[(u32, u64)]) -> Option<M::V> {
        let m = &self.m;
        let mut c = c0.clone();
        for &(l, big_l) in steps {
            let mut k = big_l;
            while k > 1 {
                c = m.pow_u64(&c, l as u64);
                let g = m.gcd_n(&m.sub(&c, m.r1()));
                if m.is_proper(&g) {
                    return Some(g);
                }
                k /= l as u64;
            }
        }
        None
    }

    /// c <- c^{l^floor(log_l hi)} for primes l in (lo,hi].
    fn stage1(&mut self, c: &mut M::V, lo: u64, hi: u64) -> Option<M::V> {
        pt_build(hi);
        let pt = G_PT.read().unwrap();
        let primes = &pt.primes;
        let mut acc = self.m.r1().clone();
        let mut cb = c.clone();
        let mut steps: Vec<(u32, u64)> = Vec::new();
        // the ladder calls stage1(B1, W) with lo equal to the previous hi: a cursor hit
        let mut i = if lo == self.s1_cursor_lo { self.s1_cursor } else { pt.lower(lo) };
        while i < primes.len() {
            let l = primes[i];
            if l as u64 > hi {
                break;
            }
            let mut big_l = l as u64;
            while big_l <= hi / l as u64 {
                big_l *= l as u64;
            }
            *c = self.m.pow_u64(c, big_l);
            steps.push((l, big_l));
            acc = self.m.mul(&acc, &self.m.sub(c, self.m.r1()));
            if steps.len() >= 64 {
                if self.m.gcd_gt1(&acc) {
                    if let Some(f) = self.replay(&cb, &steps) {
                        return Some(f);
                    }
                }
                acc = self.m.r1().clone();
                cb = c.clone();
                steps.clear();
            }
            i += 1;
        }
        self.s1_cursor = i;
        self.s1_cursor_lo = hi;
        if !steps.is_empty() && self.m.gcd_gt1(&acc) {
            if let Some(f) = self.replay(&cb, &steps) {
                return Some(f);
            }
        }
        None
    }

    // ------------------------------------------- stage 2a: prime continuation, range-split
    fn stage2_primes(&mut self, c: &M::V, lo: u64, hi: u64) -> Option<M::V> {
        pt_build(hi);
        let pt = G_PT.read().unwrap();
        let p = &pt.primes;
        let (i0, i1) = (pt.lower(lo), pt.lower(hi));
        if i0 >= i1 {
            return None;
        }
        // gp[d/2] = c^d for even gaps d; built once per base
        if self.gp.len() != MAXGAP / 2 + 1 || self.gp_for.as_ref() != Some(c) {
            let m = &self.m;
            let c2 = m.mul(c, c);
            let mut gp = vec![m.r1().clone(); MAXGAP / 2 + 1];
            for k in 1..=MAXGAP / 2 {
                gp[k] = m.mul(&gp[k - 1], &c2);
            }
            self.gp = gp;
            self.gp_for = Some(c.clone());
        }
        let t_n = self.threads;
        let span = (i1 - i0 + t_n - 1) / t_n;
        let m = &self.m;
        let gp = &self.gp;
        // Every chunk enters with one exponentiation and then costs one multiplication per
        // prime: no dependency crosses a chunk boundary.
        let hits: Vec<Option<(M::V, u64)>> = (0..t_n)
            .into_par_iter()
            .map(|t| {
                let a = i0 + t * span;
                let b = min(i1, a + span);
                if a >= b {
                    return None;
                }
                let mut cur = m.pow_u64(c, p[a] as u64);
                let mut prev = p[a] as u64;
                let mut acc = m.mul(m.r1(), &m.sub(&cur, m.r1()));
                for i in a + 1..b {
                    let d = p[i] as u64 - prev;
                    cur = if d <= MAXGAP as u64 && d & 1 == 0 {
                        m.mul(&cur, &gp[(d >> 1) as usize])
                    } else {
                        m.pow_u64(c, p[i] as u64)
                    };
                    prev = p[i] as u64;
                    acc = m.mul(&acc, &m.sub(&cur, m.r1()));
                }
                if m.gcd_gt1(&acc) {
                    // rescan this chunk one prime at a time
                    for i in a..b {
                        let z = m.pow_u64(c, p[i] as u64);
                        let g = m.gcd_n(&m.sub(&z, m.r1()));
                        if m.is_proper(&g) {
                            return Some((g, p[i] as u64));
                        }
                    }
                }
                None
            })
            .collect();
        for h in hits {
            if let Some((g, e)) = h {
                self.s.e = e;
                return Some(g);
            }
        }
        None
    }

    // ------------------------------------- stage 2b: F_W by q-binomials, parallel blocked scan
    fn build_f(&self, c: &M::V, w: u64) -> BuildF<M::V> {
        let m = &self.m;
        let n1 = (w + 1) as usize;
        let t_n = self.threads;
        let span = (n1 + t_n - 1) / t_n;
        let zero = m.zero();

        // cp[k] = c^k, one powmod per chunk
        let mut cp = vec![zero.clone(); n1];
        cp.par_chunks_mut(span).enumerate().for_each(|(t, chunk)| {
            let mut z = m.pow_u64(c, (t * span) as u64);
            for x in chunk.iter_mut() {
                *x = z.clone();
                z = m.mul(&z, c);
            }
        });

        // iv[k] = (c^k - 1)^{-1}, by one batched inversion per chunk
        let mut iv = vec![zero.clone(); n1];
        let bad: Vec<bool> = iv
            .par_chunks_mut(span)
            .enumerate()
            .map(|(t, chunk)| {
                let base = t * span;
                let a = max(1, base);
                let b = base + chunk.len();
                if a >= b {
                    return false;
                }
                let mut run = m.r1().clone();
                for k in a..b {
                    chunk[k - base] = run.clone();
                    run = m.mul(&run, &m.sub(&cp[k], m.r1()));
                }
                let mut inv = match m.minv(&run) {
                    Some(v) => v,
                    None => return true,
                };
                for k in (a..b).rev() {
                    let den = m.sub(&cp[k], m.r1());
                    let tmp = m.mul(&chunk[k - base], &inv); // held prefix(<k); now den^{-1}
                    chunk[k - base] = tmp;
                    inv = m.mul(&inv, &den);
                }
                false
            })
            .collect();
        for (t, &bd) in bad.iter().enumerate() {
            if bd {
                // some c^k - 1 is not invertible
                let a = max(1, t * span);
                let b = min(n1, (t + 1) * span);
                for k in a..b {
                    let g = m.gcd_n(&m.sub(&cp[k], m.r1()));
                    if m.is_proper(&g) {
                        return BuildF::Factor(g, k as u64, "sieve: c^k - 1 shares a factor");
                    }
                }
                return BuildF::Failed;
            }
        }

        // q[k] = [W,k]_c = prod_{i<=k} (c^{W-i+1} - 1) * iv[i], a prefix product -> blocked scan
        let mut q = vec![zero.clone(); n1];
        q.par_chunks_mut(span).enumerate().for_each(|(t, chunk)| {
            let base = t * span;
            let mut run = m.r1().clone();
            for (i, x) in chunk.iter_mut().enumerate() {
                let k = base + i;
                if k > 0 {
                    run = m.mul(&run, &m.mul(&m.sub(&cp[w as usize - k + 1], m.r1()), &iv[k]));
                }
                *x = run.clone();
            }
        });
        drop(iv);
        let mut off = vec![m.r1().clone(); t_n + 1]; // serial pass over the chunk totals
        for t in 0..t_n {
            let a = t * span;
            let b = min(n1, a + span);
            off[t + 1] = if a < b { m.mul(&off[t], &q[b - 1]) } else { off[t].clone() };
        }
        let mut f = vec![zero; n1];
        f.par_chunks_mut(span).enumerate().for_each(|(t, chunk)| {
            let base = t * span;
            let mut chi = m.pow_u64(c, tri(base as u64)); // c^{C(k)}, one powmod per chunk
            for (i, x) in chunk.iter_mut().enumerate() {
                let k = base + i;
                if i > 0 {
                    chi = m.mul(&chi, &cp[k - 1]);
                }
                let v = m.mul(&chi, &m.mul(&off[t], &q[k]));
                *x = m.from(&if (w as usize - k) & 1 == 1 { m.sub(&m.zero(), &v) } else { v });
            }
        });
        BuildF::Ok(f)
    }

    fn open_row(&self, c: &M::V, w: u64, j: u64) -> Option<(M::V, u64)> {
        let m = &self.m;
        const BL: u64 = 128;
        let e0 = if j == 0 { 1 } else { j * w };
        let mut z0 = m.pow_u64(c, e0);
        let mut base = 0;
        while base < w {
            let lim = min(BL, w - base);
            let mut z = z0.clone();
            let mut prod = m.r1().clone();
            for _ in 0..lim {
                prod = m.mul(&prod, &m.sub(&z, m.r1()));
                z = m.mul(&z, c);
            }
            if m.gcd_gt1(&prod) {
                let mut wv = z0.clone();
                for i in 0..lim {
                    let g = m.gcd_n(&m.sub(&wv, m.r1()));
                    if m.is_proper(&g) {
                        return Some((g, e0 + base + i));
                    }
                    wv = m.mul(&wv, c);
                }
            }
            z0 = z;
            base += BL;
        }
        None
    }

    fn stage2_blocks(&mut self, c: &M::V, w: u64) -> Option<M::V> {
        let f = match self.build_f(c, w) {
            BuildF::Factor(g, e, how) => {
                self.s.w = w;
                self.s.e = e;
                self.s.how = how;
                return Some(g);
            }
            BuildF::Failed => return None,
            BuildF::Ok(f) => f,
        };
        let t_n = self.threads;
        let n1 = (w + 1) as usize;
        let n2 = 2 * w as usize;
        let wu = w as usize;

        let (t, tinv) = {
            let m = &self.m;
            let t = m.pow_u64(c, w);
            let g = m.gcd_n(&m.from(&t));
            if m.is_proper(&g) {
                self.s.w = w;
                self.s.how = "block (t not invertible)";
                return Some(g);
            }
            let tinv = m.minv(&t)?;
            (t, tinv)
        };

        let m = &self.m;
        // Every chirp entry is x^{C(k)}, so a chunk starting at a enters with one
        // exponentiation x^{C(a)} and then steps: the prefix chain breaks.
        let mut lp = f; // F only feeds Lp: convert in place, then reverse
        {
            let span = (n1 + t_n - 1) / t_n;
            lp.par_chunks_mut(span).enumerate().for_each(|(th, chunk)| {
                let a = (th * span) as u64;
                let mut acc = m.pow_u64(&tinv, tri(a));
                let mut tk = m.pow_u64(&tinv, a);
                for x in chunk.iter_mut() {
                    *x = m.from(&m.mul(&m.to(x), &acc));
                    acc = m.mul(&acc, &tk);
                    tk = m.mul(&tk, &tinv);
                }
            });
            lp.reverse(); // Lp[n1-1-i] = F'[i]
        }
        let mut pp = vec![m.zero(); n2];
        {
            let span = (n2 + t_n - 1) / t_n;
            pp.par_chunks_mut(span).enumerate().for_each(|(th, chunk)| {
                let a = (th * span) as u64;
                let mut acc = m.pow_u64(&t, tri(a));
                let mut tk = m.pow_u64(&t, a);
                for x in chunk.iter_mut() {
                    *x = m.from(&acc);
                    acc = m.mul(&acc, &tk);
                    tk = m.mul(&tk, &t);
                }
            });
        }
        let mut cv: Vec<M::V> = Vec::new();
        self.r.conv(&lp, &pp, n2, &mut cv); // cyclic length 2W: rows W..2W-1 are exact
        self.s.butterflies = self.r.butterflies;
        drop(lp);
        drop(pp);

        let m = &self.m;
        let mut wj = vec![m.zero(); wu];
        {
            let span = (wu + t_n - 1) / t_n;
            wj.par_chunks_mut(span).enumerate().for_each(|(th, chunk)| {
                let a = (th * span) as u64;
                let mut acc = m.pow_u64(&tinv, tri(a));
                let mut tk = m.pow_u64(&tinv, a);
                for (i, x) in chunk.iter_mut().enumerate() {
                    *x = m.mul(&m.to(&cv[wu + th * span + i]), &acc);
                    acc = m.mul(&acc, &tk);
                    tk = m.mul(&tk, &tinv);
                }
            });
        }
        drop(cv);
        wj[0] = m.r1().clone(); // F_W(1) = 0; e = 1..W already tested in build_f

        const BL: usize = 256;
        let nb = (wu + BL - 1) / BL;
        // blocked products, then one gcd per block
        let flags: Vec<bool> = (0..nb)
            .into_par_iter()
            .map(|bi| {
                let a = bi * BL;
                let b = min(wu, a + BL);
                let mut prod = m.r1().clone();
                for j in a..b {
                    prod = m.mul(&prod, &wj[j]);
                }
                m.gcd_gt1(&prod)
            })
            .collect();
        for bi in 0..nb {
            if !flags[bi] {
                continue;
            }
            let a = bi * BL;
            let b = min(wu, a + BL);
            for j in a..b {
                if m.gcd_gt1(&wj[j]) {
                    if let Some((g, e)) = self.open_row(c, w, j as u64) {
                        self.s.w = w;
                        self.s.e = e;
                        self.s.how = "block";
                        return Some(g);
                    }
                }
            }
        }
        let z = m.pow_u64(c, w * w); // the endpoint e = W^2 sits in no row
        let ge = m.gcd_n(&m.sub(&z, m.r1()));
        if m.is_proper(&ge) {
            self.s.w = w;
            self.s.e = w * w;
            self.s.how = "block (endpoint)";
            return Some(ge);
        }
        None
    }

    // ------------------------------------------------------------------- one base, no budget
    /// N odd, a already reduced mod N, gcd(a, N) = 1.
    fn run(&mut self, nin: &Big, a: &Big) -> Option<M::V> {
        self.m.init(nin);
        self.n = self.m.from_big(nin);
        self.r.init(nin);
        let nbig = nin;

        let am = self.m.to(&self.m.from_big(a));
        let b = self.m.pow_big(&am, &(nbig - 1u32));
        if b == *self.m.r1() {
            // Theorem 6.2
            let d = nbig - 1u32;
            let v = ctz_big(&d);
            let mut y = self.m.pow_big(&am, &(&d >> v as usize));
            let mut i = 0;
            while i < 200 && y != *self.m.r1() && y != *self.m.mone() {
                let y2 = self.m.mul(&y, &y);
                if y2 == *self.m.r1() {
                    let f = self.m.gcd_n(&self.m.sub(&y, self.m.r1()));
                    if self.m.is_proper(&f) {
                        self.s.how = "squaring chain";
                        return Some(f);
                    }
                    break;
                }
                y = y2;
                i += 1;
            }
            self.s.how = "b = 1, chain gave a trivial root";
            return None;
        }

        {
            // the local return at e = 1 (this is what splits prime powers, for free)
            let g1 = self.m.gcd_n(&self.m.sub(&b, self.m.r1()));
            if self.m.is_proper(&g1) {
                self.s.how = "local return at e = 1";
                self.s.e = 1;
                return Some(g1);
            }
        }

        let mut c = b;
        let b1s = self.b1_start;
        let f = self.stage1(&mut c, 0, b1s);
        self.s.b1 = b1s;
        if let Some(f) = f {
            self.s.how = "sieve prime";
            return Some(f);
        }

        let mut reach = b1s;
        while reach < self.prime_switch {
            let nr = min(reach * 4, self.prime_switch);
            if let Some(f) = self.stage2_primes(&c, reach, nr) {
                self.s.how = "prime continuation";
                return Some(f);
            }
            reach = nr;
        }

        let mut b1 = b1s;
        let mut w: u64 = 1;
        while w * w <= reach {
            w <<= 1;
        }
        loop {
            // Say what the next width costs before asking the allocator for it.  Check every
            // ceiling before printing, and name whichever actually binds.
            {
                let sp = need_primes_for(bitlen(nbig), (2 * w) as usize);
                let need = width_bytes(w, sp, self.threads, M::COEFF_BYTES);
                let mem_blocks = self.max_bytes > 0.0 && need > self.max_bytes;
                let len_blocks = 2 * w > (1u64 << NTT_MAXK);
                let crt_blocks = sp > MAXCRT;
                if mem_blocks || len_blocks || crt_blocks {
                    let mut want_k = 1;
                    while (1u64 << want_k) < 2 * w {
                        want_k += 1;
                    }
                    println!(
                        "   stopping at width {} (reached {}, local orders e <= 2^{}).",
                        w,
                        w >> 1,
                        if (w >> 1) > 0 { 2 * (w >> 1).trailing_zeros() } else { 0 }
                    );
                    if crt_blocks {
                        println!(
                            "   a modulus of {} bits needs {} CRT primes here; MAXCRT is {}.\n   \
                             raise MAXCRT and rebuild.",
                            bitlen(nbig),
                            sp,
                            MAXCRT
                        );
                    } else if len_blocks && mem_blocks {
                        println!(
                            "   both limits block: needs about {:.1} GiB (limit {:.1} GiB) AND\n   \
                             NTT_MAXK >= {} (is {}).  --maxmem alone will not help; the\n   \
                             transform length is compiled in, so it needs a rebuild too.",
                            need / 1073741824.0,
                            self.max_bytes / 1073741824.0,
                            want_k,
                            NTT_MAXK
                        );
                    } else if len_blocks {
                        println!(
                            "   transform length is the limit: needs NTT_MAXK >= {} (is {}).\n   \
                             --maxmem will not help -- raise NTT_MAXK and rebuild.",
                            want_k, NTT_MAXK
                        );
                    } else {
                        let lean = width_bytes(w, sp, 1, M::COEFF_BYTES);
                        println!(
                            "   memory is the limit: needs about {:.1} GiB (limit {:.1} GiB).",
                            need / 1073741824.0,
                            self.max_bytes / 1073741824.0
                        );
                        if need - lean > 0.05 * need {
                            println!(
                                "   {} threads cost {:.1} GiB of that; --threads 1 would need {:.1} GiB.",
                                self.threads,
                                (need - lean) / 1073741824.0,
                                lean / 1073741824.0
                            );
                        }
                        println!("   raise the ceiling with --maxmem <GiB>, or --maxmem 0 for none.");
                    }
                    self.s.how = if crt_blocks {
                        "CRT primes exhausted"
                    } else if len_blocks {
                        "transform length 2^NTT_MAXK reached"
                    } else {
                        "out of memory for the next width"
                    };
                    self.s.stopped = true;
                    self.s.w = w >> 1;
                    return None;
                }
            }
            if b1 < w {
                let f = self.stage1(&mut c, b1, w);
                b1 = w;
                self.s.b1 = w;
                if let Some(f) = f {
                    self.s.how = "sieve prime";
                    return Some(f);
                }
            }
            if let Some(f) = self.stage2_blocks(&c, w) {
                return Some(f);
            }
            w <<= 1;
        }
    }
}

/// One base, one modulus type.  Takes and returns Big so the driver never sees the choice.
fn run_one<M: Modulus>(n: &Big, a: &Big, pa: &Params) -> (Option<Big>, CollideStats) {
    let mut s = CollideStats::default();
    if n.is_even() {
        s.how = "N even";
        return (Some(Big::from(2u32)), s);
    }
    let a = a % n;
    let g = a.gcd(n);
    if g > Big::one() && g < *n {
        s.how = "gcd(a,N)";
        return (Some(g), s);
    }
    let mut col = Collider::<M>::new(pa);
    let f = col.run(n, &a).map(|v| col.m.to_big(&v));
    (f, col.s)
}

/// Retry with a fresh base only when the base itself was the problem.
fn collide_with<M: Modulus>(n: &Big, pa: &Params, seed: u64) -> (Option<Big>, CollideStats) {
    let mut rng = Rng(seed);
    let mut last = CollideStats::default();
    let two = Big::from(2u32);
    for k in 0..32 {
        let a = if k == 0 { two.clone() } else { rand_big(&mut rng, &two, &(n - 1u32)) };
        let (f, mut s) = run_one::<M>(n, &a, pa);
        s.bases_tried = k + 1;
        last = s;
        if let Some(f) = f {
            if f > Big::one() && f < *n {
                return (Some(f), last);
            }
        }
        if last.stopped {
            return (None, last);
        }
    }
    (None, last)
}

/// Three tiers, narrowest that fits: <=126 bits Mont128, <=254 bits Mont256, else Barrett Big.
fn collide_factor(n: &Big, pa: &Params, seed: u64) -> (Option<Big>, CollideStats) {
    let b = bitlen(n);
    if b <= 126 {
        collide_with::<ModU128>(n, pa, seed)
    } else if b <= 254 {
        collide_with::<ModFix256>(n, pa, seed)
    } else {
        collide_with::<ModBig>(n, pa, seed)
    }
}

// =========================================================================================
// 4. Driver
// =========================================================================================

fn rprime(r: &mut Rng, lo: &Big, hi: &Big) -> Big {
    loop {
        let mut x = rand_big(r, lo, hi);
        if x.is_even() {
            x += 1u32;
        }
        if is_prime_big(&x) {
            return x;
        }
    }
}

fn parsebig(s: &str) -> Big {
    s.parse::<Big>().expect("not a non-negative integer")
}

fn detect_mem_budget() -> f64 {
    let mut avail = 0.0;
    if let Ok(txt) = std::fs::read_to_string("/proc/meminfo") {
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                if let Some(kb) = rest.split_whitespace().next().and_then(|v| v.parse::<f64>().ok()) {
                    avail = kb * 1024.0;
                    break;
                }
            }
        }
    }
    if avail <= 0.0 {
        avail = 4.0 * 1073741824.0; // last resort
    }
    avail * 0.9 // leave the OS and page cache some room
}

fn selftest(pa: &Params) -> i32 {
    let mut bad = 0;
    println!("=== the notes' worked examples ===");
    let cases: [(&str, u64); 12] = [
        ("899", 2), ("143", 2), ("407", 2), ("35", 2), ("21", 8), ("209", 2),
        ("247", 6), ("91", 2), ("299", 2), ("105", 2),
        ("10201", 2), ("9998200081", 2), // prime powers
    ];
    let small = Params { b1: 4, psw: 16, ..*pa };
    for (ns, a) in cases {
        let n = parsebig(ns);
        let (f128, s128) = run_one::<ModU128>(&n, &Big::from(a), &small);
        let (fb, sb) = run_one::<ModBig>(&n, &Big::from(a), &small);
        let (ff, sf) = run_one::<ModFix256>(&n, &Big::from(a), &small);
        let f = f128.clone().unwrap_or_else(Big::zero);
        let ok = f > Big::one() && f < n && (&n % &f).is_zero();
        let agree = f128 == fb && s128.how == sb.how && f128 == ff && s128.how == sf.how;
        println!(
            "  N={:<12} a={:<2} -> {:<12} via {:<34} {}{}",
            ns, a, f.to_string(), s128.how,
            if ok { "ok" } else { "FAIL" },
            if agree { "" } else { "  <-- u128/Fix256/Big PATHS DISAGREE" }
        );
        bad += (!ok) as i32 + (!agree) as i32;
    }

    println!("=== the twenty-digit examples of sections 10.4 and 18.1 ===");
    let bigs: [(&str, &str, &str, u64); 2] = [
        ("20834298009187501987", "3341738863", "6234567949", 8840579),
        ("14257268712687665051", "3168281927", "4500000013", 1584140963),
    ];
    for (ns, ps, qs, u) in bigs {
        let (n, p, q) = (parsebig(ns), parsebig(ps), parsebig(qs));
        let pq = &p * &q == n && is_prime_big(&p) && is_prime_big(&q);
        let bp = Big::from(2u32).modpow(&(&n - 1u32), &n) % &p; // b = 2^(N-1) reduced mod p
        let z = bp.clone();
        let mut acc = z.clone();
        let mut ord = 1u64;
        while !acc.is_one() && ord <= 2 * u {
            acc = (&acc * &z) % &p;
            ord += 1;
        }
        let ok = pq && ord == u;
        println!(
            "  {} = {} * {} : {}, ord_p(b) = {} (notes: {}) {}",
            ns, ps, qs, if pq { "both prime" } else { "NOT A SEMIPRIME" }, ord, u,
            if ok { "ok" } else { "MISMATCH" }
        );
        bad += (!ok) as i32;
    }

    println!("=== every factor returned really divides N ===");
    {
        let mut rng = Rng(20261213);
        let (lo, hi) = (Big::from(10_000_000u32), Big::from(100_000_000u32));
        for i in 0..6 {
            let p = rprime(&mut rng, &lo, &hi);
            let q = rprime(&mut rng, &lo, &hi);
            let n = &p * &q;
            let (f, st) = collide_factor(&n, &Params { b1: 4096, psw: 1 << 18, ..*pa }, 5 + i);
            let f = f.unwrap_or_else(Big::zero);
            let ok = f > Big::one() && f < n && (&n % &f).is_zero();
            println!("  {:<20} -> {:<12} {:<28} {}", n.to_string(), f.to_string(), st.how,
                     if ok { "ok" } else { "FAIL" });
            bad += (!ok) as i32;
        }
    }
    println!("\nself test: {} problem(s)", bad);
    bad
}

fn real_main() -> i32 {
    let args: Vec<String> = std::env::args().collect();
    let mut pa = Params {
        threads: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
        b1: 4096,
        psw: 1 << 18,
        max_bytes: detect_mem_budget(),
    };
    let (mut bench, mut count, mut selftest_flag) = (0usize, 8usize, false);
    let mut nstr: Option<String> = None;
    let mut i = 1;
    let val = |i: usize| args.get(i + 1).cloned().unwrap_or_default();
    while i < args.len() {
        match args[i].as_str() {
            "--threads" if i + 1 < args.len() => { pa.threads = val(i).parse().unwrap_or(1); i += 1; }
            "--selftest" => selftest_flag = true,
            "--bench" if i + 1 < args.len() => { bench = val(i).parse().unwrap_or(0); i += 1; }
            "--count" if i + 1 < args.len() => { count = val(i).parse().unwrap_or(8); i += 1; }
            "--maxmem" if i + 1 < args.len() => { pa.max_bytes = val(i).parse::<f64>().unwrap_or(0.0) * 1073741824.0; i += 1; } // 0 = no ceiling
            "--b1" if i + 1 < args.len() => { pa.b1 = val(i).parse().unwrap_or(4096); i += 1; }
            "--switch" if i + 1 < args.len() => { pa.psw = val(i).parse().unwrap_or(1 << 18); i += 1; }
            s => nstr = Some(s.to_string()),
        }
        i += 1;
    }
    pa.threads = max(1, pa.threads);

    let pool = rayon::ThreadPoolBuilder::new().num_threads(pa.threads).build().unwrap();
    pool.install(|| {
        ntt_primes();
        pt_build(max(pa.psw, 1 << 16));

        if selftest_flag {
            return if selftest(&pa) != 0 { 1 } else { 0 };
        }

        if bench > 0 {
            let mut rng = Rng(20261213u64 ^ 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(bench as u64));
            let l = Big::from_f64(10f64.powf((bench as f64 - 1.0) / 2.0)).unwrap();
            let h = Big::from_f64(10f64.powf(bench as f64).sqrt()).unwrap();
            let mut ts: Vec<f64> = Vec::new();
            let mut ok = 0;
            for i in 0..count {
                let p = rprime(&mut rng, &l, &h);
                let mut q;
                loop {
                    q = rprime(&mut rng, &l, &h);
                    if q != p { break; }
                }
                let n = &p * &q;
                let t0 = Instant::now();
                let (f, st) = collide_factor(&n, &pa, 99 + i as u64);
                let dt = t0.elapsed().as_secs_f64() * 1e3;
                if let Some(f) = &f {
                    ok += (*f > Big::one() && *f < n && (&n % f).is_zero()) as usize;
                }
                ts.push(dt);
                println!("  {:2}  N={:<40} {:10.2} ms  W={:<9} {}", i, n, dt, st.w, st.how);
            }
            ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let sum: f64 = ts.iter().sum();
            println!(
                "\n{} digits, n={}, {} thread(s): median {:.2} ms, mean {:.2} ms, ok {}/{}",
                bench, count, pa.threads, ts[ts.len() / 2], sum / count as f64, ok, count
            );
            return 0;
        }

        let nstr = match nstr {
            Some(s) => s,
            None => {
                println!(
                    "usage: collide <N> [--threads k] [--maxmem GiB] [--b1 B] [--switch S]\n       \
                     collide --selftest [--threads k]\n       \
                     collide --bench <digits> [--count n] [--threads k]\n\n  \
                     --maxmem defaults to this machine's available memory ({:.1} GiB right now);\n           \
                     --maxmem 0 removes the ceiling entirely.\n  \
                     --threads multiplies the transform scratch: each working thread holds two\n           \
                     buffers of 2W words, so more threads is less reachable width.",
                    pa.max_bytes / 1073741824.0
                );
                return 1;
            }
        };
        let n = parsebig(&nstr);
        let t0 = Instant::now();
        let (f, st) = collide_factor(&n, &pa, 1);
        let dt = t0.elapsed().as_secs_f64() * 1e3;
        match f {
            Some(f) if f > Big::one() && f < n => println!(
                "{} = {} * {}\n   via {}{}{}, {} base(s), {} thread(s), {:.2} ms",
                n, f, &n / &f, st.how,
                if st.w > 0 { ", width " } else { "" },
                if st.w > 0 { st.w.to_string() } else { String::new() },
                st.bases_tried, pa.threads, dt
            ),
            _ => println!(
                "{}: no factor. {} ({})\n   {:.2} ms", n, st.how,
                if is_prime_big(&n) { "it is prime" } else { "it is COMPOSITE" }, dt
            ),
        }
        0
    })
}

fn main() {
    std::process::exit(real_main());
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Force the block stage (tiny B1 and switch) on every modulus tier, several threads.
    #[test]
    fn tiers_agree_on_block_stage() {
        for threads in [1usize, 3] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            pool.install(|| {
                let pa = Params { threads, b1: 4, psw: 16, max_bytes: 0.0 };
                let mut rng = Rng(7);
                let (lo, hi) = (Big::from(1_000_000u32), Big::from(30_000_000u32));
                for _ in 0..12 {
                    let p = rprime(&mut rng, &lo, &hi);
                    let q = rprime(&mut rng, &lo, &hi);
                    if p == q { continue; }
                    let n = &p * &q;
                    let a = Big::from(2u32);
                    let (f1, s1) = run_one::<ModU128>(&n, &a, &pa);
                    let (f2, s2) = run_one::<ModFix256>(&n, &a, &pa);
                    let (f3, s3) = run_one::<ModBig>(&n, &a, &pa);
                    assert_eq!(f1, f2, "u128 vs fix256 on {}", n);
                    assert_eq!(f1, f3, "u128 vs big on {}", n);
                    assert_eq!((s1.how, s1.e), (s2.how, s2.e));
                    assert_eq!((s1.how, s1.e), (s3.how, s3.e));
                    let f = f1.expect("a factor");
                    assert!((&n % &f).is_zero() && f > Big::one() && f < n);
                }
            });
        }
    }
}