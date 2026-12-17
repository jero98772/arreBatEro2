// collide.cpp -- Factorization by collision: the sieve-for-local-orders algorithm of
// Arango Sohm & Velez, in one self-contained C++17 file.
//
// Build:  g++ -O3 -march=native -funroll-loops -fopenmp -std=c++17 -o collide collide.cpp
//         (Apple clang: -mcpu=native, and libomp for -fopenmp)
// Run:    ./collide 20834298009187501987
//         ./collide --selftest
//         ./collide --bench 28 --count 10 --threads 2
//
// No external dependencies: the 128-bit Montgomery arithmetic, the number-theoretic transform
// and the CRT reconstruction are all in this file.  Needs __int128, so GCC or Clang on a
// 64-bit host; MSVC will not build it.
//
// This is the collision algorithm alone.  No Pollard rho anywhere in this file, no width
// budget, no fallback: the ladder of widths runs until a factor falls out.  The only stop is
// the machine -- transform length 2^NTT_MAXK and memory.
//
// Contents, in order:
//   1. 128-bit Montgomery arithmetic, binary gcd, Miller-Rabin
//   2. NTT primes, radix-2 transforms, multi-prime convolution over Z/NZ with Garner
//   3. the algorithm: prime-power sieve, prime continuation, polynomial block search
//   4. driver: self-test on the notes' examples, single factorisation, benchmark
//
// Deviations from the notes, all of them speedups, commented where they occur:
//   * powersmooth stage 1: l^floor(log_l B) instead of l^floor(log_l N)
//   * F_W from the q-binomial theorem in O(W) multiplications, not log W convolutions
//   * cyclic convolution of length 2W where the linear product would need 4W
//   * blocked row opening, batched gcds with exact replay
//   * stage-1 bound kept equal to the stage-2 width, which makes the success threshold the
//     paper's lambda = min(theta(u), theta(v))
//
// Parallel: the CRT primes, the Garner reconstruction, the prime continuation, the q-binomial
// scans, the Bluestein chirps and the row scan all run under OpenMP.  Stage 1 is a strict
// dependency chain and stays serial; it is about 1% of the runtime.

#include <boost/multiprecision/cpp_int.hpp>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unistd.h>
#include <random>
#include <string>
#include <utility>
#include <vector>
#include <malloc.h>

using boost::multiprecision::cpp_int;
using boost::multiprecision::powm;
using boost::multiprecision::gcd;
using boost::multiprecision::msb;
using boost::multiprecision::lsb;
using boost::multiprecision::bit_test;

#ifdef _OPENMP
#include <omp.h>
#else
static inline int omp_get_max_threads() { return 1; }
static inline int omp_get_thread_num()  { return 0; }
static inline void omp_set_num_threads(int) {}
#endif


// =========================================================================================
// 1. 128-bit Montgomery arithmetic
// =========================================================================================

// The integers are arbitrary precision now, so N is no longer capped at 2^127.  The polynomial
// layer below still runs on machine words: only the coefficients are big.
typedef cpp_int          Big;
// Fixed-width, no allocator: stored inline, so a vector of these is one flat block with no
// per-element heap node.  That is what makes the >126-bit widths fit in memory.
//
// Fix 7 (see the notes): this used to be one hand-written 256-bit tier (U256/U576/ModFix256).
// UFix<BITS> is that same idea as a template, so ModFixN<BITS> below can be instantiated at
// whatever container width a given N needs instead of only ever using 256 bits of inline
// storage for, say, a 130-bit N -- CoeffBytes<ModFixN<BITS>> is BITS/8 bytes, exactly, with no
// heap node and none of the per-coefficient pessimism ModBig has to assume.
// et_off: every operation evaluates immediately to a concrete UFix<BITS> instead of a lazy
// expression-template proxy.  The vgcd/vctz/vbitlen/modinv_plain overloads below are templated
// on BITS and deduced from their arguments' exact type; an undeduced expression proxy would
// silently fall through to the Big overload instead (a real conversion, not a type error) --
// et_off is what keeps "a % N" and friends exactly UFix<BITS>, so deduction lands correctly.
template <unsigned BITS>
using UFix = boost::multiprecision::number<
    boost::multiprecision::cpp_int_backend<BITS, BITS,
        boost::multiprecision::unsigned_magnitude, boost::multiprecision::unchecked, void>,
    boost::multiprecision::et_off>;
typedef unsigned long long u64;
typedef unsigned int       u32;
typedef unsigned __int128  u128;   // the NTT layer is 64-bit: its products need 128 bits, not bignums

static inline int bitlen(const Big &x) { return x.is_zero() ? 0 : (int)msb(x) + 1; }
static inline int ctzbig(const Big &x) { return x.is_zero() ? 0 : (int)lsb(x); }

static inline Big big_gcd(const Big &a, const Big &b) { return gcd(a, b); }

// ---------------------------------------------------------------- the modulus layer
//
// Section 3 is written once against an abstract modulus type and instantiated twice:
//
//   ModU128  128-bit Montgomery, for N < 2^126.  No division anywhere in the inner loop,
//            no heap, no bignum temporaries -- a modular multiply is eight mulx and a few
//            adds.  Every N the benchmarks reach (20-28 digits is 67-93 bits) lands here.
//   ModBig   arbitrary precision, so N stays uncapped.  Barrett reduction replaces the
//            hardware division that (a * b) % n used to pay on every single multiply.
//
// Both expose the same names, and section 3 already calls to()/from() at every boundary
// between "plain residue" and "internal form" -- see the `plain * mont = plain` identity
// that the Garner reconstruction in PolyRing::conv relies on.  That was true when to() and
// from() were identities and it is still true now that one of them is a real conversion.

// ---- value-type helpers, so one body of code serves both value types
static inline int  vbitlen(const Big &x) { return bitlen(x); }
static inline int  vctz   (const Big &x) { return ctzbig(x); }
static inline Big  vgcd   (const Big &a, const Big &b) { return gcd(a, b); }
static inline Big  vtobig (const Big &x) { return x; }

// Templated on the backend directly, NOT on UFix<BITS>'s own BITS parameter: UFix is an alias
// template, and deducing a function template's parameter through an alias template is not
// something C++ supports in general (it fails silently into the next overload rather than
// erroring where you'd notice -- see the notes on fix 7 for how this one surfaced).  Deducing
// Backend/ET from boost's own number<Backend,ET> works directly, and covers every UFix<BITS>
// the same way, with no per-tier overload needed.
template <class Backend, boost::multiprecision::expression_template_option ET>
static inline int vbitlen(const boost::multiprecision::number<Backend, ET> &x) {
    return x.is_zero() ? 0 : (int)msb(x) + 1;
}
template <class Backend, boost::multiprecision::expression_template_option ET>
static inline int vctz(const boost::multiprecision::number<Backend, ET> &x) {
    return x.is_zero() ? 0 : (int)lsb(x);
}
template <class Backend, boost::multiprecision::expression_template_option ET>
static inline boost::multiprecision::number<Backend, ET> vgcd(
    const boost::multiprecision::number<Backend, ET> &a,
    const boost::multiprecision::number<Backend, ET> &b) { return gcd(a, b); }
template <class Backend, boost::multiprecision::expression_template_option ET>
static inline Big vtobig(const boost::multiprecision::number<Backend, ET> &x) { return Big(x); }

static inline int vbitlen(u128 x) {
    u64 hi = (u64)(x >> 64);
    if (hi) return 128 - __builtin_clzll(hi);
    u64 lo = (u64)x;
    return lo ? 64 - __builtin_clzll(lo) : 0;
}
static inline int vctz(u128 x) {
    u64 lo = (u64)x;
    if (lo) return __builtin_ctzll(lo);
    u64 hi = (u64)(x >> 64);
    return hi ? 64 + __builtin_ctzll(hi) : 0;
}
static inline u128 vgcd(u128 a, u128 b) {              // binary gcd, no division
    if (!a) return b;
    if (!b) return a;
    int sh = vctz(a | b);
    a >>= vctz(a);
    do { b >>= vctz(b); if (a > b) { u128 t = a; a = b; b = t; } b -= a; } while (b);
    return a << sh;
}
static inline Big  vtobig(u128 x) { return (Big((u64)(x >> 64)) << 64) | Big((u64)x); }
// Generic default: works for Big itself (a trivial copy) and for every UFix<BITS> (via boost's
// converting constructor from cpp_int) alike, so adding a new ModFixN<BITS> tier needs no new
// overload here.  Only u128 -- not a boost type, no such constructor -- needs its own.
template <class V> static inline V vfrombig(const Big &x) { return V(x); }
static inline u128 big_to_u128(const Big &x) {
    return ((u128)(u64)Big(x >> 64) << 64) | (u64)Big(x & (Big)~0ull);
}
template <> inline u128 vfrombig<u128>(const Big &x) { return big_to_u128(x); }

// Extended Euclid on a plain (non-internal-form) residue.  Returns false when x is not a
// unit mod n, which is the signal the algorithm wants: a non-unit exposes a factor.
static bool modinv_plain(const Big &x, const Big &n, Big &out) {
    Big r0 = x % n, r1 = n, s0 = 1, s1 = 0;
    while (r1 != 0) {
        Big q = r0 / r1;
        Big t = r0 - q * r1; r0 = r1; r1 = t;
        t = s0 - q * s1; s0 = s1; s1 = t;
    }
    if (r0 != 1) return false;
    if (s0 < 0) s0 += n;
    out = s0 % n;
    return true;
}
template <class Backend, boost::multiprecision::expression_template_option ET>
static bool modinv_plain(const boost::multiprecision::number<Backend, ET> &x,
                          const boost::multiprecision::number<Backend, ET> &n,
                          boost::multiprecision::number<Backend, ET> &out) {
    Big o;
    if (!modinv_plain(Big(x), Big(n), o)) return false;
    out = boost::multiprecision::number<Backend, ET>(o);
    return true;
}
static bool modinv_plain(u128 x, u128 n, u128 &out) {
    typedef __int128 s128;
    // The Bezout coefficients obey |s_i| <= n/2 and the products q*s_i stay <= n, so signed
    // 128-bit is wide enough for every n this type accepts (n < 2^126).
    u128 r0 = x % n, r1 = n;
    s128 s0 = 1, s1 = 0;
    while (r1 != 0) {
        u128 q = r0 / r1;
        u128 t = r0 - q * r1; r0 = r1; r1 = t;
        s128 ts = s0 - (s128)q * s1; s0 = s1; s1 = ts;
    }
    if (r0 != 1) return false;
    if (s0 < 0) s0 += (s128)n;
    out = (u128)s0 % n;
    return true;
}

// ---- arbitrary precision, Barrett reduced.  to()/from() are identities: no internal form.
struct ModBig {
    typedef Big V;
    Big n, r1, mone, mu;
    int k = 0;
    void init(const Big &N) {
        n = N; r1 = 1; mone = N - 1;
        k = bitlen(N);
        mu = (Big(1) << (2 * k)) / N;                  // floor(2^2k / n), once per N
    }
    // Barrett: two multiplications and two shifts in place of one hardware division.
    // Valid for x < n^2, which is exactly the range a product of two residues occupies.
    inline Big reduce(const Big &x) const {
        Big q = ((x >> (k - 1)) * mu) >> (k + 1);
        Big r = x - q * n;
        while (r >= n) r -= n;                          // at most two passes
        return r;
    }
    inline Big mul(const Big &a, const Big &b) const { return reduce(a * b); }
    inline Big add(const Big &a, const Big &b) const { Big t = a + b; if (t >= n) t -= n; return t; }
    inline Big sub(const Big &a, const Big &b) const { return a >= b ? Big(a - b) : Big(a + n - b); }
    inline Big to(const Big &x) const { return x % n; }
    inline Big from(const Big &x) const { return x; }
    Big pow(const Big &a, const Big &e) const { return powm(a, e, n); }
};

// ---- 127..254 bits: Barrett over a fixed-width, inline-stored integer.  Same reduction as
// ModBig (two multiplications in place of a division) but with no heap node per coefficient,
// which is what the width ladder actually runs out of.  to()/from() are identities.
// How many bytes one coefficient of each modulus type really occupies in a std::vector.
// ModBig is an unbounded cpp_int: 32 bytes inline plus a heap node once N exceeds the inline
// limb capacity, and with several threads glibc's per-arena fragmentation on top -- hence the
// deliberately pessimistic figure.  A guard that under-estimates is worse than no guard.
template <class MOD> struct CoeffBytes;

// BITS..254-bit tier generalised to any inline width: Barrett over a UFix<BITS>, same reduction
// as ModBig (two multiplications in place of a division) but with no heap node per coefficient.
// Used for bitlen(N) up to BITS-2 (see collide_factor): the -2 headroom is what the "while (r
// >= n2) r -= n2" double-subtract margin and the add()/sub() carry need.  The double-width
// accumulator is 2*BITS+64 bits -- the same 64 bits of slack over 2*BITS that the original
// 256/576 pair used, now written once instead of copy-pasted per tier.
template <unsigned BITS>
struct ModFixN {
    typedef UFix<BITS> V;
    static const unsigned W2BITS = 2 * BITS + 64;
    typedef UFix<W2BITS> W2;
    V n, r1, mone;
    W2 mu, n2;
    int k = 0;
    void init(const V &N) {
        n = N; r1 = 1; mone = N - 1;
        k = (int)msb(N) + 1;
        n2 = W2(N);
        mu = (W2(1) << (2 * k)) / n2;                // floor(2^2k / n), once per N
    }
    inline V mul(const V &a, const V &b) const {
        W2 x = W2(a) * W2(b);                        // 2k <= 2*(BITS-2), well inside W2BITS
        W2 q = ((x >> (k - 1)) * mu) >> (k + 1);
        W2 r = x - q * n2;
        while (r >= n2) r -= n2;                      // at most two passes
        return V(r);
    }
    inline V add(const V &a, const V &b) const { V t = a + b; if (t >= n) t -= n; return t; }
    inline V sub(const V &a, const V &b) const { return a >= b ? V(a - b) : V(a + n - b); }
    inline V to(const V &x) const { return x % n; }
    inline V from(const V &x) const { return x; }
    V pow(const V &a, const V &e) const { return powm(a, e, n); }
};

template <unsigned BITS> struct CoeffBytes<ModFixN<BITS>> { static constexpr double value = BITS / 8.0; };

// ---- 128-bit Montgomery.  r1 is the internal form of 1, mone that of -1.
struct u256 { u128 lo, hi; };
static inline u256 mul_wide(u128 a, u128 b) {          // 128 x 128 -> 256, four mulx
    u64 a0 = (u64)a, a1 = (u64)(a >> 64), b0 = (u64)b, b1 = (u64)(b >> 64);
    u128 p00 = (u128)a0 * b0, p01 = (u128)a0 * b1, p10 = (u128)a1 * b0, p11 = (u128)a1 * b1;
    u128 mid = (p00 >> 64) + (u64)p01 + (u64)p10;      // < 3 * 2^64, cannot overflow
    u256 r;
    r.lo = (mid << 64) | (u64)p00;
    r.hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
    return r;
}
struct ModU128 {
    typedef u128 V;
    u128 n, ninv, r1, r2, mone;
    void init(u128 N) {
        assert(N & 1);
        assert(vbitlen(N) <= 126);                      // add/sub and the redc bound need this
        n = N;
        u128 inv = N;                                   // an odd N inverts itself mod 2^3
        for (int i = 0; i < 7; i++) inv *= 2 - N * inv; // Newton: 3 -> 6 -> ... -> 192 bits
        ninv = ~inv + 1;                                // -N^{-1} mod 2^128
        r1 = (~(u128)0) % N + 1;                        // 2^128 mod N, without a 256-bit mod
        if (r1 == N) r1 = 0;
        r2 = r1;                                        // 2^256 mod N, by 128 doublings
        for (int i = 0; i < 128; i++) { r2 <<= 1; if (r2 >= N) r2 -= N; }
        mone = N - r1;
    }
    inline u128 redc(const u256 &t) const {
        u128 m = t.lo * ninv;
        u256 mn = mul_wide(m, n);
        u128 lo = t.lo + mn.lo;
        u128 hi = t.hi + mn.hi + (lo < t.lo ? 1 : 0);   // the low 128 bits are zero by construction
        return hi >= n ? hi - n : hi;
    }
    inline u128 mul(u128 a, u128 b) const { return redc(mul_wide(a, b)); }
    inline u128 add(u128 a, u128 b) const { u128 t = a + b; return t >= n ? t - n : t; }
    inline u128 sub(u128 a, u128 b) const { return a >= b ? a - b : a + n - b; }
    inline u128 to(u128 x) const { return mul(x % n, r2); }
    inline u128 from(u128 x) const { u256 t; t.lo = x; t.hi = 0; return redc(t); }
    u128 pow(u128 a, u128 e) const {
        u128 r = r1;
        while (e) { if (e & 1) r = mul(r, a); a = mul(a, a); e >>= 1; }
        return r;
    }
};
template <> struct CoeffBytes<ModU128> { static constexpr double value = sizeof(u128); };
template <> struct CoeffBytes<ModBig>  { static constexpr double value = 80.0; };

static constexpr u64 MR_SMALL[12] = {2,3,5,7,11,13,17,19,23,29,31,37};
static constexpr u64 MR_BASES[13] = {2,3,5,7,11,13,17,19,23,29,31,37,41};

static bool is_prime_big(const Big &n) {
    if (n < 2) return false;
    for (u64 p : MR_SMALL) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    Big d = n - 1;
    int s = ctzbig(d);
    d >>= s;
    Big mone = n - 1;
    for (u64 a : MR_BASES) {
        Big x = powm(Big(a), d, n);
        if (x == 1 || x == mone) continue;
        bool comp = true;
        for (int i = 1; i < s; i++) { x = (x * x) % n; if (x == mone) { comp = false; break; } }
        if (comp) return false;
    }
    return true;                       // deterministic below 3.3e24, strong-probable-prime above
}

static Big rand_big(std::mt19937_64 &rng, const Big &lo, const Big &hi) {
    int bits = bitlen(hi) + 8;
    Big x = 0;
    for (int i = 0; i < (bits + 63) / 64; i++) { x <<= 64; x += rng(); }
    return lo + x % (hi - lo);
}

// ---------------------------------------------------------------- Montgomery mod p < 2^63 (NTT primes)
struct Mont64 {
    u64 n, ninv, r1, r2;
    void init(u64 N) {
        n = N;
        u64 inv = 1;
        for (int i = 0; i < 6; i++) inv *= 2 - N * inv;
        ninv = ~inv + 1;
        r1 = (u64)(((u128)1 << 64) % N);
        r2 = (u64)(((u128)r1 << 64) % N);
        // add()/sub() below test the sign of a+b-n by bit 63, which is only valid while
        // a+b < 2^63.  Every caller uses an NTT prime < 2^62 (see make_ntt_primes), but
        // nothing in this struct enforced it.
        assert(N < ((u64)1 << 62));
    }
    inline u64 redc(u128 t) const {
        u64 m = (u64)t * ninv;
        u64 x = (u64)((t + (u128)m * n) >> 64);
        return x >= n ? x - n : x;
    }
    inline u64 mul(u64 a, u64 b) const { return redc((u128)a * b); }
    // branchless: the compiler turns these into cmov / sbb chains
    inline u64 add(u64 a, u64 b) const { u64 t = a + b - n; return t + (n & -(u64)(t >> 63)); }
    inline u64 sub(u64 a, u64 b) const { u64 t = a - b;     return t + (n & -(u64)(t >> 63)); }
    inline u64 to(u64 x) const { return mul(x % n, r2); }
    inline u64 from(u64 x) const { return redc((u128)x); }
    u64 pow(u64 a, u64 e) const {
        u64 r = r1;
        while (e) { if (e & 1) r = mul(r, a); a = mul(a, a); e >>= 1; }
        return r;
    }
};

static bool is_prime64(u64 n) {
    if (n < 2) return false;
    for (u64 p : MR_SMALL) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    Mont64 M; M.init(n);
    u64 d = n - 1; int s = __builtin_ctzll(d); d >>= s;
    u64 mone = n - M.r1;
    for (u64 a : MR_SMALL) {
        u64 x = M.pow(M.to(a), d);
        if (x == M.r1 || x == mone) continue;
        bool comp = true;
        for (int i = 1; i < s; i++) { x = M.mul(x, x); if (x == mone) { comp = false; break; } }
        if (comp) return false;
    }
    return true;
}

// ---------------------------------------------------------------- misc
static inline Big parsebig(const char *s) { return Big(std::string(s)); }
static inline std::string bigstr(const Big &v) { return v.str(); }
// =========================================================================================
// 2. Number-theoretic transform and convolution over Z/NZ
// =========================================================================================

static const int NTT_MAXK = 30;   // transform length up to 2^30.  A u64 buffer of 2^30 is
                                  // already 8 GiB, so on any real machine memory binds long
                                  // before this does -- which is the point: the machine is the
                                  // limit, not a number compiled in.  The CRT prime search still
                                  // finds all MAXCRT primes here (p = k*2^30+1 < 2^62 leaves a
                                  // 2^32 range of k; measured ~160 candidates to find 6).
static const int MAXCRT   = 6;    // CRT primes, and the size of Garner's per-coefficient
                                  // scratch buffer -- the two must agree, see conv()

struct NttPrime {
    u64 p;
    Mont64 M;
    u64 r64m;                           // 2^64 mod p, Montgomery form
    u64 rt[NTT_MAXK + 1], irt[NTT_MAXK + 1];   // rt[i] has order 2^i
    u64 rate2[NTT_MAXK], irate2[NTT_MAXK];

    // p in (2^61, 2^62)  =>  x/p < 8 for every x < 2^64
    inline u64 red64(u64 x) const {
        const u64 p4 = p << 2, p2 = p << 1;
        if (x >= p4) x -= p4;
        if (x >= p2) x -= p2;
        if (x >= p)  x -= p;
        return x;
    }
    inline u64 redbig(const Big &x) const {            // an arbitrary-precision coefficient mod p
        return (u64)(x % p);
    }
    inline u64 redbig(u128 x) const { return (u64)(x % p); }
    template <class Backend, boost::multiprecision::expression_template_option ET>
    inline u64 redbig(const boost::multiprecision::number<Backend, ET> &x) const {
        return (u64)(x % boost::multiprecision::number<Backend, ET>(p));
    }
    void setup(u64 top_root) {
        rt[NTT_MAXK]  = top_root;
        irt[NTT_MAXK] = M.pow(top_root, ((u64)1 << NTT_MAXK) - 1);
        for (int i = NTT_MAXK - 1; i >= 0; i--) {
            rt[i]  = M.mul(rt[i + 1],  rt[i + 1]);
            irt[i] = M.mul(irt[i + 1], irt[i + 1]);
        }
        u64 prod = M.r1, iprod = M.r1;
        for (int i = 0; i <= NTT_MAXK - 2; i++) {
            rate2[i]  = M.mul(rt[i + 2],  prod);
            irate2[i] = M.mul(irt[i + 2], iprod);
            prod  = M.mul(prod,  irt[i + 2]);
            iprod = M.mul(iprod, rt[i + 2]);
        }
        r64m = M.r2;                    // r1 = 2^64 mod p, so to(r1) = r2
    }
};

static std::vector<NttPrime> make_ntt_primes(int s) {
    std::vector<NttPrime> v;
    const u64 step = 1ull << NTT_MAXK;
    u64 k = (1ull << (62 - NTT_MAXK)) - 1;       // p < 2^62 so that 4p fits in u64
    std::mt19937_64 rng(0x5EED);
    while ((int)v.size() < s && k > 2) {
        u64 p = k * step + 1; k--;
        if (!is_prime64(p)) continue;
        NttPrime np; np.p = p; np.M.init(p);
        u64 e = (p - 1) >> NTT_MAXK, g = 0;
        for (int t = 0; t < 400; t++) {
            u64 c = np.M.pow(np.M.to(2 + (rng() % (p - 4))), e);
            if (np.M.pow(c, 1ull << (NTT_MAXK - 1)) != np.M.r1) { g = c; break; }
        }
        if (!g) continue;
        np.setup(g);
        v.push_back(np);
    }
    return v;
}

// ACL-style radix-2: forward leaves bit-reversed order, inverse consumes it.
//
// Fix 1 (see the notes): this no longer assumes its caller is the one source of parallelism.
// conv() used to run the s CRT primes concurrently, one std::vector<u64> fa/fb pair per
// thread, which is what made the scratch scale with --threads.  Now conv() runs the primes
// one at a time and the parallelism lives here instead, inside each transform:
//   * early stages have few blocks (nblocks = 2^len) and a lot of butterflies per block, so
//     the inner butterfly loop is what's split across threads;
//   * once nblocks reaches the thread count, the per-block "rot" twiddle -- which the serial
//     version built incrementally, one block at a time -- is precomputed into a small shared
//     table first (cheap: O(nblocks), against an O(n) stage) and the block loop itself is then
//     split across threads, each one reading its own precomputed twiddle instead of carrying
//     the running recurrence across a boundary no thread owns alone.
// rotbuf is owned by the caller (PolyRing) and reused across every stage and every prime, so
// its size never exceeds n/2 words regardless of how many primes or threads are in play.
static void ntt_forward(const NttPrime &P, u64 *a, size_t n, std::vector<u64> &rotbuf) {
    const Mont64 &M = P.M;
    int h = __builtin_ctzll(n);
    int T = std::max(1, omp_get_max_threads());
    for (int len = 0; len < h; len++) {
        size_t pp = (size_t)1 << (h - len - 1);
        size_t nblocks = (size_t)1 << len;
        if (nblocks < (size_t)T) {
            u64 rot = M.r1;
            for (size_t s = 0; s < nblocks; s++) {
                size_t off = s << (h - len);
                u64 *__restrict x = a + off, *__restrict y = a + off + pp;
                #pragma omp parallel for schedule(static)
                for (size_t i = 0; i < pp; i++) {
                    u64 l = x[i], r = M.mul(y[i], rot);
                    x[i] = M.add(l, r);
                    y[i] = M.sub(l, r);
                }
                if (s + 1 != nblocks) rot = M.mul(rot, P.rate2[__builtin_ctzll(~s)]);
            }
        } else {
            if (rotbuf.size() < nblocks) rotbuf.resize(nblocks);
            {
                u64 rot = M.r1;
                for (size_t s = 0; s < nblocks; s++) {
                    rotbuf[s] = rot;
                    if (s + 1 != nblocks) rot = M.mul(rot, P.rate2[__builtin_ctzll(~s)]);
                }
            }
            #pragma omp parallel for schedule(static)
            for (size_t s = 0; s < nblocks; s++) {
                size_t off = s << (h - len);
                u64 *__restrict x = a + off, *__restrict y = a + off + pp;
                u64 rot = rotbuf[s];
                size_t i = 0;
                for (; i + 4 <= pp; i += 4) {
                    u64 l0 = x[i],   r0 = M.mul(y[i],   rot);
                    u64 l1 = x[i+1], r1 = M.mul(y[i+1], rot);
                    u64 l2 = x[i+2], r2 = M.mul(y[i+2], rot);
                    u64 l3 = x[i+3], r3 = M.mul(y[i+3], rot);
                    x[i]   = M.add(l0, r0); y[i]   = M.sub(l0, r0);
                    x[i+1] = M.add(l1, r1); y[i+1] = M.sub(l1, r1);
                    x[i+2] = M.add(l2, r2); y[i+2] = M.sub(l2, r2);
                    x[i+3] = M.add(l3, r3); y[i+3] = M.sub(l3, r3);
                }
                for (; i < pp; i++) {
                    u64 l = x[i], r = M.mul(y[i], rot);
                    x[i] = M.add(l, r);
                    y[i] = M.sub(l, r);
                }
            }
        }
    }
}
static void ntt_inverse(const NttPrime &P, u64 *a, size_t n, std::vector<u64> &rotbuf) {
    const Mont64 &M = P.M;
    int h = __builtin_ctzll(n);
    int T = std::max(1, omp_get_max_threads());
    for (int len = h; len >= 1; len--) {
        size_t pp = (size_t)1 << (h - len);
        size_t nblocks = (size_t)1 << (len - 1);
        if (nblocks < (size_t)T) {
            u64 irot = M.r1;
            for (size_t s = 0; s < nblocks; s++) {
                size_t off = s << (h - len + 1);
                u64 *__restrict x = a + off, *__restrict y = a + off + pp;
                #pragma omp parallel for schedule(static)
                for (size_t i = 0; i < pp; i++) {
                    u64 l = x[i], r = y[i];
                    x[i] = M.add(l, r);
                    y[i] = M.mul(M.sub(l, r), irot);
                }
                if (s + 1 != nblocks) irot = M.mul(irot, P.irate2[__builtin_ctzll(~s)]);
            }
        } else {
            if (rotbuf.size() < nblocks) rotbuf.resize(nblocks);
            {
                u64 irot = M.r1;
                for (size_t s = 0; s < nblocks; s++) {
                    rotbuf[s] = irot;
                    if (s + 1 != nblocks) irot = M.mul(irot, P.irate2[__builtin_ctzll(~s)]);
                }
            }
            #pragma omp parallel for schedule(static)
            for (size_t s = 0; s < nblocks; s++) {
                size_t off = s << (h - len + 1);
                u64 *__restrict x = a + off, *__restrict y = a + off + pp;
                u64 irot = rotbuf[s];
                size_t i = 0;
                for (; i + 4 <= pp; i += 4) {
                    u64 l0 = x[i],   r0 = y[i];
                    u64 l1 = x[i+1], r1 = y[i+1];
                    u64 l2 = x[i+2], r2 = y[i+2];
                    u64 l3 = x[i+3], r3 = y[i+3];
                    x[i]   = M.add(l0, r0); y[i]   = M.mul(M.sub(l0, r0), irot);
                    x[i+1] = M.add(l1, r1); y[i+1] = M.mul(M.sub(l1, r1), irot);
                    x[i+2] = M.add(l2, r2); y[i+2] = M.mul(M.sub(l2, r2), irot);
                    x[i+3] = M.add(l3, r3); y[i+3] = M.mul(M.sub(l3, r3), irot);
                }
                for (; i < pp; i++) {
                    u64 l = x[i], r = y[i];
                    x[i] = M.add(l, r);
                    y[i] = M.mul(M.sub(l, r), irot);
                }
            }
        }
    }
    u64 ninv = M.pow(M.to(P.red64(n)), P.p - 2);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++) a[i] = M.mul(a[i], ninv);
}

// The NTT primes are found once per process (prime search + Miller-Rabin is not free).
static std::vector<NttPrime> &ntt_primes() {
    static std::vector<NttPrime> v = make_ntt_primes(MAXCRT);
    return v;
}

// Garner's pairwise inverses p_j^{-1} mod p_i.  These depend only on the CRT primes, so they
// are built once for the process instead of once per convolution, which is where s(s-1)/2
// modular exponentiations used to live.  Row stride is MAXCRT, not the per-call s.
static const u64 *garner_inv() {
    static std::vector<u64> tbl = [] {
        std::vector<NttPrime> &pr = ntt_primes();
        std::vector<u64> v((size_t)MAXCRT * MAXCRT, 0);
        for (int i = 0; i < (int)pr.size() && i < MAXCRT; i++)
            for (int j = 0; j < i; j++) {
                const Mont64 &Mi = pr[i].M;
                v[(size_t)i * MAXCRT + j] = Mi.pow(Mi.mul(pr[i].red64(pr[j].p), Mi.r2), pr[i].p - 2);
            }
        return v;
    }();
    return tbl.data();
}

// What one ladder step at width W really costs, in bytes.
//
// This has been rewritten once already (see the comment this replaces, in the version before
// fixes 1-6): that version undercounted by 1.7x single-threaded and 2.5x at --threads 16.
// Fixes 1-6 change the shape of the cost enough that the model needs rewriting again, which is
// the point of point 10 in the notes ("update the model in the same commit or the guard goes
// back to being decorative"):
//   * fix 1 means the transform scratch no longer scales with --threads at all: the CRT primes
//     run one at a time, so there is exactly one b-side buffer (fb) regardless of thread count,
//     plus a twiddle table (rotbuf) bounded by n/2;
//   * fix 2 means the a-side transform runs directly in its slot of res, so there is no
//     separate fa buffer to count;
//   * fixes 3+4 mean Lp and Pp are never materialised and cv is W words, not 2W -- what is live
//     at once is build_F's cp+F (2W) and, during conv, F+cv (2W again, since F now has to
//     survive through conv instead of being freed before it) -- so the coefficient-side peak is
//     2W, not 5W, not quite the 1W a first look at fixes 3+4 in isolation suggests (that 1W
//     undercounts the transient overlap between F and cv right at the end of conv);
//   * fix 5 doesn't change the peak by itself (cp+F was already the 2W counted above) but is
//     what makes that 2W correct instead of 4W.
static inline int bitlen_u64(u64 x) { return x ? 64 - __builtin_clzll(x) : 0; }

// How many CRT primes a convolution of `terms` terms over a modulus of `nbits` bits needs.
// Single source of truth: PolyRing::need_primes clamps this to the primes actually available,
// and the width guard uses it to size the residue planes.
static int need_primes_for(int nbits, size_t terms) {
    int need = 2 * nbits + bitlen_u64((u64)terms + 1) + 1;
    int k = (need + 60) / 61;
    return k > 0 ? k : 1;
}

static double width_bytes(int nbits, u64 W, int sprimes, int threads, double coeff_bytes) {
    (void)nbits; (void)threads;        // threads no longer changes this at all -- see above
    const double n = 2.0 * (double)W;                       // cyclic transform length
    double transform = (double)sprimes * n * 8.0            // CRT residue planes (res; doubles
                                                              // as the a-side transform buffer)
                      + n * 8.0                              // the lone b-side buffer (fb)
                      + (double)W * 8.0;                      // twiddle table (rotbuf), worst case
    double coeff = 2.0 * (double)W * coeff_bytes;            // build_F's cp+F; conv's F+cv
    return transform + coeff + 0.15 * coeff;                 // + measured allocator slack
}

// C(a) = a(a-1)/2, the chirp exponent.  Spelled out so a = 0 does not lean on 0 * (0 - 1)
// wrapping in unsigned arithmetic.  a <= 2^24 + 1 here, so the result fits a u64.
static inline u64 tri(u64 a) { return a ? a * (a - 1) / 2 : 0; }

// Fix 3 (see the notes): stage2_blocks used to fill Lp[0..W] and Pp[0..2W) once, as plain
// std::vector<V> arrays, and conv() reduced each element mod every CRT prime by reading that
// array s times.  Both Lp[k] = F[k']*tinv^{C(k')} and Pp[k] = t^{C(k)} are closed-form
// recurrences in k, so instead of ever materialising them, a ChirpGen computes one element at
// a time and writes its reduction mod a given CRT prime straight into the transform buffer --
// conv() calls fill() once per prime, so the recurrence itself is walked once per prime (s
// times total, s <= MAXCRT = 6) rather than the backing array ever existing.  That is strictly
// more arithmetic than before (closed-form pow()s instead of one array read), but every pow()
// here is O(1) worth of amortised work against an O(len) transform, so it is noise next to the
// memory it removes.
//   reversed = false : element k (0 <= k < len) is base^C(k), written to buf[k]            (Pp)
//   reversed = true  : element k is F[k] * base^C(k), written to buf[len - 1 - k]          (Lp)
//     (buf[len .. n) is left as conv() already zeroed it; Lp has only W+1 < n = 2W entries)
template <class MOD>
struct ChirpGen {
    typedef typename MOD::V V;
    const MOD *M;
    V base;
    size_t len;
    bool reversed;
    const std::vector<V> *F;     // only read when reversed

    void fill(const NttPrime &P, u64 *buf, size_t /*n*/, int threads) const {
        size_t L = len;
        if (!L) return;
        int T = std::max(1, threads);
        u64 span = ((u64)L + (u64)T - 1) / (u64)T;
        #pragma omp parallel for schedule(static)
        for (int th = 0; th < T; th++) {
            u64 a = (u64)th * span, b = std::min<u64>(L, a + span);
            if (a >= b) continue;
            V acc = M->pow(base, (V)tri(a)), tk = M->pow(base, (V)a);
            for (u64 k = a; k < b; k++) {
                V plain = reversed ? M->from(M->mul(M->to((*F)[k]), acc)) : M->from(acc);
                u64 dstidx = reversed ? (u64)(L - 1 - k) : k;
                buf[dstidx] = P.M.mul(P.redbig(plain), P.M.r2);
                acc = M->mul(acc, tk); tk = M->mul(tk, base);
            }
        }
    }
};

// Polynomial arithmetic over Z/NZ.  Coefficients are plain residues in [0,N).
//
// Fixes 1, 2, 4 (see the notes), applied together in conv():
//   * the CRT primes are processed one at a time instead of concurrently (fix 1), so the
//     transform scratch is one pair of buffers, period -- parallelism now lives inside
//     ntt_forward/ntt_inverse, which scale with the machine instead of with s;
//   * every call is cyclic (the linear-convolution path had no caller: it was PolyRing::mul,
//     which nothing in this file calls any more -- deleted, and conv() asserts cyc != 0), and
//     a cyclic convolution's plane width equals the transform length, so the a-side transform
//     is done directly in its slot of res instead of a separate fa buffer that gets copied in
//     afterward (fix 2);
//   * the Garner reconstruction only ever needs to look at the W rows that stage2_blocks reads,
//     so conv() takes [out_lo, out_hi) and only reconstructs that range (fix 4).
template <class MOD> struct PolyRing {
    typedef typename MOD::V V;
    MOD M;
    std::vector<NttPrime> &pr = ntt_primes();
    long long butterflies = 0;
    std::vector<V> pmod;                               // p_i mod N, internal form; depends only on N
    std::vector<u64> res;                              // s planes of rl words: plane t IS prime t's
                                                        // a-side transform buffer (fix 2)
    std::vector<u64> fb;                               // the lone b-side scratch buffer, reused
                                                        // across every prime in turn (fix 1)
    std::vector<u64> rotbuf;                           // shared twiddle scratch (see ntt_forward)
    int threads = 1;

    void init(const V &N, int maxprimes = MAXCRT) {
        M.init(N);
        pmod.resize(pr.size());
        for (size_t i = 0; i < pr.size(); i++) pmod[i] = M.to((V)pr[i].p % M.n);
    }

    int need_primes(size_t terms) const {
        int k = need_primes_for(vbitlen(M.n), terms);
        if (k > (int)pr.size()) k = (int)pr.size();
        return k > 0 ? k : 1;
    }

    // Cyclic convolution of length cyc.  ga/gb generate the two operands (see ChirpGen); only
    // rows [out_lo, out_hi) of the result are reconstructed, into c[0 .. out_hi-out_lo).
    void conv(const ChirpGen<MOD> &ga, const ChirpGen<MOD> &gb, size_t cyc,
              size_t out_lo, size_t out_hi, std::vector<V> &c) {
        assert(cyc != 0);
        size_t n = cyc, rl = cyc;
        int s = need_primes(std::min(n, std::min(ga.len, gb.len)));
        assert(s <= MAXCRT);                            // t[MAXCRT] in the Garner loop below
        // Fix 6: swap-with-empty before growing, so the old (garbage) contents are freed before
        // the new, larger block is requested instead of both being live at once -- the ladder
        // doubles W every step, so without this the peak transiently includes the previous,
        // half-sized allocation too, right at the moment memory is tightest.
        size_t want = (size_t)s * rl;
        if (res.size() < want) { std::vector<u64>().swap(res); res.resize(want); }
        if (fb.size() < n) { std::vector<u64>().swap(fb); fb.resize(n); }
        long long bf = 0;
        for (int t = 0; t < s; t++) {
            NttPrime &P = pr[t];
            u64 *dst = res.data() + (size_t)t * rl;     // this prime's a-side transform buffer
            std::fill(dst, dst + n, 0);
            ga.fill(P, dst, n, threads);
            std::fill(fb.begin(), fb.begin() + n, 0);
            gb.fill(P, fb.data(), n, threads);
            ntt_forward(P, dst, n, rotbuf);
            ntt_forward(P, fb.data(), n, rotbuf);
            for (size_t i = 0; i < n; i++) dst[i] = P.M.mul(dst[i], fb[i]);
            ntt_inverse(P, dst, n, rotbuf);
            for (size_t i = 0; i < n; i++) dst[i] = P.M.from(dst[i]);
            bf += 3LL * (long long)n * __builtin_ctzll(n) / 2;
        }
        butterflies += bf;
        // Garner.  invm depends only on the CRT primes, which are fixed for the process, so
        // it is a table lookup rather than s(s-1)/2 modular exponentiations per convolution.
        const u64 *invm = garner_inv();
        const std::vector<V> &pm = pmod;                // depends only on N: built in init()
        size_t outlen = out_hi - out_lo;
        c.assign(outlen, 0);
        #pragma omp parallel for schedule(static)
        for (size_t idx = out_lo; idx < out_hi; idx++) {
            u64 t[MAXCRT];
            for (int i = 0; i < s; i++) {
                const Mont64 &Mi = pr[i].M;
                u64 cur = res[(size_t)i * rl + idx];
                for (int j = 0; j < i; j++) {
                    cur = Mi.sub(cur, pr[i].red64(t[j]));
                    cur = Mi.mul(cur, invm[(size_t)i * MAXCRT + j]); // plain * mont = plain
                }
                t[i] = cur;
            }
            V acc = 0;
            for (int i = s - 1; i >= 0; i--) {
                acc = M.mul(acc, pm[i]);                            // plain * mont = plain
                V ti = t[i]; if (ti >= M.n) ti %= M.n;
                acc = M.add(acc, ti);
            }
            c[idx - out_lo] = acc;
        }
    }
};
// =========================================================================================
// 3. The algorithm
// =========================================================================================

struct CollideStats {
    const char *how = "none";
    u64 W = 0, B1 = 0;
    Big e = 0;                      // exponent of the local return that split N
    long long butterflies = 0;
    int bases_tried = 0;
};

// ------------------------------------------------------------------ prime table (shared, grown once)
// Grown once and shared.  Three things changed here, all of them the same shape of fix:
// stop recomputing what is already known.
//   * build() extends the table by sieving only (cap, limit] against the primes it already
//     holds, instead of throwing the whole table away and starting from 2.
//   * the sieve is odds-only over a byte array.  std::vector<bool> packs bits, which sounds
//     like a win until you notice the inner loop pays a shift and a mask per composite.
//   * lower() answers "where does p > x start" in O(log n), and the width ladder -- which
//     walks consecutive ranges -- gets an O(1) answer from a cursor instead.
struct PrimeTable {
    std::vector<u32> primes;
    u64 cap = 1;                        // every prime <= cap is in `primes`
    // Fix 8 (see the notes): build() used to sieve the whole (cap, limit] range as one byte
    // array -- at limit = 2^28 that is a 134 MB transient on top of the table it keeps, and it
    // re-trial-divided every odd candidate up to sqrt(hi) from scratch on every call just to
    // find its own base primes.  Sieving fixed 32 KB blocks against the base primes up to
    // sqrt(limit) instead bounds the transient at 32 KB regardless of limit, and gets its base
    // primes from this same table (built up to sqrt(limit) first, recursively -- the recursion
    // bottoms out in O(log log limit) steps since each level's bound is a square root of the
    // last).  stage2_primes still needs random access into the kept `primes` vector (it binary-
    // searches ranges), so the table itself still has to be retained; only the transient sieve
    // buffer shrinks.
    static const u64 BLOCK = 1 << 15;             // 32 Ki odd-indexed slots per segment
    // Below this, sieving (cap, limit] as one plain segment is already cheap and simple, and
    // it sidesteps bootstrapping base primes from a table that may not reach sqrt(limit) yet.
    static const u64 SMALL = 1 << 16;
    void build(u64 limit) {
        if (limit <= cap) return;
        if (primes.empty()) primes.push_back(2);
        u64 hi = limit;
        if (hi < SMALL) {                                      // small range: one plain segment
            u64 lo = cap + 1;
            if (!(lo & 1)) lo++;
            if (hi >= lo) {
                size_t cnt = (size_t)((hi - lo) / 2) + 1;
                std::vector<unsigned char> comp(cnt, 0);
                for (u64 q = 3; q * q <= hi; q += 2) {
                    bool pr = true;
                    for (u64 d = 3; d * d <= q; d += 2) if (q % d == 0) { pr = false; break; }
                    if (!pr) continue;
                    u64 start = q * q;
                    if (start < lo) {
                        start = ((lo + q - 1) / q) * q;
                        if (!(start & 1)) start += q;
                    }
                    for (u64 j = start; j <= hi; j += 2 * q) comp[(size_t)((j - lo) / 2)] = 1;
                }
                for (size_t i = 0; i < cnt; i++)
                    if (!comp[i]) primes.push_back((u32)(lo + 2 * (u64)i));
            }
            cap = limit;
            return;
        }
        // Large range: sieve fixed 32 KB blocks against base primes up to sqrt(hi), pulled from
        // this same table (built up to sqrt(hi) first if it isn't already there).  sqrt(hi) < hi
        // whenever hi >= SMALL, and the recursive call's own hi is that sqrt -- strictly
        // decreasing, and it lands below SMALL in one step for every hi this program ever
        // reaches, so the recursion is bounded regardless.
        u64 rt = (u64)std::sqrt((double)hi) + 2;
        while (rt > 2 && rt * rt > hi) rt--;
        if (rt > cap) build(rt);
        u64 lo = cap + 1;                                      // recomputed AFTER the recursive
        if (!(lo & 1)) lo++;                                   // build(), whose own cap update
        if (hi < lo) { cap = limit; return; }                  // this must see
        size_t nbase = (size_t)(std::upper_bound(primes.begin(), primes.end(),
                                 (u32)std::min<u64>(rt, 0xFFFFFFFFull)) - primes.begin());
        for (u64 blo = lo; blo <= hi; blo += 2 * BLOCK) {
            u64 bhi = std::min(hi, blo + 2 * BLOCK - 2);
            size_t cnt = (size_t)((bhi - blo) / 2) + 1;        // blo, blo+2, ... <= bhi
            std::vector<unsigned char> comp(cnt, 0);
            for (size_t pi = 1; pi < nbase; pi++) {            // primes[0] = 2 needs no marking
                u64 q = primes[pi];
                if (q * q > bhi) break;
                u64 start = q * q;
                if (start < blo) {
                    start = ((blo + q - 1) / q) * q;
                    if (!(start & 1)) start += q;              // keep it odd
                }
                for (u64 j = start; j <= bhi; j += 2 * q) comp[(size_t)((j - blo) / 2)] = 1;
            }
            for (size_t i = 0; i < cnt; i++)
                if (!comp[i]) primes.push_back((u32)(blo + 2 * (u64)i));
        }
        cap = limit;
    }
    // index of the first prime strictly greater than x -- O(log n) instead of a scan
    size_t lower(u64 x) const {
        return (size_t)(std::upper_bound(primes.begin(), primes.end(), (u32)std::min<u64>(x, 0xFFFFFFFFull))
                        - primes.begin());
    }
};
static PrimeTable G_PT;

template <class MOD> struct Collider {
    typedef typename MOD::V V;
    MOD M;
    V N;
    PolyRing<MOD> R;
    CollideStats S;
    u64 b1_start = 4096, prime_switch = 1u << 18;
    int threads = 1;
    double max_bytes = 4.0 * 1073741824.0;        // --maxmem

    inline V mpow(V a, V e) const { return M.pow(a, e); }

    // xm is in internal form; so is the result.  modinv_plain works on plain residues,
    // hence the from()/to() pair -- both no-ops for ModBig, real conversions for ModU128.
    bool minv(V xm, V &out) const {
        V plain;
        if (!modinv_plain(M.from(xm), N, plain)) return false;
        out = M.to(plain);
        return true;
    }

    // ---------------------------------------------------------- stage 1 (serial by nature)
    // c <- c^{l^floor(log_l hi)} for primes l in (lo,hi].  Each step depends on the previous
    // one, so this is the one part of the algorithm with no parallelism at all.  It is also
    // ~1% of the runtime, so Amdahl never bites.
    V replay(V c0, const std::vector<std::pair<u32,u64>> &steps) {
        V c = c0;
        for (auto &st : steps)
            for (u64 m = st.second; m > 1; m /= st.first) {
                c = mpow(c, (V)st.first);
                V g = vgcd(M.sub(c, M.r1), N);
                if (g > 1 && g < N) return g;
            }
        return 0;
    }
    size_t s1_cursor = 0;                               // where the last stage1 range ended
    u64    s1_cursor_lo = (u64)-1;                      // the hi it ended at
    V stage1(V &c, u64 lo, u64 hi) {
        G_PT.build(hi);
        V acc = M.r1, cb = c;
        std::vector<std::pair<u32,u64>> steps;
        // The ladder calls stage1(B1, W) with lo equal to the previous hi, so the usual case
        // is a cursor hit; anything else binary-searches.  Either way, no scan from 2.
        size_t i = (lo == s1_cursor_lo) ? s1_cursor : G_PT.lower(lo);
        const auto &PT = G_PT.primes;
        for (; i < PT.size(); i++) {
            u32 l = PT[i];
            if (l > hi) break;
            u64 L = l; while (L <= hi / l) L *= l;          // u64, not bignum
            c = mpow(c, (V)L);
            steps.push_back({l, L});
            acc = M.mul(acc, M.sub(c, M.r1));
            if (steps.size() >= 64) {
                if (vgcd(acc, N) > 1) { V f = replay(cb, steps); if (f) return f; }
                acc = M.r1; cb = c; steps.clear();
            }
        }
        s1_cursor = i; s1_cursor_lo = hi;
        if (!steps.empty() && vgcd(acc, N) > 1) { V f = replay(cb, steps); if (f) return f; }
        return 0;
    }

    // ------------------------------------------- stage 2a: prime continuation, range-split
    static const int MAXGAP = 512;
    std::vector<V> gp;                                  // c^d for even gaps, kept across calls
    V gp_for = 0;                                       // the base gp was built for
    V stage2_primes(V c, u64 lo, u64 hi) {
        G_PT.build(hi);
        const auto &P = G_PT.primes;
        size_t i0 = G_PT.lower(lo), i1 = G_PT.lower(hi);    // O(log n), was two linear scans
        if (i0 >= i1) return 0;

        // gp[d/2] = c^d for even gaps d.  Indexed by d/2, so half the entries of the old
        // table (the odd slots were never written), and built once per base rather than
        // once per range -- the reach loop calls this four times for one c.
        if (gp.size() != MAXGAP / 2 + 1 || gp_for != c) {
            gp.assign(MAXGAP / 2 + 1, 0);
            V c2 = M.mul(c, c);
            gp[0] = M.r1;
            for (int k = 1; k <= MAXGAP / 2; k++) gp[k] = M.mul(gp[k - 1], c2);
            gp_for = c;
        }

        int T = threads;
        size_t span = (i1 - i0 + T - 1) / T;
        std::vector<V> hit(T, 0);
        // Every chunk enters with one exponentiation and then costs one multiplication per
        // prime: no dependency crosses a chunk boundary, so this is linear in the thread count.
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < T; t++) {
            size_t a = i0 + (size_t)t * span, b = std::min(i1, a + span);
            if (a >= b) continue;
            V acc = M.r1, cur = mpow(c, (V)P[a]);
            u64 prev = P[a];
            acc = M.mul(acc, M.sub(cur, M.r1));
            for (size_t i = a + 1; i < b; i++) {
                u64 d = P[i] - prev;
                cur = (d <= (u64)MAXGAP && !(d & 1)) ? M.mul(cur, gp[d >> 1]) : mpow(c, (V)P[i]);
                prev = P[i];
                acc = M.mul(acc, M.sub(cur, M.r1));
            }
            if (vgcd(acc, N) > 1) {                       // rescan this chunk one prime at a time
                for (size_t i = a; i < b; i++) {
                    V z = mpow(c, (V)P[i]);
                    V g = vgcd(M.sub(z, M.r1), N);
                    if (g > 1 && g < N) { hit[t] = g; S.e = P[i]; break; }
                }
            }
        }
        for (int t = 0; t < T; t++) if (hit[t]) return hit[t];
        return 0;
    }

    // ------------------------------------- stage 2b: F_W by q-binomials, parallel blocked scan
    //
    // Fix 5 (see the notes): cp, iv, q and F used to be four separate W+1-long arrays live at
    // once.  q[k] is only ever read back at index k (by the final loop below), and iv[k]
    // likewise, so both now share F's buffer instead of having one of their own: F first holds
    // each tile's running numerator product, then (c^k-1)^{-1}, then finally q[k] itself -- the
    // same slot, three things in turn, read-then-overwritten each time so nothing is lost.  The
    // batched inversion (one minv() amortised over many multiplications, instead of one minv()
    // per element) now runs 4096 elements at a time rather than over a whole thread's chunk,
    // which keeps the live working set per thread small and cache-resident ("TILE" below) while
    // still amortising minv() just as well.  cp has to stay a real array: the q loop reads
    // cp[W-k+1] against cp[k], a mirrored access that cp's own sequential fill doesn't support
    // recomputing on the fly.
    static const u64 BF_TILE = 4096;
    V build_F(V c, u64 W, std::vector<V> &F) {
        const u64 n1 = W + 1;
        std::vector<V> cp(n1);
        F.assign(n1, 0);                                    // F doubles as iv, then as q
        int T = threads;
        u64 span = (n1 + T - 1) / T;

        #pragma omp parallel for schedule(static)          // cp[k] = c^k, one powmod per chunk
        for (int t = 0; t < T; t++) {
            u64 a = (u64)t * span, b = std::min(n1, a + span);
            if (a >= b) continue;
            V z = mpow(c, (V)a);
            for (u64 k = a; k < b; k++) { cp[k] = z; z = M.mul(z, c); }
        }

        // q[k] = [W,k]_c = prod_{i<=k} (c^{W-i+1} - 1) * (c^i-1)^{-1}, a prefix product, with
        // the batched inversion of (c^i-1) folded straight into the same pass, one small tile
        // at a time.
        std::vector<V> badfac(T, 0);
        std::vector<u64> badk(T, 0);
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < T; t++) {
            u64 a = (u64)t * span, b = std::min(n1, a + span);
            if (a >= b) continue;
            V run_q = M.r1;
            for (u64 ts = a; ts < b; ts += BF_TILE) {
                u64 te = std::min(b, ts + BF_TILE);
                // c^0 - 1 = 0 is never invertible and was never meant to be inverted: q[0] = 1
                // by definition (the fold pass below sets F[0] directly, guarded by "if (k)",
                // exactly as the original iv/q passes did with std::max<u64>(1, ...)).  Only
                // the very first tile of the very first chunk ever contains k = 0, so excluding
                // it here is the one-line fix that keeps that degenerate term out of the batch.
                u64 is = std::max<u64>(ts, 1);
                if (is < te) {
                    V run = M.r1;
                    for (u64 k = is; k < te; k++) { F[k] = run; run = M.mul(run, M.sub(cp[k], M.r1)); }
                    V inv;
                    if (!minv(run, inv)) {
                        V found = 0; u64 foundk = 0;
                        for (u64 k = is; k < te; k++) {
                            V gg = vgcd(M.sub(cp[k], M.r1), N);
                            if (gg > 1 && gg < N) { found = gg; foundk = k; break; }
                        }
                        badfac[t] = found; badk[t] = foundk;
                        break;
                    }
                    for (u64 k = te; k-- > is; ) {           // recover (c^k-1)^{-1} from the prefix
                        V den = M.sub(cp[k], M.r1);
                        V tmp = M.mul(F[k], inv);
                        F[k] = tmp;
                        inv = M.mul(inv, den);
                    }
                }
                for (u64 k = ts; k < te; k++) {              // fold straight into the q scan
                    if (k) run_q = M.mul(run_q, M.mul(M.sub(cp[W - k + 1], M.r1), F[k]));
                    F[k] = run_q;
                }
            }
        }
        for (int t = 0; t < T; t++) if (badfac[t]) {
            S.e = badk[t]; S.how = "sieve: c^k - 1 shares a factor"; F.clear(); return badfac[t];
        }

        std::vector<V> off(T + 1, M.r1);                 // serial pass over T chunk totals
        for (int t = 0; t < T; t++) {
            u64 a = (u64)t * span, b = std::min(n1, a + span);
            off[t + 1] = (a < b) ? M.mul(off[t], F[b - 1]) : off[t];
        }
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < T; t++) {
            u64 a = (u64)t * span, b = std::min(n1, a + span);
            if (a >= b) continue;
            V chi = mpow(c, (V)tri(a));                   // c^{C(k)}, one powmod per chunk
            for (u64 k = a; k < b; k++) {
                if (k > a) chi = M.mul(chi, cp[k - 1]);
                V v = M.mul(chi, M.mul(off[t], F[k]));
                F[k] = M.from(((W - k) & 1) ? M.sub(0, v) : v);
            }
        }
        return 0;
    }

    V open_row(V c, u64 W, u64 j, u64 *found_e) {
        const u64 BL = 128;
        u64 e0 = (j == 0) ? 1 : j * W;
        V z0 = mpow(c, (V)e0);
        for (u64 base = 0; base < W; base += BL) {
            u64 lim = std::min(BL, W - base);
            V z = z0, prod = M.r1;
            for (u64 i = 0; i < lim; i++) { prod = M.mul(prod, M.sub(z, M.r1)); z = M.mul(z, c); }
            if (vgcd(prod, N) > 1) {
                V w = z0;
                for (u64 i = 0; i < lim; i++) {
                    V g = vgcd(M.sub(w, M.r1), N);
                    if (g > 1 && g < N) { if (found_e) *found_e = e0 + base + i; return g; }
                    w = M.mul(w, c);
                }
            }
            z0 = z;
        }
        return 0;
    }

    V stage2_blocks(V c, u64 W) {
        std::vector<V> F;
        V f = build_F(c, W, F);
        if (f) { S.W = W; return f; }
        if (F.empty()) return 0;

        V t = mpow(c, (V)W), tinv;
        V g = vgcd(M.from(t), N);
        if (g > 1 && g < N) { S.W = W; S.how = "block (t not invertible)"; return g; }
        if (!minv(t, tinv)) return 0;

        size_t n1 = W + 1, n2 = 2 * W;
        // Fix 3: Lp and Pp are generated on the fly inside conv() (once per CRT prime) rather
        // than materialised here.  gLp reads F throughout the call -- F is released right after
        // conv() returns instead of before, since conv() is now its only remaining reader.
        ChirpGen<MOD> gLp{&M, tinv, n1, true,  &F};
        ChirpGen<MOD> gPp{&M, t,    n2, false, nullptr};

        std::vector<V> cv;
        // Fix 4: cyclic length 2W, but only rows W..2W-1 are ever read -- conv() reconstructs
        // just that range, directly into cv[0..W) (cv[j] is the old code's cv[W + j]).
        R.conv(gLp, gPp, 2 * W, W, 2 * W, cv);
        S.butterflies = R.butterflies;
        std::vector<V>().swap(F);                  // conv() has now read every element it needs

        int T = threads;
        // Fix 4 (second half): cv is already exactly the old "cv[W+j]" row; fold the Wj chirp
        // into it in place instead of allocating a second W-sized array.
        {
            u64 span = (W + T - 1) / T;
            #pragma omp parallel for schedule(static)
            for (int th = 0; th < T; th++) {
                u64 a = (u64)th * span, b = std::min<u64>(W, a + span);
                if (a >= b) continue;
                V acc = mpow(tinv, (V)tri(a)), tk = mpow(tinv, (V)a);
                for (u64 j = a; j < b; j++) {
                    cv[j] = M.mul(M.to(cv[j]), acc);
                    acc = M.mul(acc, tk); tk = M.mul(tk, tinv);
                }
            }
        }
        cv[0] = M.r1;                              // F_W(1) = 0; e = 1..W already tested in build_F

        const u64 BL = 256;
        u64 nb = (W + BL - 1) / BL;
        std::vector<char> flag(nb, 0);
        #pragma omp parallel for schedule(static)  // blocked products, then one gcd per block
        for (u64 bi = 0; bi < nb; bi++) {
            V prod = M.r1;
            u64 a = bi * BL, b = std::min<u64>(W, a + BL);
            for (u64 j = a; j < b; j++) prod = M.mul(prod, cv[j]);
            flag[bi] = vgcd(prod, N) > 1;
        }
        for (u64 bi = 0; bi < nb; bi++) if (flag[bi]) {
            u64 a = bi * BL, b = std::min<u64>(W, a + BL);
            for (u64 j = a; j < b; j++)
                if (vgcd(cv[j], N) > 1) {
                    u64 e = 0;
                    V gg = open_row(c, W, j, &e);
                    if (gg) { S.W = W; S.e = e; S.how = "block"; return gg; }
                }
        }
        V z = mpow(c, (V)(W * W));           // the endpoint e = W^2 sits in no row
        V ge = vgcd(M.sub(z, M.r1), N);
        if (ge > 1 && ge < N) { S.W = W; S.e = W * W; S.how = "block (endpoint)"; return ge; }
        return 0;
    }

    // ------------------------------------------------------------------- one base, no budget
    V run(V Nin, V a) {
        N = Nin;
        if (!(N & 1)) { S.how = "N even"; return 2; }
        M.init(N);
        V g = vgcd(a % N, N);
        if (g > 1 && g < N) { S.how = "gcd(a,N)"; return g; }
        R.init(N);
        R.threads = threads;

        V am = M.to(a % N);
        V b = mpow(am, N - 1);
        if (b == M.r1) {                                   // Theorem 6.2
            V D = N - 1; int v = vctz(D);
            V y = mpow(am, D >> v);
            for (int i = 0; i < 200 && y != M.r1 && y != M.mone; i++) {
                V y2 = M.mul(y, y);
                if (y2 == M.r1) {
                    V f = vgcd(M.sub(y, M.r1), N);
                    if (f > 1 && f < N) { S.how = "squaring chain"; return f; }
                    break;
                }
                y = y2;
            }
            S.how = "b = 1, chain gave a trivial root"; return 0;
        }

        {   // the local return at e = 1 (this is what splits prime powers, for free)
            V g1 = vgcd(M.sub(b, M.r1), N);
            if (g1 > 1 && g1 < N) { S.how = "local return at e = 1"; S.e = 1; return g1; }
        }

        V c = b;
        V f = stage1(c, 0, b1_start);
        S.B1 = b1_start;
        if (f) { S.how = "sieve prime"; return f; }

        u64 reach = b1_start;
        while (reach < prime_switch) {
            u64 nr = std::min(reach * 4, prime_switch);
            f = stage2_primes(c, reach, nr);
            if (f) { S.how = "prime continuation"; return f; }
            reach = nr;
        }

        u64 B1 = b1_start, W = 1;
        while (W * W <= reach) W <<= 1;
        for (;; W <<= 1) {
            // Say what the next width costs before asking the allocator for it: being killed by
            // the OOM reaper mid-convolution tells the user nothing.
            // Check both ceilings before printing, and name whichever actually binds.  Saying
            // "raise --maxmem" while the transform length also blocks just swaps one fatal
            // error for another, which is what used to happen.
            {
                int sp = need_primes_for(vbitlen(N), 2 * W);
                double need = width_bytes(vbitlen(N), W, sp, threads, CoeffBytes<MOD>::value);
                bool mem_blocks = max_bytes > 0 && need > max_bytes;
                bool len_blocks = 2 * W > ((u64)1 << NTT_MAXK);
                if (mem_blocks || len_blocks) {
                    int want_k = 1; while (((u64)1 << want_k) < 2 * W) want_k++;
                    printf("   stopping at width %llu (reached %llu, local orders e <= 2^%d).\n",
                           (unsigned long long)W, (unsigned long long)(W >> 1),
                           (W >> 1) ? 2 * (int)__builtin_ctzll(W >> 1) : 0);
                    if (len_blocks && mem_blocks)
                        printf("   both limits block: needs about %.1f GiB (limit %.1f GiB) AND\n"
                               "   NTT_MAXK >= %d (is %d).  --maxmem alone will not help; the\n"
                               "   transform length is compiled in, so it needs a rebuild too.\n",
                               need / 1073741824.0, max_bytes / 1073741824.0, want_k, NTT_MAXK);
                    else if (len_blocks)
                        printf("   transform length is the limit: needs NTT_MAXK >= %d (is %d).\n"
                               "   --maxmem will not help -- raise NTT_MAXK and rebuild.\n",
                               want_k, NTT_MAXK);
                    else {
                        // Fix 10 (see the notes): this used to also report what --threads was
                        // costing and suggest lowering it, then binary-search the largest
                        // thread count that would still fit rather than stopping outright.
                        // Fix 1 removed the thing that message and that search were about: the
                        // transform scratch no longer scales with --threads at all, so there is
                        // no thread count to search over any more -- the cost below is the same
                        // at any --threads, and --maxmem (or a smaller N) is the only lever left.
                        printf("   memory is the limit: needs about %.1f GiB (limit %.1f GiB).\n",
                               need / 1073741824.0, max_bytes / 1073741824.0);
                        printf("   raise the ceiling with --maxmem <GiB>, or --maxmem 0 for none.\n");
                    }
                    S.how = len_blocks ? "transform length 2^NTT_MAXK reached"
                                       : "out of memory for the next width";
                    S.W = W >> 1;
                    return 0;
                }
            }
            if (B1 < W) { f = stage1(c, B1, W); B1 = S.B1 = W; if (f) { S.how = "sieve prime"; return f; } }
            f = stage2_blocks(c, W);
            if (f) return f;
        }
    }
};

// Retry with a fresh base only when the base itself was the problem (b = 1 and a trivial root).
//
// The header promises "no width budget... the only stop is the machine".  A 4 GiB constant
// compiled in was not that, so the default now comes from the machine: MemAvailable, i.e. what
// can be allocated without pushing the box into swap.  --maxmem overrides it, and --maxmem 0
// removes the ceiling altogether for anyone who would rather risk the OOM reaper.
static double detect_mem_budget() {
    double avail = 0;
    if (FILE *f = fopen("/proc/meminfo", "r")) {
        char line[256];
        while (fgets(line, sizeof line, f)) {
            unsigned long long kb;
            if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) { avail = (double)kb * 1024.0; break; }
        }
        fclose(f);
    }
#ifdef _SC_PHYS_PAGES
    if (avail <= 0) {                                   // no /proc: fall back to physical RAM
        long pages = sysconf(_SC_PHYS_PAGES), psz = sysconf(_SC_PAGESIZE);
        if (pages > 0 && psz > 0) avail = (double)pages * (double)psz * 0.8;
    }
#endif
    if (avail <= 0) avail = 4.0 * 1073741824.0;         // last resort
    return avail * 0.9;                                 // leave the OS and page cache some room
}
static double G_MAXMEM = 0.0;                           // set from the machine in main()

// One base, one modulus type.  Takes and returns Big so the driver never sees the choice.
template <class MOD>
static Big run_one(const Big &N, const Big &a, CollideStats &S, int threads, u64 b1, u64 psw) {
    typedef typename MOD::V V;
    Collider<MOD> C;
    C.threads = threads; C.b1_start = b1; C.prime_switch = psw; C.max_bytes = G_MAXMEM;
    Big f = vtobig(C.run(vfrombig<V>(N), vfrombig<V>(a)));
    S = C.S;
    return f;
}

template <class MOD>
static Big collide_with(const Big &N, CollideStats *out, int threads, u64 b1, u64 psw, u64 seed) {
    std::mt19937_64 rng(seed);
    for (int k = 0; k < 32; k++) {
        CollideStats S;
        Big a = (k == 0) ? Big(2) : rand_big(rng, 2, N - 1);
        Big f = run_one<MOD>(N, a, S, threads, b1, psw);
        S.bases_tried = k + 1;
        if (out) *out = S;
        if (f > 1 && f < N) return f;
        if (S.how[0] == 't' || S.how[0] == 'o') return 0;       // transform length or memory
    }
    return 0;
}

// Narrowest tier that fits:
//   <= 126 bits  : 128-bit Montgomery.  add()/sub() must not overflow a u128 and redc() needs
//                  room for 2n, which is what caps it at 126.
//   <= 190/254/.. : Barrett over a fixed-width inline integer (fix 7: now a template, ModFixN
//                  <BITS>, instead of one hand-written 256-bit tier) -- no heap node per
//                  coefficient, so the width ladder reaches noticeably further before running
//                  out of memory, and a tier is only ever as wide as the N in front of it needs.
//   otherwise    : arbitrary precision, so N stays uncapped -- just slower, as it always was.
static Big collide_factor(Big N, CollideStats *out = nullptr, int threads = 1,
                           u64 b1 = 4096, u64 psw = 1u << 18, u64 seed = 1) {
    int b = bitlen(N);
    if (b <= 126)  return collide_with<ModU128>      (N, out, threads, b1, psw, seed);
    if (b <= 190)  return collide_with<ModFixN<192>> (N, out, threads, b1, psw, seed);
    if (b <= 254)  return collide_with<ModFixN<256>> (N, out, threads, b1, psw, seed);
    if (b <= 382)  return collide_with<ModFixN<384>> (N, out, threads, b1, psw, seed);
    if (b <= 510)  return collide_with<ModFixN<512>> (N, out, threads, b1, psw, seed);
    if (b <= 766)  return collide_with<ModFixN<768>> (N, out, threads, b1, psw, seed);
    if (b <= 1022) return collide_with<ModFixN<1024>>(N, out, threads, b1, psw, seed);
    return collide_with<ModBig>(N, out, threads, b1, psw, seed);
}
// =========================================================================================
// 4. Driver
// =========================================================================================

static double ms() { using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count(); }

static Big rprime(std::mt19937_64 &r, const Big &lo, const Big &hi) {
    while (true) { Big x = rand_big(r, lo, hi); if (!bit_test(x, 0)) x += 1; if (is_prime_big(x)) return x; }
}

// Validation against the worked examples in the notes.
static int selftest(int threads) {
    int bad = 0;
    printf("=== the notes' worked examples ===\n");
    struct Case { const char *n; u64 a; };
    const Case cases[] = {
        {"899", 2}, {"143", 2}, {"407", 2}, {"35", 2}, {"21", 8}, {"209", 2},
        {"247", 6}, {"91", 2}, {"299", 2}, {"105", 2},
        {"10201", 2}, {"9998200081", 2},                       // prime powers
    };
    for (const Case &c : cases) {
        Big N = parsebig(c.n);
        CollideStats S128, SBig;
        Big f  = run_one<ModU128>(N, Big(c.a), S128, threads, 4, 16);
        Big fb = run_one<ModBig> (N, Big(c.a), SBig, threads, 4, 16);
        bool ok = f > 1 && f < N && N % f == 0;
        bool agree = (f == fb) && !strcmp(S128.how, SBig.how);
        // Fix 7: every fixed-width tier should agree with ModU128/ModBig on these same tiny
        // N's too -- the tier only changes how much container a coefficient costs, never the
        // arithmetic, so this is a direct check that ModFixN<BITS> generalises correctly for
        // every BITS now in use, not just the one width (256) the file happened to hand-write
        // before.
        CollideStats SF192, SF384, SF512, SF768, SF1024;
        Big f192  = run_one<ModFixN<192>> (N, Big(c.a), SF192,  threads, 4, 16);
        Big f384  = run_one<ModFixN<384>> (N, Big(c.a), SF384,  threads, 4, 16);
        Big f512  = run_one<ModFixN<512>> (N, Big(c.a), SF512,  threads, 4, 16);
        Big f768  = run_one<ModFixN<768>> (N, Big(c.a), SF768,  threads, 4, 16);
        Big f1024 = run_one<ModFixN<1024>>(N, Big(c.a), SF1024, threads, 4, 16);
        bool tiers_agree = (f192 == fb) && !strcmp(S128.how, SF192.how)
                        && (f384 == fb) && !strcmp(S128.how, SF384.how)
                        && (f512 == fb) && !strcmp(S128.how, SF512.how)
                        && (f768 == fb) && !strcmp(S128.how, SF768.how)
                        && (f1024 == fb) && !strcmp(S128.how, SF1024.how);
        agree = agree && tiers_agree;
        printf("  N=%-12s a=%-2llu -> %-12s via %-34s %s%s\n", c.n, (unsigned long long)c.a,
               bigstr(f).c_str(), S128.how, ok ? "ok" : "FAIL",
               agree ? "" : "  <-- a fixed-width tier or ModBig DISAGREES with ModU128");
        bad += !ok;
        bad += !agree;
    }

    printf("=== the twenty-digit examples of sections 10.4 and 18.1 ===\n");
    struct BigCase { const char *n, *p, *q; u64 u; };
    const BigCase bigs[] = {
        {"20834298009187501987", "3341738863", "6234567949", 8840579},
        {"14257268712687665051", "3168281927", "4500000013", 1584140963},
    };
    for (const BigCase &b : bigs) {
        Big N = parsebig(b.n), p = parsebig(b.p), q = parsebig(b.q);
        bool pq = (p * q == N) && is_prime_big(p) && is_prime_big(q);
        Big bp = powm(Big(2), N - 1, N) % p;           // b = 2^(N-1) reduced mod p
        Big z = bp, acc = z, ord = 1;
        while (acc != 1 && ord <= 2 * Big(b.u)) { acc = (acc * z) % p; ord++; }
        bool ok = pq && ord == b.u;
        printf("  %s = %s * %s : %s, ord_p(b) = %s (notes: %llu) %s\n", b.n, b.p, b.q,
               pq ? "both prime" : "NOT A SEMIPRIME", bigstr(ord).c_str(),
               (unsigned long long)b.u, ok ? "ok" : "MISMATCH");
        bad += !ok;
    }

    printf("=== every factor returned really divides N ===\n");
    {
        std::mt19937_64 rng(20261213);
        for (int i = 0; i < 6; i++) {
            Big p = rprime(rng, (Big)1e7, (Big)1e8), q = rprime(rng, (Big)1e7, (Big)1e8);
            Big N = p * q;
            CollideStats st;
            Big f = collide_factor(N, &st, threads, 4096, 1u << 18, 5 + i);
            bool ok = f > 1 && f < N && N % f == 0;
            printf("  %-20s -> %-12s %-28s %s\n", bigstr(N).c_str(),
                   bigstr(f).c_str(), st.how, ok ? "ok" : "FAIL");
            bad += !ok;
        }
    }
    printf("\nself test: %d problem(s)\n", bad);
    return bad;
}

int main(int argc, char **argv) {
    // The big planes (res, the transform scratch) are exactly the allocations that should go
    // straight to mmap and be handed back to the OS on free, instead of sitting in a per-thread
    // glibc arena -- that per-arena fragmentation is where part of the measured 15% slack (see
    // width_bytes) actually lives.  Two lines, set before anything else allocates.
    mallopt(M_MMAP_THRESHOLD, 1 << 20);
    mallopt(M_ARENA_MAX, 1);
    G_MAXMEM = detect_mem_budget();
    int threads = omp_get_max_threads(), bench = 0, count = 8, self = 0;
    u64 b1 = 4096, psw = 1u << 18;
    const char *nstr = nullptr;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--selftest")) self = 1;
        else if (!strcmp(argv[i], "--bench") && i + 1 < argc) bench = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--count") && i + 1 < argc) count = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--maxmem") && i + 1 < argc) G_MAXMEM = atof(argv[++i]) * 1073741824.0;   // 0 = no ceiling
        else if (!strcmp(argv[i], "--b1") && i + 1 < argc) b1 = strtoull(argv[++i], 0, 0);
        else if (!strcmp(argv[i], "--switch") && i + 1 < argc) psw = strtoull(argv[++i], 0, 0);
        else nstr = argv[i];
    }
#ifdef _OPENMP
    omp_set_num_threads(threads);
#else
    threads = 1;
#endif
    ntt_primes();
    G_PT.build(std::max<u64>(psw, 1 << 16));

    if (self) return selftest(threads) ? 1 : 0;

    if (bench) {
        std::mt19937_64 rng(20261213ull ^ (0x9E3779B97F4A7C15ull * bench));
        long double L = powl(10.0L, (long double)(bench - 1) / 2.0L);
        long double H = sqrtl(powl(10.0L, (long double)bench));
        std::vector<double> ts;
        int ok = 0;
        for (int i = 0; i < count; i++) {
            Big p = rprime(rng, (Big)L, (Big)H), q;
            do { q = rprime(rng, (Big)L, (Big)H); } while (q == p);
            Big N = p * q;
            CollideStats st;
            double t0 = ms();
            Big f = collide_factor(N, &st, threads, b1, psw, 99 + i);
            double t1 = ms();
            ok += (f > 1 && f < N && N % f == 0);
            ts.push_back(t1 - t0);
            printf("  %2d  N=%-40s %10.2f ms  W=%-9llu %s\n", i, bigstr(N).c_str(),
                   t1 - t0, (unsigned long long)st.W, st.how);
            fflush(stdout);
        }
        std::sort(ts.begin(), ts.end());
        double sum = 0; for (double v : ts) sum += v;
        printf("\n%d digits, n=%d, %d thread(s): median %.2f ms, mean %.2f ms, ok %d/%d\n",
               bench, count, threads, ts[ts.size() / 2], sum / count, ok, count);
        return 0;
    }

    if (!nstr) {
        printf("usage: collide <N> [--threads k] [--maxmem GiB] [--b1 B] [--switch S]\n"
               "       collide --selftest [--threads k]\n"
               "       collide --bench <digits> [--count n] [--threads k]\n"
               "\n"
               "  --maxmem defaults to this machine's available memory (%.1f GiB right now);\n"
               "           --maxmem 0 removes the ceiling entirely.\n"
               "  --threads no longer affects how much width fits in --maxmem: the transform\n"
               "           scratch is one pair of buffers regardless of thread count, and the\n"
               "           parallelism lives inside each transform instead of across threads\n"
               "           holding a buffer apiece.\n",
               G_MAXMEM / 1073741824.0);
        return 1;
    }
    Big N = parsebig(nstr);
    CollideStats st;
    double t0 = ms();
    Big f = collide_factor(N, &st, threads, b1, psw);
    double t1 = ms();
    if (f > 1 && f < N)
        printf("%s = %s * %s\n   via %s%s%s, %d base(s), %d thread(s), %.2f ms\n",
               bigstr(N).c_str(), bigstr(f).c_str(), bigstr(N / f).c_str(),
               st.how, st.W ? ", width " : "", st.W ? bigstr(st.W).c_str() : "",
               st.bases_tried, threads, t1 - t0);
    else
        printf("%s: no factor. %s (%s)\n   %.2f ms\n", bigstr(N).c_str(), st.how,
               is_prime_big(N) ? "it is prime" : "it is COMPOSITE", t1 - t0);
    return 0;
}