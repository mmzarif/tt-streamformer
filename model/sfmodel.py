"""
StreamFormer bit-exact integer reference model.

This file is the arithmetic specification of the chip. The RTL in ../src must
produce exactly the same token for every step, and the QAT trainer in
train_qat.py simulates exactly these operations (with straight-through
gradients) so a trained model behaves identically on silicon.

Fixed architecture (must match src/sf_core.v):
    D   = 16   model width
    H   = 2    heads, DH = 8
    F   = 64   FFN hidden width (ReLU)
    CTX = 128  max positions (KV cache region per layer/head = 1 KiB of PSRAM)
Configurable via the flash header: number of layers (1..15), vocab (1..127),
all requantisation shifts, greedy vs sampled decoding.
Fixed in hardware: ALiBi slopes (ALIBI) and the sampling noise shift (NOISE_SH).

Number formats
    weights, K/V cache : signed 4-bit
    residual x         : signed XB-bit (saturating)
    q, attention out o : signed 8-bit
    FFN hidden h       : unsigned 8-bit (ReLU, saturating)
    softmax prob p     : unsigned 8-bit, base-2 exponent with 3 fraction bits
    accumulators       : signed AB-bit, saturating on every add (p.v and h.W2)
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

D, H, DH, F, CTX = 16, 2, 8, 64, 128
XB = 12          # residual stream width
AB = 16          # attention / FFN accumulator width (saturating)
ALIBI = (0, 2)   # per-head slope exponent: bias = (t-p) << ALIBI[h]
NOISE_SH = 7     # sampled decoding: logit + (GUMBEL_LUT[.] << NOISE_SH)
S_EMB = XB - 6   # embedding scale: x = E << S_EMB (int4 E uses 1/4 of the range)
SHIFT_NAMES = ["sq", "sk", "sv", "sa", "so", "swo", "sf1", "sf2"]

# 1/x mantissa table: round(16 / (1 + f/8)), f = 3 bits below the leading one
RECIP_LUT = [round(16 / (1 + f / 8)) for f in range(8)]       # [16,14,13,12,11,10,9,9]
# 2^-x table with 3 fraction bits: round(255 * 2^(-f/8))
EXP_LUT = [round(255 * 2 ** (-f / 8)) for f in range(8)]       # [255,234,214,197,180,165,152,139]
# Gumbel noise table for on-chip sampling: round(16 * -ln(-ln(U))), U = (k + 0.5) / 16
GUMBEL_LUT = [round(16 * -math.log(-math.log((k + 0.5) / 16))) for k in range(16)]
LFSR_SEED = 0xACE1


# ----------------------------------------------------------------- primitives
def sat(v: int, bits: int) -> int:
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    return lo if v < lo else hi if v > hi else v


UNITY = 1  # mantissa value meaning "x1"


def rshift_round(v: int, sh: int) -> int:
    """Arithmetic shift right with round-half-up."""
    return v if sh == 0 else (v + (1 << (sh - 1))) >> sh


def pscale(v: int, mant: int, sh: int) -> int:
    """Post-scale unit: round_half_up((v * mant) >> sh).
    mant = 1 is unity; 9..16 are 1/x mantissas from recip().
    |v| < 2^19 and mant <= 16, so any sh >= 26 yields 0 (RTL clamps there)."""
    return rshift_round(v * mant, min(sh, 31))


def recip(n: int) -> tuple[int, int]:
    """Approximate 1/n as mant / 2^(e+4). Returns (e, mant)."""
    if n <= 0:
        n = 1
    e = n.bit_length() - 1
    frac = ((n << 3) >> e) & 7
    return e, RECIP_LUT[frac]


def exp2neg(d: int) -> int:
    """p = 255 * 2^(-d/8), d >= 0, as an 8-bit integer."""
    i = d >> 3
    if i >= 8:
        return 0
    return EXP_LUT[d & 7] >> i


def lfsr_next(s: int) -> int:
    """16-bit Galois LFSR, taps x^16 + x^14 + x^13 + x^11 + 1."""
    return (s >> 1) ^ (0xB400 if s & 1 else 0)


def sext4(n: int) -> int:
    return n - 16 if n & 8 else n


# ----------------------------------------------------------------- weights
@dataclass
class Layer:
    wqkv: list  # [48][16]  rows 0-15 q, 16-31 k, 32-47 v
    wo: list    # [16][16]
    w1: list    # [64][16]
    w2: list    # [16][64]  w2[i][j]
    shifts: dict = field(default_factory=lambda: {k: 0 for k in SHIFT_NAMES})


@dataclass
class Weights:
    emb: list           # [V][16] tied input/output embedding
    layers: list        # [Layer]
    s_emb: int = S_EMB
    sample: int = 0        # 0 = greedy argmax; nonzero = Gumbel-max sampling (noise << NOISE_SH)

    @property
    def vocab(self) -> int:
        return len(self.emb)


def _check4(m):
    for row in m:
        for v in row:
            assert -8 <= v <= 7, v


# ----------------------------------------------------------------- forward
class KVCache:
    """Everything the chip keeps between tokens: the PSRAM KV cache and the LFSR."""
    def __init__(self, n_layers):
        self.lfsr = LFSR_SEED
        # k[l][h][p] -> list of DH ints ; same for v
        self.k = [[[None] * CTX for _ in range(H)] for _ in range(n_layers)]
        self.v = [[[None] * CTX for _ in range(H)] for _ in range(n_layers)]


def _norm(x):
    return recip(sum(abs(v) for v in x))


def forward_token(w: Weights, tok: int, t: int, cache: KVCache, trace=None):
    """Run one token at position t. Returns (argmax_token, logits)."""
    assert 0 <= tok < w.vocab and 0 <= t < CTX

    def rec(name, l, raw):  # record pre-saturation values for calibration
        if trace is not None:
            trace.setdefault((l, name), []).append(raw)

    x = [sat(v * (1 << w.s_emb), XB) for v in w.emb[tok]]
    for l, L in enumerate(w.layers):
        S = L.shifts
        e, m = _norm(x)
        q = [0] * D
        k = [0] * D
        v = [0] * D
        for r in range(3 * D):
            acc = sum(L.wqkv[r][i] * x[i] for i in range(D))
            grp, idx = divmod(r, D)
            sh = S[("sq", "sk", "sv")[grp]]
            y = pscale(acc, m, e + sh)
            rec(("q", "k", "v")[grp], l, acc * m / (1 << e))
            if grp == 0:
                q[idx] = sat(y, 8)
            elif grp == 1:
                k[idx] = sat(y, 4)
            else:
                v[idx] = sat(y, 4)
        for h in range(H):
            cache.k[l][h][t] = k[h * DH:(h + 1) * DH]
            cache.v[l][h][t] = v[h * DH:(h + 1) * DH]

        o = [0] * D
        for h in range(H):
            qh = q[h * DH:(h + 1) * DH]
            scores = []
            for p in range(t + 1):
                s = sum(qh[j] * cache.k[l][h][p][j] for j in range(DH))
                rec("s", l, s)
                s1 = sat(pscale(s, UNITY, S["sa"]), 12)
                scores.append(sat(s1 - ((t - p) << ALIBI[h]), 12))
            mx = -2048
            for sc in scores:
                mx = max(mx, sc)
            accv = [0] * DH
            lsum = 0
            for p in range(t + 1):
                pv = exp2neg(mx - scores[p])
                lsum += pv
                for j in range(DH):
                    accv[j] = sat(accv[j] + pv * cache.v[l][h][p][j], AB)
            le, lm = recip(lsum)
            for j in range(DH):
                rec("o", l, accv[j] * lm / (1 << le))
                o[h * DH + j] = sat(pscale(accv[j], lm, le + S["so"]), 8)

        for r in range(D):
            acc = sum(L.wo[r][i] * o[i] for i in range(D))
            rec("wo", l, acc)
            x[r] = sat(x[r] + pscale(acc, UNITY, S["swo"]), XB)

        e, m = _norm(x)
        y = [0] * D
        for j in range(F):
            acc = sum(L.w1[j][i] * x[i] for i in range(D))
            rec("f1", l, acc * m / (1 << e))
            hj = pscale(acc, m, e + S["sf1"])
            hj = 0 if hj < 0 else 255 if hj > 255 else hj
            for i in range(D):
                y[i] = sat(y[i] + hj * L.w2[i][j], AB)
        for i in range(D):
            rec("f2", l, y[i])
            x[i] = sat(x[i] + pscale(y[i], UNITY, S["sf2"]), XB)

    if trace is not None:
        trace["x_final"] = list(x)
    logits = [sum(w.emb[vv][i] * x[i] for i in range(D)) for vv in range(w.vocab)]
    best, arg = None, 0
    for vv, a in enumerate(logits):
        if w.sample:   # Gumbel-max: argmax(logit + g) samples from softmax(logit * tau)
            a += GUMBEL_LUT[cache.lfsr & 15] << NOISE_SH
        cache.lfsr = lfsr_next(cache.lfsr)
        if best is None or a > best:
            best, arg = a, vv
    return arg, logits


def run_sequence(w: Weights, tokens):
    """Teacher-forced: feeds tokens[i] at position i, returns predicted tokens."""
    cache = KVCache(len(w.layers))
    return [forward_token(w, tok, t, cache)[0] for t, tok in enumerate(tokens)]


def generate(w: Weights, prompt, n_new):
    cache = KVCache(len(w.layers))
    out, nxt = [], None
    seq = list(prompt)
    for t in range(len(prompt) + n_new - 1):
        nxt, _ = forward_token(w, seq[t], t, cache)
        if t >= len(prompt) - 1:
            seq.append(nxt)
            out.append(nxt)
    return out


# ----------------------------------------------------------------- flash image
def to_nibbles(w: Weights) -> list[int]:
    assert 1 <= len(w.layers) <= 15 and 1 <= w.vocab <= 127
    _check4(w.emb)
    # header nibbles 4, 5 (ALiBi slopes in older images) are reserved and written as ALIBI
    nib = [len(w.layers), w.vocab >> 4, w.vocab & 15, w.s_emb, ALIBI[0], ALIBI[1], w.sample, 0]
    for row in w.emb:
        nib += row
    for L in w.layers:
        for m in (L.wqkv, L.wo, L.w1, L.w2):
            _check4(m)
        nib += [L.shifts[k] for k in SHIFT_NAMES]
        for row in L.wqkv:
            nib += row
        for row in L.wo:
            nib += row
        for j in range(F):
            nib += L.w1[j]
            nib += [L.w2[i][j] for i in range(D)]
    nib = [v & 15 for v in nib]
    if len(nib) % 2:
        nib.append(0)
    return nib


def flash_image(w: Weights) -> bytes:
    nib = to_nibbles(w)
    return bytes((nib[i] << 4) | nib[i + 1] for i in range(0, len(nib), 2))


def from_flash_image(img: bytes) -> Weights:
    """Inverse of flash_image(): parse a weights.bin back into Weights."""
    nib = []
    for b in img:
        nib += [b >> 4, b & 15]
    it = iter(nib)
    take = lambda n: [next(it) for _ in range(n)]
    s4 = lambda v: v - 16 if v & 8 else v
    nl, vhi, vlo, s_emb, _al0, _al1, sample, _ = take(8)
    vocab = vhi * 16 + vlo
    emb = [[s4(v) for v in take(D)] for _ in range(vocab)]
    layers = []
    for _ in range(nl):
        shifts = dict(zip(SHIFT_NAMES, take(8)))
        wqkv = [[s4(v) for v in take(D)] for _ in range(3 * D)]
        wo = [[s4(v) for v in take(D)] for _ in range(D)]
        w1, w2 = [], [[0] * F for _ in range(D)]
        for j in range(F):
            w1.append([s4(v) for v in take(D)])
            for i, v in enumerate(take(D)):
                w2[i][j] = s4(v)
        layers.append(Layer(wqkv, wo, w1, w2, shifts))
    return Weights(emb, layers, s_emb=s_emb, sample=sample)


def layer_nibbles() -> int:
    return 8 + 3 * D * D + D * D + F * 2 * D


# ----------------------------------------------------------------- test models
def random_weights(seed=1, vocab=48, n_layers=2) -> Weights:
    rnd = random.Random(seed)

    def mat(r, c):
        return [[rnd.randint(-8, 7) for _ in range(c)] for _ in range(r)]

    layers = [Layer(mat(3 * D, D), mat(D, D), mat(F, D), mat(D, F)) for _ in range(n_layers)]
    w = Weights(mat(vocab, D), layers)
    calibrate(w, [rnd.randrange(vocab) for _ in range(24)])
    return w


def _shift_for(vals, limit):
    mx = max((abs(v) for v in vals), default=0)
    s = 0
    while mx / (1 << s) > limit and s < 15:
        s += 1
    return s


def calibrate(w: Weights, tokens):
    """Greedy per-op shift selection so each requantisation uses its range well.
    Used for random test weights; the trainer exports its own learned shifts."""
    limits = {"sq": 100, "sk": 6, "sv": 6, "sa": 900, "so": 100, "swo": 600, "sf1": 200, "sf2": 600}
    key = {"sq": "q", "sk": "k", "sv": "v", "sa": "s", "so": "o", "swo": "wo", "sf1": "f1", "sf2": "f2"}
    for l in range(len(w.layers)):
        for name in SHIFT_NAMES:
            tr = {}
            cache = KVCache(len(w.layers))
            for t, tok in enumerate(tokens):
                forward_token(w, tok, t, cache, trace=tr)
            vals = tr.get((l, key[name]), [0])
            w.layers[l].shifts[name] = _shift_for(vals, limits[name])


if __name__ == "__main__":
    w = random_weights()
    assert flash_image(from_flash_image(flash_image(w))) == flash_image(w)
    toks = list(range(10))
    print("shifts", [L.shifts for L in w.layers])
    print("pred  ", run_sequence(w, toks))
    print("image bytes", len(flash_image(w)))
