"""
Quantization-aware trainer for StreamFormer.

The forward pass computes *exactly* the integer arithmetic of sfmodel.py (and
therefore of the chip): all intermediate values are integers below 2^24, so
float32 holds them exactly. Gradients flow through straight-through estimators
(round / clamp) and smooth surrogates (softmax exponent, 1/x normalisation).
Requantisation shifts are re-calibrated from activation statistics during the
first part of training, then frozen.

    python train_qat.py --data input.txt --layers 4 --steps 4000 --out ../build

Outputs: weights.bin (flash image), weights.hex, model.json, and a bit-exact
check against sfmodel.py on held-out text.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as Fn

import sfmodel as sm

D, H, DH, F = sm.D, sm.H, sm.DH, sm.F
RECIP = torch.tensor(sm.RECIP_LUT, dtype=torch.float32)
EXPL = torch.tensor(sm.EXP_LUT, dtype=torch.float32)
SHAKESPEARE = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
_XS = 2.0 ** (sm.XB - 12)   # residual-range scale for the limits tuned at 12 bits
LIMITS = {"sq": 100, "sk": 6, "sv": 6, "sa": 900, "so": 100, "swo": 600 * _XS, "sf1": 200, "sf2": 600 * _XS}
XLO, XHI = -(1 << (sm.XB - 1)), (1 << (sm.XB - 1)) - 1
ALO, AHI = -(1 << (sm.AB - 1)), (1 << (sm.AB - 1)) - 1


# ---------------------------------------------------------------- STE helpers
def ste(exact, smooth):
    """Forward = exact (bit-for-bit: adds an exact float zero), backward = d(smooth).
    Note: smooth + (exact - smooth).detach() is NOT bit-exact in float32 and flips
    round-half-up ties, which occur constantly in integer requantisation."""
    return exact.detach() + (smooth - smooth.detach())


def rshift_round(v, sh):
    """round-half-up(v / 2^sh) for integer-valued v (sh may be a tensor)."""
    return torch.floor(v / (2.0 ** sh) + 0.5)


def q_round_clamp(v_smooth, lo, hi):
    """Exact floor(v+0.5) then clamp, straight-through inside range."""
    exact = torch.clamp(torch.floor(v_smooth + 0.5), lo, hi)
    return ste(exact, torch.clamp(v_smooth, lo, hi))


def acc_sat(v):
    """AB-bit saturating accumulator. Exact whenever no partial sum overflows (the
    hardware saturates every add); the final bit-exact check confirms it."""
    return ste(torch.clamp(v, ALO, AHI), v)


def recip_int(n):
    """(e, mant) of sfmodel.recip, vectorised. n: integer-valued tensor >= 0."""
    n = torch.clamp(n, min=1)
    e = torch.floor(torch.log2(n))
    # guard float rounding of log2 at exact powers of two
    e = torch.where(2.0 ** (e + 1) <= n, e + 1, e)
    e = torch.where(2.0 ** e > n, e - 1, e)
    frac = torch.floor(n * 8 / 2.0 ** e) - 8
    mant = RECIP[frac.long().clamp(0, 7)]
    return e, mant


def exp2neg_int(d):
    i = torch.floor(d / 8)
    b = EXPL[(d - 8 * i).long()]
    return torch.where(i >= 8, torch.zeros_like(b), torch.floor(b / 2.0 ** torch.clamp(i, max=7)))


# ---------------------------------------------------------------- model
class StreamFormerQAT(nn.Module):
    def __init__(self, vocab, n_layers, s_emb=sm.S_EMB):
        super().__init__()
        self.vocab, self.n_layers, self.s_emb, self.alibi = vocab, n_layers, s_emb, sm.ALIBI
        init = lambda *s: nn.Parameter(torch.randn(*s) * 2.5)
        self.emb = init(vocab, D)
        self.wqkv = nn.ParameterList([init(3 * D, D) for _ in range(n_layers)])
        self.wo = nn.ParameterList([init(D, D) for _ in range(n_layers)])
        self.w1 = nn.ParameterList([init(F, D) for _ in range(n_layers)])
        self.w2 = nn.ParameterList([init(D, F) for _ in range(n_layers)])
        # softmax temperature is fixed by the on-chip noise shift: tau = 1 / (16 << NOISE_SH)
        self.register_buffer("log_temp", torch.tensor(-math.log(16.0 * 2 ** sm.NOISE_SH)))
        self.shifts = [{k: 0 for k in sm.SHIFT_NAMES} for _ in range(n_layers)]

    @staticmethod
    def qw(w):  # int4 weights, straight-through
        return q_round_clamp(w, -8, 7)

    def forward(self, tok, stats=None):
        B, T = tok.shape
        E = self.qw(self.emb)
        x = q_round_clamp(E[tok] * 2.0 ** self.s_emb, XLO, XHI)
        pos = torch.arange(T)
        dist = (pos[:, None] - pos[None, :]).float()             # t - p
        causal = dist >= 0

        def rec(l, name, v):
            if stats is not None:
                m = v.detach().abs().flatten()
                k = max(1, int(0.999 * m.numel()))
                val = m.kthvalue(k).values.item()
                stats[(l, name)] = max(stats.get((l, name), 0), val)

        for l in range(self.n_layers):
            S = self.shifts[l]
            # ---- L1 norm: exact int scale m/2^e forward, smooth 16/n backward
            n = x.abs().sum(-1, keepdim=True)
            e, m = recip_int(n.detach())
            scale = ste(m / 2.0 ** e, 16.0 / torch.clamp(n, min=1))
            acc = x @ self.qw(self.wqkv[l]).T                       # (B,T,48)
            pre = acc * scale
            rec(l, "q", pre[..., :D]); rec(l, "k", pre[..., D:2*D]); rec(l, "v", pre[..., 2*D:])
            q = q_round_clamp(pre[..., :D] / 2.0 ** S["sq"], -128, 127)
            k = q_round_clamp(pre[..., D:2*D] / 2.0 ** S["sk"], -8, 7)
            v = q_round_clamp(pre[..., 2*D:] / 2.0 ** S["sv"], -8, 7)
            q, k, v = (z.view(B, T, H, DH).transpose(1, 2) for z in (q, k, v))  # (B,H,T,DH)

            s = q @ k.transpose(-1, -2)                             # (B,H,T,T)
            rec(l, "s", s.masked_fill(~causal, 0))
            s1 = q_round_clamp(s / 2.0 ** S["sa"], -2048, 2047)
            slope = torch.tensor([2.0 ** a for a in self.alibi]).view(1, H, 1, 1)
            sc2 = q_round_clamp(s1 - dist * slope, -2048, 2047)
            sc2 = sc2.masked_fill(~causal, -1e9)
            mx = sc2.max(-1, keepdim=True).values
            d = (mx - sc2).clamp(max=4095)
            p_exact = exp2neg_int(d.detach()) * causal
            p_smooth = 255.0 * torch.exp2(-d / 8) * causal
            p = ste(p_exact, p_smooth)
            lsum = p.sum(-1, keepdim=True)
            accv = acc_sat(p @ v)                                   # (B,H,T,DH)
            le, lm = recip_int(lsum.detach())
            oscale = ste(lm / 2.0 ** le, 16.0 / torch.clamp(lsum, min=1))
            opre = accv * oscale
            rec(l, "o", opre)
            o = q_round_clamp(opre / 2.0 ** S["so"], -128, 127)
            o = o.transpose(1, 2).reshape(B, T, D)

            acc = o @ self.qw(self.wo[l]).T
            rec(l, "wo", acc)
            x = q_round_clamp(x + acc / 2.0 ** S["swo"], XLO, XHI)

            n = x.abs().sum(-1, keepdim=True)
            e, m = recip_int(n.detach())
            scale = ste(m / 2.0 ** e, 16.0 / torch.clamp(n, min=1))
            pre = (x @ self.qw(self.w1[l]).T) * scale
            rec(l, "f1", pre)
            h = q_round_clamp(pre / 2.0 ** S["sf1"], 0, 255)
            y = acc_sat(h @ self.qw(self.w2[l]).T)
            rec(l, "f2", y)
            x = q_round_clamp(x + y / 2.0 ** S["sf2"], XLO, XHI)

        logits = x @ E.T                                            # exact integer logits
        return logits * self.log_temp.exp()

    # ------------------------------------------------------------ shifts
    @torch.no_grad()
    def calibrate(self, tok):
        key = {"sq": "q", "sk": "k", "sv": "v", "sa": "s", "so": "o", "swo": "wo", "sf1": "f1", "sf2": "f2"}
        for l in range(self.n_layers):          # forward order: later stats depend on earlier shifts
            for name in sm.SHIFT_NAMES:
                stats = {}
                self.forward(tok, stats)
                mx = stats[(l, key[name])]
                sft = 0
                while mx / 2 ** sft > LIMITS[name] and sft < 15:
                    sft += 1
                self.shifts[l][name] = sft

    # ------------------------------------------------------------ export
    def to_weights(self) -> sm.Weights:
        iw = lambda p: [[int(v) for v in row] for row in torch.clamp(torch.floor(p.detach() + 0.5), -8, 7).tolist()]
        layers = [sm.Layer(iw(self.wqkv[l]), iw(self.wo[l]), iw(self.w1[l]), iw(self.w2[l]),
                           dict(self.shifts[l])) for l in range(self.n_layers)]
        return sm.Weights(iw(self.emb), layers, s_emb=self.s_emb)


# ---------------------------------------------------------------- data
def load_text(path):
    if path and os.path.exists(path):
        return open(path, encoding="utf-8").read()
    print(f"downloading {SHAKESPEARE}")
    return urllib.request.urlopen(SHAKESPEARE).read().decode("utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="input.txt")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=64)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--calib-until", type=float, default=0.6, help="fraction of steps with live shift calibration")
    ap.add_argument("--calib-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="../build")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    text = load_text(args.data)
    chars = sorted(set(text))
    assert len(chars) <= 127, "vocab must fit in 7 bits"
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
    split = int(0.95 * len(data))
    train, val = data[:split], data[split:]

    def batch(src, bs, T):
        ix = torch.randint(len(src) - T - 1, (bs,))
        return (torch.stack([src[i:i + T] for i in ix]), torch.stack([src[i + 1:i + T + 1] for i in ix]))

    model = StreamFormerQAT(len(chars), args.layers)
    model.calibrate(batch(train, 64, args.ctx)[0])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)

    t0 = time.time()
    for step in range(1, args.steps + 1):
        xb, yb = batch(train, args.batch, args.ctx)
        loss = Fn.cross_entropy(model(xb).flatten(0, 1), yb.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():  # keep latent weights near the int4 grid
            for p in [model.emb, *model.wqkv, *model.wo, *model.w1, *model.w2]:
                p.clamp_(-8.49, 7.49)
        if step < args.calib_until * args.steps and step % args.calib_every == 0:
            model.calibrate(batch(train, 64, args.ctx)[0])
        if step % 250 == 0 or step == 1:
            with torch.no_grad():
                xv, yv = batch(val, 64, args.ctx)
                lv = model(xv)
                vl = Fn.cross_entropy(lv.flatten(0, 1), yv.flatten()).item()
                acc = (lv.argmax(-1) == yv).float().mean().item()
            print(f"step {step:5d}  train {loss.item():.3f}  val {vl:.3f}  val-acc {acc:.3f}  ({time.time()-t0:.0f}s)")

    # ---------------------------------------------------------------- export
    os.makedirs(args.out, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
    w = model.to_weights()
    # On-chip Gumbel-max sampling at temperature 1: the noise is g / tau in integer-logit
    # units; the table holds 16*g and the chip shifts it by NOISE_SH = log2(1 / (16 * tau)).
    tau = model.log_temp.exp().item()
    w.sample = 1
    img = sm.flash_image(w)
    open(os.path.join(args.out, "weights.bin"), "wb").write(img)
    open(os.path.join(args.out, "weights.hex"), "w").write("\n".join(f"{b:02x}" for b in img) + "\n")
    json.dump({"chars": "".join(chars), "layers": args.layers, "shifts": model.shifts,
               "s_emb": model.s_emb, "alibi": list(model.alibi), "sample": w.sample, "tau": tau,
               "xb": sm.XB, "ab": sm.AB},
              open(os.path.join(args.out, "model.json"), "w"), indent=1)
    print(f"flash image: {len(img)} bytes -> {args.out}/weights.bin")

    # bit-exact check: torch integer forward vs sfmodel (the chip spec)
    T = 128
    seq = val[:T]
    with torch.no_grad():
        tp = model(seq[None])[0].argmax(-1).tolist()
    greedy = sm.Weights(w.emb, w.layers, w.s_emb, sample=0)
    gp = sm.run_sequence(greedy, seq.tolist())
    agree = sum(a == b for a, b in zip(tp, gp))
    acc = sum(a == b for a, b in zip(gp, val[1:T + 1].tolist())) / T
    print(f"bit-exact check: {agree}/{T} predictions identical to sfmodel; chip next-char accuracy {acc:.2f}")
    assert agree == T, "trainer forward diverged from the integer spec"

    prompt = [stoi[c] for c in "ROMEO:\n"]
    print("greedy (sample nibble 0):")
    print("ROMEO:\n" + "".join(chars[i] for i in sm.generate(greedy, prompt, 100)))
    print(f"on-chip Gumbel sampling (sample nibble {w.sample}, tau={tau:.2e}) -- what weights.bin produces:")
    print("ROMEO:\n" + "".join(chars[i] for i in sm.generate(w, prompt, 120)))


if __name__ == "__main__":
    main()
