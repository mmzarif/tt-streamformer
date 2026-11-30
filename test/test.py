# SPDX-FileCopyrightText: © 2026 Mustahsin Zarif
# SPDX-License-Identifier: Apache-2.0
"""
End-to-end test: the RTL must emit exactly the token the bit-exact Python
model (model/sfmodel.py) predicts, at every position.

Env knobs: SF_SEED, SF_LAYERS, SF_VOCAB, SF_PROMPT, SF_GEN, SF_TEACHER,
           SF_FLASH (path to a trained weights.bin), SF_PROMPT_TEXT, SF_SAMPLE
"""
import os
import random
import sys
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, RisingEdge

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))
import sfmodel  # noqa: E402

GATES = os.environ.get("GATES", "no") == "yes"
# gate-level simulation is ~100x slower: default to a small configuration there
SEED = int(os.environ.get("SF_SEED", "1"))
LAYERS = int(os.environ.get("SF_LAYERS", "1" if GATES else "2"))
VOCAB = int(os.environ.get("SF_VOCAB", "16" if GATES else "40"))
PROMPT = int(os.environ.get("SF_PROMPT", "3" if GATES else "6"))
GEN = int(os.environ.get("SF_GEN", "0" if GATES else "14"))
FLASH = os.environ.get("SF_FLASH", "")
SAMPLE = os.environ.get("SF_SAMPLE", "")   # override header sampling nibble (0 = greedy)
TEACHER = os.environ.get("SF_TEACHER", "1") == "1"   # feed random tokens instead of own output


def sx(v, bits):
    v = int(v)
    return v - (1 << bits) if (v >> (bits - 1)) & 1 else v


async def wait_ready(dut, level, timeout=2_000_000):
    for _ in range(timeout):
        if dut.uo_out.value.is_resolvable and ((int(dut.uo_out.value) >> 7) & 1) == level:
            return
        await RisingEdge(dut.clk)
    raise TimeoutError(f"ready never became {level}")


async def step(dut, tok):
    await wait_ready(dut, 1)
    dut.ui_in.value = tok & 0x7F
    await ClockCycles(dut.clk, 3)
    dut.ui_in.value = 0x80 | (tok & 0x7F)
    await wait_ready(dut, 0)
    await wait_ready(dut, 1)
    dut.ui_in.value = tok & 0x7F
    return int(dut.uo_out.value) & 0x7F


@cocotb.test()
async def test_streamformer(dut):
    if FLASH:  # run a real trained model, e.g. SF_FLASH=../build/weights.bin
        img = open(FLASH, "rb").read()
        w = sfmodel.from_flash_image(img)
    else:
        w = sfmodel.random_weights(seed=SEED, vocab=VOCAB, n_layers=LAYERS)
        img = sfmodel.flash_image(w)
    if SAMPLE:
        w.sample = int(SAMPLE)
        img = sfmodel.flash_image(w)
    layers, vocab = len(w.layers), w.vocab
    with open("flash.hex", "w") as f:
        f.write("\n".join(f"{b:02x}" for b in img) + "\n")
    dut._log.info(f"model: {layers} layers, vocab {vocab}, flash image {len(img)} bytes")
    dut._log.info(f"shifts: {[L.shifts for L in w.layers]}")

    clock = Clock(dut.clk, 20, unit="ns")  # 50 MHz
    cocotb.start_soon(clock.start())

    dut.ena.value = 1
    dut.ui_in.value = 0
    dut.rst_n.value = 0
    dut.load_flash.value = 0
    await ClockCycles(dut.clk, 5)
    dut.load_flash.value = 1
    await ClockCycles(dut.clk, 5)
    dut.rst_n.value = 1

    rnd = random.Random(SEED + 100)
    text = os.environ.get("SF_PROMPT_TEXT", "")
    if FLASH and text:  # e.g. SF_PROMPT_TEXT="ROMEO:" -> generate from a real prompt
        import json
        chars = json.load(open(Path(FLASH).with_name("model.json")))["chars"]
        seq = [chars.index(ch) for ch in text.replace("\\n", "\n")]
        teacher = False
    else:
        chars = None
        teacher = TEACHER
        seq = [rnd.randrange(vocab) for _ in range(PROMPT + (GEN if teacher else 0))]
    n_prompt = len(seq) if not teacher else PROMPT + GEN
    n_total = n_prompt + (0 if teacher else GEN)

    cache = sfmodel.KVCache(layers)
    t0 = cocotb.utils.get_sim_time("ns")
    for t in range(n_total):
        tr = {}
        exp, _ = sfmodel.forward_token(w, seq[t], t, cache, trace=tr)
        got = await step(dut, seq[t])
        dut._log.info(f"pos {t:3d}: in {seq[t]:3d} -> chip {got:3d}  model {exp:3d}")
        assert got == exp, f"mismatch at position {t}: chip {got} model {exp}"
        if not GATES:  # internal residual stream must match exactly too
            xs = [sx(dut.user_project.core.u_x.w[i].value, sfmodel.XB) for i in range(16)]
            assert xs == tr["x_final"], f"residual mismatch at {t}: {xs} vs {tr['x_final']}"
        if not teacher and t >= n_prompt - 1 and t < n_total - 1:
            seq.append(got)
    dt = cocotb.utils.get_sim_time("ns") - t0
    dut._log.info(f"{n_total} tokens in {dt/1e6:.3f} ms simulated "
                  f"({n_total / (dt * 1e-9):.0f} tok/s at 50 MHz)")
    if chars:
        dut._log.info("chip output: " + repr("".join(chars[i] for i in seq)))

    assert int(dut.flash.errors.value) == 0, "flash model reported errors"
    assert int(dut.psram.errors.value) == 0, "PSRAM model reported errors (cmd or tCEM)"
    assert int(dut.contention.value) == 0, "QSPI bus contention"
