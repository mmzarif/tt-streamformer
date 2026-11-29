## How it works

StreamFormer is a tiny transformer inference engine. It doesn't store weights on chip. They **stream from a QSPI flash** at one 4-bit weight per SCK cycle, straight into a single 12×4 multiply-accumulate unit, so memory bandwidth and compute are matched by construction. The **KV cache lives in QSPI PSRAM**. On-chip state is only 640 bits (residual `x`, query/attention-out `q`, accumulator `acc`), independent of context length, depth or FFN width.

Fixed architecture: d=16, 2 heads of 8, FFN 64 (ReLU), up to 128 positions. The flash header sets the number of layers (1–15), the vocabulary (up to 127), every requantisation shift and the per-head ALiBi slopes.

The tricks that make it fit in 2x2 tiles:

- **Two-pass attention, no score buffer.** Pass 1 streams K to find the max score. Pass 2 streams K and V together, recomputes each score, and computes p = 255·2^(−Δ/8) with an 8-entry lookup table and a shift. It accumulates p·v and Σp, then normalises once.
- **FFN without a hidden buffer.** W1 row j and W2 column j are stored next to each other in flash, so each hidden unit is computed and immediately scattered into the accumulator.
- **Normalisation applied after the matmul.** L1 norm: 1/Σ|x| is a 5-bit mantissa and shift from a 16-entry lookup. It's applied by one shared post-scale unit, which also does softmax normalisation and all requantisation.
- **ALiBi** relative position bias: a shift and a subtract. No position tables.
- **On-chip sampling.** Gumbel-max: a 16-bit LFSR indexes a 16-entry table of −ln(−ln U), and the noise is added to each logit before the argmax. A flash-header nibble sets the temperature; 0 means greedy.
- **Clock-gated state buffers.** One `sky130_fd_sc_hd__dlclkp` per 12/8/19-bit word instead of a hold multiplexer on every flop.

All arithmetic is defined bit-exactly by `model/sfmodel.py`. The RTL, the gate-level netlist and the QAT trainer all match it exactly.

## How to test

1. Train a model and build the flash image: `cd model && python train_qat.py --data input.txt` (produces `build/weights.bin`, `build/model.json`). A pre-trained Tiny Shakespeare model is in `build/`.
2. Program `weights.bin` into the QSPI Pmod flash. The design releases all `uio` pins while `rst_n` is low, so the demo board's RP2040 can do this through the same pins (`host/streamformer_demo.py: program_flash()`).
3. Release reset. For each token: wait for `uo_out[7]` (ready) to be high, put the token on `ui_in[6:0]`, raise `ui_in[7]`, wait for ready to fall and rise again, and read the next-token prediction on `uo_out[6:0]`. Lower `ui_in[7]` again. Reset clears the position counter (KV cache).
4. `host/streamformer_demo.py: run("ROMEO:\n", 100)` does this and prints generated text.

## External hardware

The Tiny Tapeout QSPI Pmod (the one TinyQV uses) on the bidirectional Pmod header: W25Q128JV flash on CS0 and APS6404L PSRAM on CS1. CS2 (second PSRAM) is held high. The flash needs QE=1, which the programming script sets. Both memories must be in plain SPI mode, not continuous-read or QPI mode; `host/streamformer_demo.py` resets them before every run.
