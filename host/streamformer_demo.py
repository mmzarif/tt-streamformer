"""
StreamFormer demo for the Tiny Tapeout demo board (MicroPython, ttboard SDK).

Hardware: TT QSPI Pmod (W25Q128 flash + APS6404 PSRAM) on the bidirectional
Pmod header.

Copy weights.bin (from model/train_qat.py) and model.json to the board, then:
    import streamformer_demo as sf
    sf.program_flash("weights.bin")   # once per new model
    sf.run("ROMEO:\\n", 200)

NOTE: written against the ttboard SDK API but not yet run on hardware.
"""
import json
import time

from ttboard.demoboard import DemoBoard
from ttboard.mode import RPMode
from ttboard.util.platform import (read_uio_byte, write_uio_byte,
                                   write_uio_outputenable)

# uio bit positions (TT QSPI Pmod)
CS_FLASH, SD0, SD1, SCK, SD2, SD3, CS_RAM_A, CS_RAM_B = range(8)
IDLE = (1 << CS_FLASH) | (1 << CS_RAM_A) | (1 << CS_RAM_B) | (1 << SD2) | (1 << SD3)

tt = DemoBoard.get()


# --------------------------------------------------------------- bit-banged SPI
# The design releases every uio pin while rst_n is low, so the RP2040 can own
# the bus. Flash is used in plain x1 SPI mode here (SD2/SD3 = WP#/HOLD# held high).
def _bus_take():
    tt.shuttle.tt_um_mmzarif_streamformer.enable()
    tt.reset_project(True)
    write_uio_byte(IDLE)
    write_uio_outputenable(0xFF & ~(1 << SD1))


def _bus_release():
    write_uio_outputenable(0x00)
    tt.mode = RPMode.ASIC_RP_CONTROL   # re-applies standard pin directions


def _xfer(out_bytes, n_in=0, cs=CS_FLASH):
    base = IDLE & ~(1 << cs)
    write_uio_byte(base)
    for b in out_bytes:
        for i in range(7, -1, -1):
            v = base | (((b >> i) & 1) << SD0)
            write_uio_byte(v)
            write_uio_byte(v | (1 << SCK))
    res = bytearray()
    for _ in range(n_in):
        b = 0
        for _ in range(8):
            write_uio_byte(base | (1 << SCK))
            b = (b << 1) | ((read_uio_byte() >> SD1) & 1)
            write_uio_byte(base)
        res.append(b)
    write_uio_byte(IDLE)
    return res


def _memory_reset():
    """Put flash and PSRAM back into plain SPI mode. Another design (e.g. TinyQV)
    may have left the flash in continuous-read mode and the PSRAM in QPI mode."""
    # flash: continuous-read-mode reset (0xFF with IO2/IO3 high), then software reset
    _xfer(b"\xff"); _xfer(b"\x66"); _xfer(b"\x99")
    for cs in (CS_RAM_A, CS_RAM_B):
        # PSRAM: QPI exit 0xF5 sent as two quad nibbles, then reset-enable / reset
        base = IDLE & ~(1 << cs)
        for nib in (0xF, 0x5):
            v = base & ~((1 << SD0) | (1 << SD1) | (1 << SD2) | (1 << SD3))
            v |= ((nib >> 0) & 1) << SD0 | ((nib >> 1) & 1) << SD1 | ((nib >> 2) & 1) << SD2 | ((nib >> 3) & 1) << SD3
            write_uio_outputenable(0xFF)
            write_uio_byte(v); write_uio_byte(v | (1 << SCK))
        write_uio_byte(IDLE)
        write_uio_outputenable(0xFF & ~(1 << SD1))
        _xfer(b"\x66", cs=cs); _xfer(b"\x99", cs=cs)
    time.sleep_ms(1)


def _wait_busy():
    while _xfer(b"\x05", 1)[0] & 1:
        time.sleep_ms(1)


def program_flash(path="weights.bin", verify=True):
    data = open(path, "rb").read()
    _bus_take()
    try:
        _memory_reset()
        jedec = _xfer(b"\x9f", 3)
        print("flash JEDEC id:", bytes(jedec).hex())
        # Quad Enable (status register 2, bit 1) is required for the 0xEB reads
        _xfer(b"\x06"); _xfer(b"\x31\x02"); _wait_busy()
        for sector in range(0, len(data), 4096):
            _xfer(b"\x06"); _xfer(bytes([0x20, sector >> 16, (sector >> 8) & 255, 0])); _wait_busy()
        for page in range(0, len(data), 256):
            chunk = data[page:page + 256]
            _xfer(b"\x06")
            _xfer(bytes([0x02, page >> 16, (page >> 8) & 255, 0]) + chunk)
            _wait_busy()
        if verify:
            back = _xfer(bytes([0x03, 0, 0, 0]), len(data))
            assert bytes(back) == data, "flash verify failed"
        print("programmed", len(data), "bytes")
    finally:
        _bus_release()


# --------------------------------------------------------------- inference
def start(clock_hz=20_000_000):
    """Reset the memories and the design (position back to 0), start its clock."""
    _bus_take()
    try:
        _memory_reset()
    finally:
        _bus_release()
    tt.mode = RPMode.ASIC_RP_CONTROL
    tt.shuttle.tt_um_mmzarif_streamformer.enable()
    tt.ui_in.value = 0
    tt.reset_project(True)
    tt.clock_project_PWM(clock_hz)
    time.sleep_ms(1)
    tt.reset_project(False)


def step(tok):
    while not tt.uo_out[7]:
        pass
    tt.ui_in.value = tok & 0x7F
    tt.ui_in.value = 0x80 | (tok & 0x7F)
    while tt.uo_out[7]:
        pass
    while not tt.uo_out[7]:
        pass
    tt.ui_in.value = tok & 0x7F
    return tt.uo_out.value & 0x7F


def run(prompt="ROMEO:\n", n=200, meta="model.json", clock_hz=20_000_000):
    chars = json.load(open(meta))["chars"]
    stoi = {c: i for i, c in enumerate(chars)}
    start(clock_hz)
    out = prompt
    nxt = None
    for ch in prompt:
        nxt = step(stoi[ch])
    k = min(n, 128 - len(prompt))                 # context is 128 positions
    t0 = time.ticks_ms()
    for _ in range(k):
        out += chars[nxt]
        nxt = step(nxt)
    dt = time.ticks_diff(time.ticks_ms(), t0) / 1000
    print(out)
    print("%.0f tok/s" % (k / dt if dt else 0))
    return out
