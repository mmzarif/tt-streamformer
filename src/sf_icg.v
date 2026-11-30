/*
 * Copyright (c) 2026 Mustahsin Zarif
 * SPDX-License-Identifier: Apache-2.0
 *
 * Integrated clock gate for one buffer word (latch-based, glitch-free).
 * Replaces a 2:1 hold mux on every flop of the word with one ICG cell,
 * roughly 12 um^2 saved per bit on Sky130.
 *
 * RTL simulation uses test/sky130_cells_sim.v (behavioral model of the cell).
 */
`default_nettype none

module sf_icg (
    input  wire clk,
    input  wire en,
    output wire gclk
);
  // The power pins are hooked up by the PnR flow (they only exist in the
  // power-aware cell models the linter reads).
  /* verilator lint_off PINMISSING */
  sky130_fd_sc_hd__dlclkp_1 cg (
      .CLK (clk),
      .GATE(en),
      .GCLK(gclk)
  );
  /* verilator lint_on PINMISSING */
endmodule
