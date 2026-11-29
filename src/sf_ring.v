/*
 * Copyright (c) 2026 Mustahsin Zarif
 * SPDX-License-Identifier: Apache-2.0
 *
 * sf_ring: N-word rotating buffer. Every access reads the head word and pushes
 * either it (read) or a new value (write) into the tail as the ring rotates.
 * All of StreamFormer's buffer accesses are sequential, so this replaces a
 * 16:1 read mux and per-word write decode with plain flops: each word's D input
 * is its neighbour's Q, and one clock gate per ring replaces the hold muxes.
 */
`default_nettype none

module sf_ring #(
    parameter W = 12,
    parameter N = 16
) (
    input  wire         clk,
    input  wire         rot,     // rotate this cycle
    input  wire [W-1:0] tail,    // value entering the tail on rotate
    output wire [W-1:0] head
);
  wire gclk;
  sf_icg icg (.clk(clk), .en(rot), .gclk(gclk));

  reg [W-1:0] w [0:N-1];
  integer i;
  always @(posedge gclk) begin
    for (i = 0; i < N - 1; i = i + 1) w[i] <= w[i + 1];
    w[N - 1] <= tail;
  end
  assign head = w[0];
endmodule
