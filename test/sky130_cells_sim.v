/* Behavioral model of the one Sky130 cell instantiated directly in RTL.
   Used only for RTL simulation; gate-level sim uses the PDK models. */
`default_nettype none
`timescale 1ns / 1ps

module sky130_fd_sc_hd__dlclkp_1 (
    input  wire CLK,
    input  wire GATE,
    output wire GCLK
);
  reg en_l;
  always @(CLK or GATE) if (!CLK) en_l = GATE;
  assign GCLK = CLK & en_l;
endmodule
