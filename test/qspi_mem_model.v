/*
 * Behavioral QSPI memory (W25Q-style flash / APS6404-style PSRAM subset).
 * Supports 0xEB quad read (6 dummy cycles) and 0x38 quad write.
 * Samples on SCK rising, drives read data after SCK falling (+1 ns).
 */
`default_nettype none
`timescale 1ns / 1ps

module qspi_mem_model #(
    parameter ABITS = 16,
    parameter WRITABLE = 0,
    parameter MAX_CS_LOW_NS = 0   // 0 = unchecked; PSRAM tCEM = 8000
) (
    input  wire       cs_n,
    input  wire       sck,
    input  wire [3:0] sd_in,
    output reg  [3:0] sd_out,
    output reg        sd_oe
);
  reg [7:0] mem[0:(1<<ABITS)-1];
  reg [7:0] cmd;
  reg [23:0] addr;
  integer cyc;
  integer errors = 0;
  time cs_fall;

  initial begin sd_oe = 0; sd_out = 0; end

  always @(negedge cs_n) begin
    cyc = 0; cmd = 0; addr = 0; cs_fall = $time;
  end

  always @(posedge cs_n) begin
    sd_oe <= 0;
    if (MAX_CS_LOW_NS != 0 && ($time - cs_fall) > MAX_CS_LOW_NS) begin
      errors = errors + 1;
      $display("ERROR %m: CS# low for %0t ns", $time - cs_fall);
    end
  end

  always @(posedge sck) if (!cs_n) begin
    if (cyc < 8) cmd = {cmd[6:0], sd_in[0]};
    else if (cyc < 14) addr = {addr[19:0], sd_in};
    else if (cmd == 8'h38) begin
      if (!WRITABLE) begin errors = errors + 1; $display("ERROR %m: write to ROM"); end
      else begin
        if (((cyc - 14) % 2) == 0)
          mem[(addr + (cyc - 14) / 2) & ((1<<ABITS)-1)][7:4] = sd_in;
        else
          mem[(addr + (cyc - 14) / 2) & ((1<<ABITS)-1)][3:0] = sd_in;
      end
    end
    if (cyc == 7 && !(cmd == 8'hEB || cmd == 8'h38)) begin
      errors = errors + 1; $display("ERROR %m: bad cmd %h", cmd);
    end
    cyc = cyc + 1;
  end

  always @(negedge sck) if (!cs_n && cmd == 8'hEB && cyc >= 20) begin
    #1;
    sd_oe = 1;
    if (((cyc - 20) % 2) == 0) sd_out = mem[(addr + (cyc - 20) / 2) & ((1<<ABITS)-1)][7:4];
    else                       sd_out = mem[(addr + (cyc - 20) / 2) & ((1<<ABITS)-1)][3:0];
  end
endmodule
