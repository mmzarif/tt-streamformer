`default_nettype none
`timescale 1ns / 1ps

/* Testbench: the design plus a behavioral TT QSPI Pmod (flash + PSRAM A). */
module tb ();

  initial begin
    $dumpfile("tb.fst");
    $dumpvars(0, tb);
    #1;
  end

  reg clk;
  reg rst_n;
  reg ena;
  reg [7:0] ui_in;
  wire [7:0] uio_in;
  wire [7:0] uo_out;
  wire [7:0] uio_out;
  wire [7:0] uio_oe;
`ifdef GL_TEST
  wire VPWR = 1'b1;
  wire VGND = 1'b0;
`endif

  tt_um_mmzarif_streamformer user_project (
`ifdef GL_TEST
      .VPWR(VPWR),
      .VGND(VGND),
`endif
      .ui_in  (ui_in),
      .uo_out (uo_out),
      .uio_in (uio_in),
      .uio_out(uio_out),
      .uio_oe (uio_oe),
      .ena    (ena),
      .clk    (clk),
      .rst_n  (rst_n)
  );

  // ---- TT QSPI Pmod: uio 0 CS0, 1 SD0, 2 SD1, 3 SCK, 4 SD2, 5 SD3, 6 CS1, 7 CS2
  wire       cs_flash_n = uio_oe[0] ? uio_out[0] : 1'b1;
  wire       cs_ram_n   = uio_oe[6] ? uio_out[6] : 1'b1;
  wire       sck        = uio_oe[3] ? uio_out[3] : 1'b0;
  wire [3:0] dut_sd     = {uio_out[5], uio_out[4], uio_out[2], uio_out[1]};
  wire [3:0] dut_oe     = {uio_oe[5], uio_oe[4], uio_oe[2], uio_oe[1]};

  wire [3:0] f_out, r_out;
  wire       f_oe, r_oe;
  wire [3:0] bus;
  genvar g;
  generate
    for (g = 0; g < 4; g = g + 1) begin : g_bus
      assign bus[g] = dut_oe[g] ? dut_sd[g] : f_oe ? f_out[g] : r_oe ? r_out[g] : 1'b1;
    end
  endgenerate

  qspi_mem_model #(.ABITS(16), .WRITABLE(0)) flash (
      .cs_n(cs_flash_n), .sck(sck), .sd_in(bus), .sd_out(f_out), .sd_oe(f_oe));
  qspi_mem_model #(.ABITS(16), .WRITABLE(1), .MAX_CS_LOW_NS(8000)) psram (
      .cs_n(cs_ram_n), .sck(sck), .sd_in(bus), .sd_out(r_out), .sd_oe(r_oe));

  assign uio_in = {uio_out[7:6], bus[3], bus[2], uio_out[3], bus[1], bus[0], uio_out[0]};

  // bus contention check
  integer contention = 0;
  always @(posedge clk) if ((|dut_oe && (f_oe || r_oe)) || (f_oe && r_oe)) contention = contention + 1;

  // flash loader (path relative to simulator cwd)
  reg load_flash = 0;
  always @(posedge load_flash) $readmemh("flash.hex", flash.mem);

endmodule
