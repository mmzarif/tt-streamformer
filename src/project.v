/*
 * Copyright (c) 2026 Mustahsin Zarif
 * SPDX-License-Identifier: Apache-2.0
 *
 * StreamFormer: a weight-streaming transformer inference engine.
 * Weights live in QSPI flash, the KV cache in QSPI PSRAM (TT QSPI Pmod on uio).
 */
`default_nettype none

module tt_um_mmzarif_streamformer (
    input  wire [7:0] ui_in,    // [6:0] token in, [7] start (rising edge)
    output wire [7:0] uo_out,   // [6:0] predicted next token, [7] ready
    input  wire [7:0] uio_in,
    output wire [7:0] uio_out,
    output wire [7:0] uio_oe,
    input  wire       ena,
    input  wire       clk,
    input  wire       rst_n
);
  wire        m_req, m_dev, m_wr, m_ack;
  wire [20:0] m_addr;
  wire [3:0]  m_wnib, m_rnib;
  wire [6:0]  tok_out, pos;
  wire        ready;

  wire [3:0] sd_out, sd_oe;
  wire       sck, cs_flash_n, cs_ram_n;

  sf_core core (
      .clk(clk), .rst_n(rst_n),
      .start(ui_in[7]), .tok_in(ui_in[6:0]),
      .tok_out(tok_out), .ready(ready), .pos(pos),
      .m_req(m_req), .m_dev(m_dev), .m_wr(m_wr), .m_addr(m_addr),
      .m_wnib(m_wnib), .m_ack(m_ack), .m_rnib(m_rnib)
  );

  // TT QSPI Pmod pinout: 0 CS0(flash) 1 SD0 2 SD1 3 SCK 4 SD2 5 SD3 6 CS1(RAM A) 7 CS2(RAM B)
  sf_qspi qspi (
      .clk(clk), .rst_n(rst_n),
      .req(m_req), .dev(m_dev), .wr(m_wr), .naddr(m_addr), .wnib(m_wnib),
      .ack(m_ack), .rnib(m_rnib),
      .sd_in({uio_in[5], uio_in[4], uio_in[2], uio_in[1]}),
      .sd_out(sd_out), .sd_oe(sd_oe), .sck(sck),
      .cs_flash_n(cs_flash_n), .cs_ram_n(cs_ram_n)
  );

  // While rst_n is low the whole QSPI bus is released (all inputs), so the
  // demo board's RP2040 can program the weight flash through the same pins.
  assign uio_out = {1'b1, cs_ram_n, sd_out[3], sd_out[2], sck, sd_out[1], sd_out[0], cs_flash_n};
  assign uio_oe  = rst_n ? {1'b1, 1'b1, sd_oe[3], sd_oe[2], 1'b1, sd_oe[1], sd_oe[0], 1'b1} : 8'h00;

  assign uo_out = {ready, tok_out};

  // uio[0,3,6,7] are outputs only (CS# / SCK); their input buffers are unused
  wire _unused = &{ena, pos, uio_in[7:6], uio_in[3], uio_in[0], 1'b0};

endmodule
