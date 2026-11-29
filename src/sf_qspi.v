/*
 * Copyright (c) 2026 Mustahsin Zarif
 * SPDX-License-Identifier: Apache-2.0
 *
 * sf_qspi: nibble-stream QSPI master for the TT QSPI Pmod
 * (flash on CS0, PSRAM on CS1).
 *
 * The client asks for one nibble at a time with a nibble address. As long as
 * successive requests are contiguous, on the same device and in the same
 * direction, they stream at one nibble per SCK cycle (SCK = clk/2).
 * Anything else (address jump, device switch, read<->write, PSRAM burst cap)
 * closes the transaction and transparently issues a new command.
 * New transactions must start on a byte boundary (naddr[0] == 0).
 *
 *   Read : 0xEB  cmd x1, addr x4 (6 clk), 6 dummy (2 driven low), data x4
 *   Write: 0x38  cmd x1, addr x4, data x4            (PSRAM only)
 *
 * Read data is sampled "late": on the clk edge that drives SCK low, i.e. just
 * before the memory updates its output, which tolerates pad + clock-to-out
 * delay of up to ~one SCK period.
 */
`default_nettype none

module sf_qspi (
    input  wire        clk,
    input  wire        rst_n,
    // client
    input  wire        req,
    input  wire        dev,     // 0 = flash, 1 = PSRAM
    input  wire        wr,
    input  wire [20:0] naddr,   // nibble address
    input  wire [3:0]  wnib,
    output wire        ack,     // nibble transferred this cycle
    output wire [3:0]  rnib,
    // pins
    input  wire [3:0]  sd_in,
    output reg  [3:0]  sd_out,
    output reg  [3:0]  sd_oe,
    output reg         sck,
    output reg         cs_flash_n,
    output reg         cs_ram_n
);
  localparam ST_IDLE = 3'd0, ST_CMD = 3'd1, ST_ADDR = 3'd2, ST_DUM = 3'd3,
             ST_DATA = 3'd4, ST_GAP = 3'd5;
  localparam [7:0] BURST_MAX = 8'd128;  // PSRAM: keep CS# low < 8 us

  reg [2:0]  st;
  reg [4:0]  cyc;
  reg        cur_dev, cur_wr;
  reg [20:0] nxt;
  reg [7:0]  bcnt;
  reg [3:0]  idle_cnt;

  wire burst_full = cur_dev && (bcnt == BURST_MAX);
  wire match = req && (dev == cur_dev) && (wr == cur_wr) && (naddr == nxt) && !burst_full;

  assign ack  = (st == ST_DATA) && sck;
  assign rnib = sd_in;

  // command bit / address nibble selected by cycle (no shift register)
  wire [7:0]  cmd    = cur_wr ? 8'h38 : 8'hEB;
  wire [23:0] addr24 = {4'd0, nxt[20:1]};      // nxt is stable until DATA
  reg         cmd_bit;
  reg  [3:0]  addr_nib;
  always @(*) begin
    cmd_bit = cmd[3'd7 - cyc[2:0]];
    case (cyc)
      5'd8:    addr_nib = addr24[23:20];
      5'd9:    addr_nib = addr24[19:16];
      5'd10:   addr_nib = addr24[15:12];
      5'd11:   addr_nib = addr24[11:8];
      5'd12:   addr_nib = addr24[7:4];
      default: addr_nib = addr24[3:0];
    endcase
  end

  // pin drive (combinational from state)
  always @(*) begin
    sd_out = 4'b0000;
    sd_oe  = 4'b0000;
    case (st)
      ST_CMD:  begin sd_oe = 4'b0001; sd_out = {3'b000, cmd_bit}; end
      ST_ADDR: begin sd_oe = 4'b1111; sd_out = addr_nib; end
      ST_DUM:  begin sd_oe = (cyc < 5'd16) ? 4'b1111 : 4'b0000; end
      ST_DATA: if (cur_wr) begin sd_oe = 4'b1111; sd_out = wnib; end
      default: ;
    endcase
  end

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= ST_IDLE; sck <= 1'b0; cs_flash_n <= 1'b1; cs_ram_n <= 1'b1;
      cyc <= 5'd0; cur_dev <= 1'b0; cur_wr <= 1'b0;
      nxt <= 21'd0; bcnt <= 8'd0; idle_cnt <= 4'd0;
    end else begin
      case (st)
        ST_IDLE: begin
          sck <= 1'b0;
          if (req) begin
            st         <= ST_CMD;
            cur_dev    <= dev;
            cur_wr     <= wr;
            nxt        <= naddr;
            cyc        <= 5'd0;
            bcnt       <= 8'd0;
            idle_cnt   <= 4'd0;
            cs_flash_n <= dev;
            cs_ram_n   <= ~dev;
          end
        end

        ST_CMD, ST_ADDR, ST_DUM: begin
          if (!sck) sck <= 1'b1;
          else begin
            sck <= 1'b0;
            cyc <= cyc + 5'd1;
            if (cyc == 5'd7) st <= ST_ADDR;
            else if (cyc == 5'd13) st <= cur_wr ? ST_DATA : ST_DUM;
            else if (cyc == 5'd19) st <= ST_DATA;
          end
        end

        ST_DATA: begin
          if (sck) begin
            sck      <= 1'b0;
            nxt      <= nxt + 21'd1;
            bcnt     <= bcnt + 8'd1;
            idle_cnt <= 4'd0;
          end else if (match) begin
            sck <= 1'b1;
          end else if (req || idle_cnt == 4'd15) begin
            st <= ST_GAP;
            cs_flash_n <= 1'b1;
            cs_ram_n   <= 1'b1;
          end else begin
            idle_cnt <= idle_cnt + 4'd1;
          end
        end

        default: begin  // ST_GAP: one clk with CS# high
          st <= ST_IDLE;
          cs_flash_n <= 1'b1;
          cs_ram_n   <= 1'b1;
        end
      endcase
    end
  end

endmodule
