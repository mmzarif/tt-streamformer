/*
 * Copyright (c) 2026 Mustahsin Zarif
 * SPDX-License-Identifier: Apache-2.0
 *
 * sf_core: weight-streaming transformer engine.
 *
 * Arithmetic is specified by model/sfmodel.py (bit-exact). One 12x4 multiplier
 * is shared by every matmul; the 4-bit operand always comes straight off the
 * QSPI bus (weights from flash, K/V from PSRAM).
 *
 * Flash layout (nibbles, high nibble of each byte first):
 *   0      : header  [n_layers, vocab_hi, vocab_lo, s_emb, alibi0, alibi1, sample, 0]
 *   8      : embedding E[vocab][16] (tied with the output projection)
 *   8+16V  : per layer: shifts[8], Wqkv[48][16], Wo[16][16],
 *            then for j in 0..63: W1[j][0..15], W2[0..15][j]
 * PSRAM layout (nibbles): {layer[3:0], head, pos[6:0], k0..k7, v0..v7}
 */
`default_nettype none

module sf_core (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,      // level; a rising edge starts one token
    input  wire [6:0]  tok_in,
    output reg  [6:0]  tok_out,
    output wire        ready,
    output wire [6:0]  pos,
    // nibble memory port (to sf_qspi)
    output reg         m_req,
    output reg         m_dev,
    output reg         m_wr,
    output reg  [20:0] m_addr,
    output reg  [3:0]  m_wnib,
    input  wire        m_ack,
    input  wire [3:0]  m_rnib
);
  localparam S_IDLE = 5'd0,  S_HDR = 5'd1,   S_EMB = 5'd2,    S_LHDR = 5'd3,
             S_NORM = 5'd4,  S_NORMF = 5'd5, S_QKV = 5'd6,    S_QKVWB = 5'd7,
             S_KVW = 5'd8,   S_ACLR = 5'd9,  S_P1 = 5'd10,    S_P2K = 5'd11,
             S_P2PV = 5'd12, S_P2V = 5'd13,  S_ONRM = 5'd14,  S_WO = 5'd15,
             S_WOWB = 5'd16, S_FFN1 = 5'd17, S_FFNH = 5'd18,  S_FFN2 = 5'd19,
             S_FRES = 5'd20, S_LOG = 5'd21,  S_LOGWB = 5'd22, S_DONE = 5'd23;

  reg [4:0] st;
  reg       start_s, start_q;   // 2-flop sync + edge detect
  reg [6:0] tok, t;

  // header
  reg [3:0] nl, s_emb, al0, al1, samp;
  reg [6:0] vocab;
  reg [3:0] sq, sk, sv, sa, so, swo, sf1, sf2;

  // loop state
  reg [3:0]  l;
  reg        h;
  reg [6:0]  r;   // row / vocab index / FFN hidden index
  reg [3:0]  c;   // nibble index
  reg [6:0]  p;   // attention position
  reg [20:0] fptr;
  reg        nret;

  // datapath
  reg signed [19:0] mac;    // |sum| <= 16*2048*8 = 2^18
  reg signed [21:0] best;   // logit (+ Gumbel noise when sampling)
  reg [15:0]        lfsr;
  reg [6:0]         arg;
  reg [15:0]        sum16;  // L1 norm sum, later softmax denominator (time-shared)
  reg [4:0]         ne;     // norm 1/x exponent
  reg [4:0]         nm;     // norm 1/x mantissa
  reg signed [11:0] mmax;
  reg [7:0]         pv8;    // softmax prob (attention) / hidden activation (FFN)

  // state buffers: one clock-gated word each (see generate block below)
  wire signed [11:0] x  [0:15];
  wire signed [7:0]  q  [0:15];
  wire signed [18:0] acc[0:15];

  assign ready = (st == S_IDLE);
  assign pos   = t;

  // ------------------------------------------------------------ helpers
  // round-half-up((v * mt) >> s); |v * mt| < 2^24 so any s >= 26 gives 0
  function automatic signed [25:0] pscale(input signed [19:0] v, input [4:0] mt, input [5:0] shamt);
    reg signed [25:0] pp;
    begin
      pp = v * $signed({1'b0, mt});
      if (shamt == 6'd0) pscale = pp;
      else if (shamt >= 6'd26) pscale = 26'sd0;
      else pscale = (pp + (26'sd1 <<< (shamt - 6'd1))) >>> shamt;
    end
  endfunction

  function automatic signed [11:0] sat12(input signed [25:0] v);
    sat12 = (v > 26'sd2047) ? 12'sd2047 : (v < -26'sd2048) ? -12'sd2048 : v[11:0];
  endfunction
  function automatic signed [7:0] sat8(input signed [25:0] v);
    sat8 = (v > 26'sd127) ? 8'sd127 : (v < -26'sd128) ? -8'sd128 : v[7:0];
  endfunction
  function automatic [3:0] sat4(input signed [25:0] v);
    sat4 = (v > 26'sd7) ? 4'd7 : (v < -26'sd8) ? 4'h8 : v[3:0];
  endfunction
  function automatic [7:0] relu8(input signed [25:0] v);
    relu8 = (v < 26'sd0) ? 8'd0 : (v > 26'sd255) ? 8'd255 : v[7:0];
  endfunction

  // 1/n ~= mant / 2^(e+4); returns {1'b0, e[3:0], mant[4:0]}
  function automatic [9:0] recip(input [15:0] n_in);
    reg [15:0] n;
    reg [3:0]  e;
    reg [18:0] nn;
    reg [4:0]  mt;
    integer k;
    begin
      n = (n_in == 16'd0) ? 16'd1 : n_in;
      e = 4'd0;
      for (k = 0; k < 16; k = k + 1) if (n[k]) e = k[3:0];
      nn = {n, 3'b000} >> e;
      case (nn[2:0])
        3'd0: mt = 5'd16; 3'd1: mt = 5'd14; 3'd2: mt = 5'd13; 3'd3: mt = 5'd12;
        3'd4: mt = 5'd11; 3'd5: mt = 5'd10; default: mt = 5'd9;
      endcase
      recip = {1'b0, e, mt};
    end
  endfunction

  // 255 * 2^(-d/8)
  function automatic [7:0] exp2neg(input [12:0] d);
    reg [7:0] b;
    begin
      case (d[2:0])
        3'd0: b = 8'd255; 3'd1: b = 8'd234; 3'd2: b = 8'd214; 3'd3: b = 8'd197;
        3'd4: b = 8'd180; 3'd5: b = 8'd165; 3'd6: b = 8'd152; default: b = 8'd139;
      endcase
      exp2neg = (d[12:3] >= 10'd8) ? 8'd0 : (b >> d[5:3]);
    end
  endfunction

  // ------------------------------------------------------------ state buffers (rings)
  // x: one 16-word ring. q and acc: one 8-word ring per head, so a head's
  // slice can be swept repeatedly (once per attention position).
  wire signed [11:0] x_rd;
  wire signed [7:0]  q0_hd, q1_hd;
  wire signed [18:0] a0_hd, a1_hd;

  // which head-ring a q / acc access targets in the current state
  reg q_sel, a_sel;
  always @(*) begin
    case (st)
      S_QKVWB:                  begin q_sel = r[3]; a_sel = r[3]; end
      S_WO, S_FFN2, S_FRES:     begin q_sel = c[3]; a_sel = c[3]; end
      default:                  begin q_sel = h;    a_sel = h;    end
    endcase
  end
  wire signed [7:0]  q_rd = q_sel ? q1_hd : q0_hd;
  wire signed [18:0] a_rd = a_sel ? a1_hd : a0_hd;

  wire [3:0] hc = {h, c[2:0]};

  // ------------------------------------------------------------ shared multiplier
  wire signed [3:0] nib = m_rnib;
  reg  signed [11:0] a_op;
  always @(*) begin
    case (st)
      S_P1, S_P2K, S_WO: a_op = {{4{q_rd[7]}}, q_rd};
      S_P2V, S_FFN2:     a_op = {4'b0, pv8};
      default:           a_op = x_rd;
    endcase
  end
  wire signed [15:0] prod     = a_op * nib;
  wire signed [19:0] mac_next = mac + {{4{prod[15]}}, prod};
  // first contribution overwrites (no separate clear pass)
  wire               a_first  = (st == S_P2V) ? (p == 7'd0) : (r == 7'd0);
  wire signed [18:0] acc_next = (a_first ? 19'sd0 : a_rd) + {{3{prod[15]}}, prod};

  // shared reciprocal (L1 norm or softmax denominator)
  wire [9:0] rc = recip(sum16);

  // ------------------------------------------------------------ shared post-scale unit
  wire [3:0] qkv_sh = (r < 7'd16) ? sq : (r < 7'd32) ? sk : sv;
  reg signed [19:0] ps_v;
  reg [4:0]         ps_m;
  reg [5:0]         ps_s;
  always @(*) begin
    ps_v = mac; ps_m = 5'd1; ps_s = {2'b0, sa};          // default: attention score
    case (st)
      S_QKVWB: begin ps_m = nm; ps_s = {1'b0, ne} + {2'b0, qkv_sh}; end
      S_FFNH:  begin ps_m = nm; ps_s = {1'b0, ne} + {2'b0, sf1}; end
      S_WOWB:  ps_s = {2'b0, swo};
      S_ONRM:  begin ps_v = {a_rd[18], a_rd}; ps_m = rc[4:0]; ps_s = {2'b0, rc[8:5]} + {2'b0, so}; end
      S_FRES:  begin ps_v = {a_rd[18], a_rd}; ps_s = {2'b0, sf2}; end
      default: ;
    endcase
  end
  wire signed [25:0] ps    = pscale(ps_v, ps_m, ps_s);
  wire signed [11:0] x_upd = sat12({{14{x_rd[11]}}, x_rd} + ps);   // residual add

  // ------------------------------------------------------------ attention score / softmax
  wire [3:0]  al_h  = h ? al1 : al0;
  wire [6:0]  pdist = t - p;
  wire [21:0] bias  = {15'd0, pdist} << al_h;
  wire signed [11:0] s1  = sat12(ps);
  wire signed [11:0] sc2 = sat12($signed({{14{s1[11]}}, s1}) - $signed({4'd0, bias}));
  wire [12:0] dexp = $signed({mmax[11], mmax}) - $signed({sc2[11], sc2});
  wire [7:0]  pnew = exp2neg(dexp);

  wire [11:0] xabs = x_rd[11] ? -x_rd : x_rd;

  // ------------------------------------------------------------ on-chip sampling (Gumbel-max)
  // argmax(logit + g), g = round(16 * -ln(-ln U)) << (samp-1), U from a 16-bit LFSR
  reg signed [6:0] gumbel;
  always @(*) begin
    case (lfsr[3:0])
      4'd0: gumbel = -7'sd20; 4'd1: gumbel = -7'sd14; 4'd2:  gumbel = -7'sd10; 4'd3:  gumbel = -7'sd7;
      4'd4: gumbel = -7'sd4;  4'd5: gumbel = -7'sd1;  4'd6:  gumbel = 7'sd2;   4'd7:  gumbel = 7'sd4;
      4'd8: gumbel = 7'sd7;   4'd9: gumbel = 7'sd10;  4'd10: gumbel = 7'sd14;  4'd11: gumbel = 7'sd18;
      4'd12: gumbel = 7'sd22; 4'd13: gumbel = 7'sd28; 4'd14: gumbel = 7'sd37;  default: gumbel = 7'sd55;
    endcase
  end
  wire signed [21:0] noise = (samp == 4'd0) ? 22'sd0 : ($signed({{15{gumbel[6]}}, gumbel}) <<< (samp - 4'd1));
  wire signed [21:0] score = {{2{mac[19]}}, mac} + noise;
  wire [15:0] lfsr_nx = {1'b0, lfsr[15:1]} ^ (lfsr[0] ? 16'hB400 : 16'h0000);

  // ------------------------------------------------------------ memory request
  always @(*) begin
    m_req = 1'b0; m_dev = 1'b0; m_wr = 1'b0; m_addr = fptr; m_wnib = 4'd0;
    case (st)
      S_HDR, S_EMB, S_LHDR, S_QKV, S_WO, S_FFN1, S_FFN2, S_LOG: m_req = 1'b1;
      S_KVW: begin
        m_req = 1'b1; m_dev = 1'b1; m_wr = 1'b1;
        m_addr = {5'd0, l, h, t, c};
        m_wnib = c[3] ? a_rd[7:4] : a_rd[3:0];
      end
      S_P1, S_P2K, S_P2V: begin
        m_req = 1'b1; m_dev = 1'b1;
        m_addr = {5'd0, l, h, p, c};
      end
      default: ;
    endcase
  end

  // ------------------------------------------------------------ ring control
  // Rotations per phase are always a multiple of the ring length, so every ring
  // is back at word 0 whenever a new phase starts.
  wire x_rot = ((st == S_EMB || st == S_QKV || st == S_FFN1 || st == S_LOG) && m_ack) ||
               st == S_NORM || st == S_WOWB || st == S_FRES;
  wire [11:0] x_tail = (st == S_EMB) ? sat12($signed({{22{nib[3]}}, nib}) <<< s_emb) :
                       (st == S_WOWB || st == S_FRES) ? x_upd : x_rd;

  wire q_acc = (st == S_QKVWB && r < 7'd16) || st == S_ONRM ||
               (((st == S_P1 && !c[3]) || st == S_P2K || st == S_WO) && m_ack);
  wire q_wr  = st == S_QKVWB || st == S_ONRM;
  wire [7:0] q_tail = q_wr ? sat8(ps) : q_rd;

  wire a_acc = (st == S_QKVWB && r >= 7'd16) || st == S_ONRM || st == S_FRES ||
               ((st == S_KVW || st == S_P2V || st == S_FFN2) && m_ack);
  wire [18:0] a_tail = (st == S_P2V || st == S_FFN2) ? acc_next :
                       (st != S_QKVWB) ? a_rd :
                       (r < 7'd32)     ? {15'd0, sat4(ps)} : {11'd0, sat4(ps), a_rd[3:0]};

  sf_ring #(.W(12), .N(16)) u_x  (.clk(clk), .rot(x_rot),           .tail(x_tail), .head(x_rd));
  sf_ring #(.W(8),  .N(8))  u_q0 (.clk(clk), .rot(q_acc && !q_sel), .tail(q_tail), .head(q0_hd));
  sf_ring #(.W(8),  .N(8))  u_q1 (.clk(clk), .rot(q_acc &&  q_sel), .tail(q_tail), .head(q1_hd));
  sf_ring #(.W(19), .N(8))  u_a0 (.clk(clk), .rot(a_acc && !a_sel), .tail(a_tail), .head(a0_hd));
  sf_ring #(.W(19), .N(8))  u_a1 (.clk(clk), .rot(a_acc &&  a_sel), .tail(a_tail), .head(a1_hd));

  // ------------------------------------------------------------ sequencer
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      // Everything outside the rings is reset: gate-level X-pessimism would otherwise
      // let an uninitialised datapath register poison the control logic.
      st <= S_IDLE; start_s <= 1'b0; start_q <= 1'b0; t <= 7'd0; tok_out <= 7'd0; tok <= 7'd0;
      l <= 4'd0; h <= 1'b0; r <= 7'd0; c <= 4'd0; p <= 7'd0; nret <= 1'b0; fptr <= 21'd0;
      lfsr <= 16'hACE1;
      nl <= 4'd1; vocab <= 7'd1; s_emb <= 4'd0; al0 <= 4'd0; al1 <= 4'd0; samp <= 4'd0;
      sq <= 4'd0; sk <= 4'd0; sv <= 4'd0; sa <= 4'd0; so <= 4'd0; swo <= 4'd0; sf1 <= 4'd0; sf2 <= 4'd0;
      mac <= 20'sd0; best <= 22'sd0; arg <= 7'd0; sum16 <= 16'd0; ne <= 5'd0; nm <= 5'd0;
      mmax <= -12'sd2048; pv8 <= 8'd0;
    end else begin
      start_s <= start;
      start_q <= start_s;
      case (st)
        S_IDLE: if (start_s && !start_q) begin
          tok <= tok_in; fptr <= 21'd0; c <= 4'd0; st <= S_HDR;
        end

        S_HDR: if (m_ack) begin
          case (c[2:0])
            3'd0: nl <= m_rnib;
            3'd1: vocab[6:4] <= m_rnib[2:0];
            3'd2: vocab[3:0] <= m_rnib;
            3'd3: s_emb <= m_rnib;
            3'd4: al0 <= m_rnib;
            3'd5: al1 <= m_rnib;
            3'd6: samp <= m_rnib;
            default: ;
          endcase
          c <= c + 4'd1;
          fptr <= fptr + 21'd1;
          if (c == 4'd7) begin
            c <= 4'd0;
            fptr <= 21'd8 + {10'd0, tok, 4'd0};
            st <= S_EMB;
          end
        end

        S_EMB: if (m_ack) begin
          c <= c + 4'd1;
          fptr <= fptr + 21'd1;
          if (c == 4'd15) begin
            fptr <= 21'd8 + {10'd0, vocab, 4'd0};
            l <= 4'd0;
            st <= S_LHDR;
          end
        end

        S_LHDR: if (m_ack) begin
          case (c[2:0])
            3'd0: sq <= m_rnib;  3'd1: sk <= m_rnib;  3'd2: sv <= m_rnib;  3'd3: sa <= m_rnib;
            3'd4: so <= m_rnib;  3'd5: swo <= m_rnib; 3'd6: sf1 <= m_rnib; default: sf2 <= m_rnib;
          endcase
          c <= c + 4'd1;
          fptr <= fptr + 21'd1;
          if (c == 4'd7) begin
            c <= 4'd0; sum16 <= 16'd0; nret <= 1'b0; st <= S_NORM;
          end
        end

        S_NORM: begin
          sum16 <= sum16 + {4'd0, xabs};
          c <= c + 4'd1;
          if (c == 4'd15) st <= S_NORMF;
        end

        S_NORMF: begin
          ne <= {1'b0, rc[8:5]};
          nm <= rc[4:0];
          c <= 4'd0; r <= 7'd0; mac <= 20'sd0;
          st <= nret ? S_FFN1 : S_QKV;
        end

        S_QKV: if (m_ack) begin
          mac <= mac_next;
          c <= c + 4'd1;
          fptr <= fptr + 21'd1;
          if (c == 4'd15) st <= S_QKVWB;
        end

        S_QKVWB: begin
          mac <= 20'sd0;
          r <= r + 7'd1;
          if (r == 7'd47) begin h <= 1'b0; c <= 4'd0; st <= S_KVW; end
          else st <= S_QKV;
        end

        S_KVW: if (m_ack) begin
          c <= c + 4'd1;
          if (c == 4'd15) begin
            if (h) begin h <= 1'b0; st <= S_ACLR; end
            else h <= 1'b1;
          end
        end

        S_ACLR: begin
          mmax <= -12'sd2048; p <= 7'd0; c <= 4'd0; mac <= 20'sd0; sum16 <= 16'd0;
          st <= S_P1;
        end

        S_P1: if (m_ack) begin
          if (!c[3]) mac <= mac_next;
          c <= c + 4'd1;
          if (c == 4'd15) begin
            if (sc2 > mmax) mmax <= sc2;
            mac <= 20'sd0;
            if (p == t) begin p <= 7'd0; st <= S_P2K; end
            else p <= p + 7'd1;
          end
        end

        S_P2K: if (m_ack) begin
          mac <= mac_next;
          c <= c + 4'd1;
          if (c == 4'd7) st <= S_P2PV;
        end

        S_P2PV: begin
          pv8 <= pnew;
          sum16 <= sum16 + {8'd0, pnew};
          mac <= 20'sd0;
          st <= S_P2V;
        end

        S_P2V: if (m_ack) begin
          c <= c + 4'd1;
          if (c == 4'd15) begin
            if (p == t) begin c <= 4'd0; st <= S_ONRM; end
            else begin p <= p + 7'd1; st <= S_P2K; end
          end
        end

        S_ONRM: begin
          c <= c + 4'd1;
          if (c == 4'd7) begin
            c <= 4'd0;
            if (!h) begin h <= 1'b1; st <= S_ACLR; end
            else begin h <= 1'b0; r <= 7'd0; mac <= 20'sd0; st <= S_WO; end
          end
        end

        S_WO: if (m_ack) begin
          mac <= mac_next;
          c <= c + 4'd1;
          fptr <= fptr + 21'd1;
          if (c == 4'd15) st <= S_WOWB;
        end

        S_WOWB: begin
          mac <= 20'sd0;
          r <= r + 7'd1;
          if (r == 7'd15) begin c <= 4'd0; sum16 <= 16'd0; nret <= 1'b1; st <= S_NORM; end
          else st <= S_WO;
        end

        S_FFN1: if (m_ack) begin
          mac <= mac_next;
          c <= c + 4'd1;
          fptr <= fptr + 21'd1;
          if (c == 4'd15) st <= S_FFNH;
        end

        S_FFNH: begin
          pv8 <= relu8(ps);
          mac <= 20'sd0;
          st <= S_FFN2;
        end

        S_FFN2: if (m_ack) begin
          c <= c + 4'd1;
          fptr <= fptr + 21'd1;
          if (c == 4'd15) begin
            if (r == 7'd63) st <= S_FRES;
            else begin r <= r + 7'd1; st <= S_FFN1; end
          end
        end

        S_FRES: begin
          c <= c + 4'd1;
          if (c == 4'd15) begin
            if (l == nl - 4'd1) begin
              fptr <= 21'd8; r <= 7'd0; mac <= 20'sd0; st <= S_LOG;
            end else begin
              l <= l + 4'd1; st <= S_LHDR;
            end
          end
        end

        S_LOG: if (m_ack) begin
          mac <= mac_next;
          c <= c + 4'd1;
          fptr <= fptr + 21'd1;
          if (c == 4'd15) st <= S_LOGWB;
        end

        S_LOGWB: begin
          if (r == 7'd0 || score > best) begin best <= score; arg <= r; end
          lfsr <= lfsr_nx;
          mac <= 20'sd0;
          r <= r + 7'd1;
          if (r == vocab - 7'd1) st <= S_DONE;
          else st <= S_LOG;
        end

        default: begin  // S_DONE
          tok_out <= arg;
          t <= t + 7'd1;
          st <= S_IDLE;
        end
      endcase
    end
  end

endmodule
