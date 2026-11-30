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

  // ------------------------------------------------------------ number formats (see sfmodel.py)
  localparam XB  = 12;              // residual stream x (signed, saturating)
  localparam AB  = 16;              // accumulators (signed, saturating on every add)
  localparam MW  = XB + 8;          // MAC: |logit| <= 2^(XB+6), plus noise < 2^13
  localparam VW  = MW;              // post-scale input (MW >= AB)
  localparam PW  = VW + 5;          // post-scale product incl. rounding term
  localparam AOP = XB;              // MAC operand: x, q (s8) or p / h (u8); needs XB >= 9
  localparam PRW = AOP + 4;         // MAC product
  localparam [5:0] ZS = VW + 4;     // shifts >= ZS always round to 0

  reg [4:0] st;
  reg       start_s, start_q;   // 2-flop sync + edge detect
  reg [6:0] tok, t;

  // header (ALiBi slopes and the noise shift are fixed in hardware)
  reg [3:0] nl, s_emb;
  reg       samp;               // 0 = greedy, 1 = Gumbel-max sampling
  reg [6:0] vocab;
  reg [3:0] sq, sk, sv, so, sf1;
  reg [4:0] sa4, swo4, sf24;    // sa, swo, sf2 + 4 (unit-gain shifts, see pscale)

  // loop state
  reg [3:0]  l;
  reg        h;
  reg [6:0]  r;   // row / vocab index / FFN hidden index
  reg [3:0]  c;   // nibble index
  reg [6:0]  p;   // attention position
  reg [20:0] fptr;
  reg        nret;

  // datapath
  reg signed [MW-1:0] mac;  // logit rows start from the Gumbel noise
  reg signed [MW-1:0] best; // logit (+ Gumbel noise when sampling)
  reg [15:0]        lfsr;
  reg [6:0]         arg;
  reg [15:0]        sum16;  // L1 norm sum, later softmax denominator (time-shared)
  reg [4:0]         ne;     // norm 1/x exponent
  reg [3:0]         nm;     // norm 1/x mantissa (recip() encoding)
  reg signed [11:0] mmax;
  reg [7:0]         pv8;    // softmax prob (attention) / hidden activation (FFN)

  assign ready = (st == S_IDLE);
  assign pos   = t;

  // ------------------------------------------------------------ helpers
  // round-half-up((v * mt) >> s); |v * mt| < 2^(VW+3), so any s >= ZS gives 0.
  // mt is a recip() mantissa, encoded {is16, low3}: 16, or 8 + low3 (9..14), so
  // v*mt = v<<4 or (v<<3) + v*low3. (A plain v >> s is issued as mt = 16, s + 4,
  // which rounds identically.)
  localparam signed [PW-1:0] ONE = 1;
  function automatic signed [PW-1:0] pscale(input signed [VW-1:0] v, input [3:0] mt, input [5:0] shamt);
    reg signed [PW-1:0] pp, vx;
    begin
      vx = {{(PW-VW){v[VW-1]}}, v};
      if (mt[3]) pp = vx <<< 4;
      else       pp = (vx <<< 3) + vx * $signed({1'b0, mt[2:0]});
      if (shamt == 6'd0) pscale = pp;
      else if (shamt >= ZS) pscale = {PW{1'b0}};
      else pscale = (pp + (ONE <<< (shamt - 6'd1))) >>> shamt;
    end
  endfunction

  // saturation bounds, sized to the post-scale width so every compare is signed
  localparam signed [PW-1:0] XMAX = (1 << (XB - 1)) - 1;
  localparam signed [PW-1:0] XMIN = -(1 << (XB - 1));
  localparam signed [PW-1:0] P2047 = 2047, M2048 = -2048, P255 = 255, P127 = 127,
                             M128 = -128, P7 = 7, M8 = -8, Z0 = 0;
  function automatic signed [XB-1:0] satx(input signed [PW-1:0] v);
    satx = (v > XMAX) ? XMAX[XB-1:0] : (v < XMIN) ? XMIN[XB-1:0] : v[XB-1:0];
  endfunction
  function automatic signed [11:0] sat12(input signed [PW-1:0] v);
    sat12 = (v > P2047) ? 12'sd2047 : (v < M2048) ? -12'sd2048 : v[11:0];
  endfunction
  function automatic signed [7:0] sat8(input signed [PW-1:0] v);
    sat8 = (v > P127) ? 8'sd127 : (v < M128) ? -8'sd128 : v[7:0];
  endfunction
  function automatic [3:0] sat4(input signed [PW-1:0] v);
    sat4 = (v > P7) ? 4'd7 : (v < M8) ? 4'h8 : v[3:0];
  endfunction
  function automatic [7:0] relu8(input signed [PW-1:0] v);
    relu8 = (v < Z0) ? 8'd0 : (v > P255) ? 8'd255 : v[7:0];
  endfunction

  // 1/n ~= mant / 2^(e+4); returns {e[3:0], mant} with mant encoded as in pscale
  function automatic [7:0] recip(input [15:0] n_in);
    reg [15:0] n;
    reg [3:0]  e;
    reg [17:0] ext;  // {n[14:0], 000}: ext[k +: 3] = the 3 bits below n[k]
    reg [2:0]  nn;   // the three bits below the leading one
    reg [3:0]  mt;
    integer k;
    begin
      n = (n_in == 16'd0) ? 16'd1 : n_in;
      ext = {n[14:0], 3'b000};
      e = 4'd0;
      nn = 3'd0;
      for (k = 0; k < 16; k = k + 1)
        if (n[k]) begin e = k[3:0]; nn = ext[k +: 3]; end
      case (nn)
        // 16, 14, 13, 12, 11, 10, 9
        3'd0: mt = 4'b1000; 3'd1: mt = 4'b0110; 3'd2: mt = 4'b0101; 3'd3: mt = 4'b0100;
        3'd4: mt = 4'b0011; 3'd5: mt = 4'b0010; default: mt = 4'b0001;
      endcase
      recip = {e, mt};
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
  // x: one 16-word ring. A0 / A1: two 8-word, AB-bit rings that hold, by phase,
  //   QKV write-back : A0[i] = {k0_i, v0_i, k1_i, v1_i}   A1[i] = {q0_i, q1_i}
  //   attention h    : A0[i] = softmax(.)·v accumulator   A1[i] = {q0_i|o0_i, q1_i|o1_i}
  //   Wo             :                                    A1[i] = {o0_i, o1_i}
  //   FFN            : A0[i] = acc_i,  A1[i] = acc_{8+i}
  // (no separate q buffer: q only lives while the accumulators are half used)
  wire signed [XB-1:0] x_rd;
  wire signed [AB-1:0] a0_hd, a1_hd;

  // byte of A1 that holds the current q / attention-output element
  wire        qb_sel = (st == S_WO) ? c[3] : (st == S_QKVWB) ? r[3] : h;
  wire signed [7:0] q_rd = qb_sel ? a1_hd[7:0] : a1_hd[15:8];
  // accumulator ring read in the current state (A1 only for the upper FFN half)
  wire        a_sel = (st == S_FFN2 || st == S_FRES) && c[3];
  wire signed [AB-1:0] a_rd = a_sel ? a1_hd : a0_hd;

  // ------------------------------------------------------------ shared multiplier
  wire signed [3:0] nib = m_rnib;
  wire [4:0] nib4 = {1'b0, m_rnib} + 5'd4;
  reg  signed [AOP-1:0] a_op;
  always @(*) begin
    case (st)
      S_P1, S_P2K, S_WO: a_op = {{(AOP-8){q_rd[7]}}, q_rd};
      S_P2V, S_FFN2:     a_op = {{(AOP-8){1'b0}}, pv8};
      default:           a_op = x_rd;
    endcase
  end
  wire signed [PRW-1:0] prod     = a_op * nib;
  wire signed [MW-1:0]  mac_next = mac + {{(MW-PRW){prod[PRW-1]}}, prod};
  // accumulators: first contribution overwrites (no clear pass), every add saturates
  wire                  a_first  = (st == S_P2V) ? (p == 7'd0) : (r == 7'd0);
  wire signed [AB:0]    a_base   = a_first ? {(AB+1){1'b0}} : {a_rd[AB-1], a_rd};
  wire signed [AB:0]    a_sum    = a_base + {{(AB+1-PRW){prod[PRW-1]}}, prod};   // needs XB < 13
  wire signed [AB-1:0]  acc_next = (a_sum[AB] == a_sum[AB-1]) ? a_sum[AB-1:0] :
                                   {a_sum[AB], {(AB-1){~a_sum[AB]}}};

  // shared reciprocal (L1 norm or softmax denominator)
  wire [7:0] rc = recip(sum16);

  // ------------------------------------------------------------ shared post-scale unit
  wire [3:0] qkv_sh = (r < 7'd16) ? sq : (r < 7'd32) ? sk : sv;
  wire signed [VW-1:0] mac_v = mac;   // VW == MW
  wire signed [VW-1:0] acc_v = {{(VW-AB){a_rd[AB-1]}}, a_rd};
  reg signed [VW-1:0] ps_v;
  reg [3:0]           ps_m;
  reg [5:0]           ps_s;
  always @(*) begin
    ps_v = mac_v; ps_m = 4'b1000; ps_s = {1'b0, sa4};  // default: attention score (x1)
    case (st)
      S_QKVWB: begin ps_m = nm; ps_s = {1'b0, ne} + {2'b0, qkv_sh}; end
      S_FFNH:  begin ps_m = nm; ps_s = {1'b0, ne} + {2'b0, sf1}; end
      S_WOWB:  ps_s = {1'b0, swo4};
      S_ONRM:  begin ps_v = acc_v; ps_m = rc[3:0]; ps_s = {2'b0, rc[7:4]} + {2'b0, so}; end
      S_FRES:  begin ps_v = acc_v; ps_s = {1'b0, sf24}; end
      default: ;
    endcase
  end
  wire signed [PW-1:0] ps    = pscale(ps_v, ps_m, ps_s);
  wire signed [PW-1:0] x_ext = {{(PW-XB){x_rd[XB-1]}}, x_rd};
  wire signed [XB-1:0] x_upd = satx(x_ext + ps);   // residual add

  // ------------------------------------------------------------ attention score / softmax
  // ALiBi: bias = (t - p) << {0, 2}[h]
  wire [6:0]  pdist = t - p;
  wire [8:0]  bias  = h ? {pdist, 2'b00} : {2'b00, pdist};
  wire signed [11:0] s1  = sat12(ps);
  wire signed [13:0] sc1 = {{2{s1[11]}}, s1} - $signed({5'd0, bias});
  wire signed [11:0] sc2 = (sc1 < -14'sd2048) ? -12'sd2048 : sc1[11:0];
  wire [12:0] dexp = $signed({mmax[11], mmax}) - $signed({sc2[11], sc2});
  wire [7:0]  pnew = exp2neg(dexp);

  wire [XB-1:0] xabs = x_rd[XB-1] ? -x_rd : x_rd;

  // ------------------------------------------------------------ on-chip sampling (Gumbel-max)
  // argmax(logit + g), g = round(16 * -ln(-ln U)) << 7, U from a 16-bit LFSR
  wire [15:0] lfsr_nx = {1'b0, lfsr[15:1]} ^ (lfsr[0] ? 16'hB400 : 16'h0000);
  reg signed [6:0] gumbel;
  always @(*) begin
    case (st == S_LOGWB ? lfsr_nx[3:0] : lfsr[3:0])   // noise for the next logit row
      4'd0: gumbel = -7'sd20; 4'd1: gumbel = -7'sd14; 4'd2:  gumbel = -7'sd10; 4'd3:  gumbel = -7'sd7;
      4'd4: gumbel = -7'sd4;  4'd5: gumbel = -7'sd1;  4'd6:  gumbel = 7'sd2;   4'd7:  gumbel = 7'sd4;
      4'd8: gumbel = 7'sd7;   4'd9: gumbel = 7'sd10;  4'd10: gumbel = 7'sd14;  4'd11: gumbel = 7'sd18;
      4'd12: gumbel = 7'sd22; 4'd13: gumbel = 7'sd28; 4'd14: gumbel = 7'sd37;  default: gumbel = 7'sd55;
    endcase
  end
  wire signed [MW-1:0] g_ext = {{(MW-7){gumbel[6]}}, gumbel};
  wire signed [MW-1:0] noise = samp ? (g_ext <<< 7) : 0;

  // ------------------------------------------------------------ memory request
  always @(*) begin
    m_req = 1'b0; m_dev = 1'b0; m_wr = 1'b0; m_addr = fptr; m_wnib = 4'd0;
    case (st)
      S_HDR, S_EMB, S_LHDR, S_QKV, S_WO, S_FFN1, S_FFN2, S_LOG: m_req = 1'b1;
      S_KVW: begin
        m_req = 1'b1; m_dev = 1'b1; m_wr = 1'b1;
        m_addr = {5'd0, l, h, t, c};
        case ({h, c[3]})   // A0 = {k0, v0, k1, v1}
          2'd0:    m_wnib = a0_hd[15:12];
          2'd1:    m_wnib = a0_hd[11:8];
          2'd2:    m_wnib = a0_hd[7:4];
          default: m_wnib = a0_hd[3:0];
        endcase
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
  wire signed [PW-1:0] nib_x = {{(PW-4){nib[3]}}, nib};
  wire signed [PW-1:0] emb_x = nib_x <<< s_emb;
  wire [XB-1:0] x_tail = (st == S_EMB) ? satx(emb_x) :
                         (st == S_WOWB || st == S_FRES) ? x_upd : x_rd;

  wire qkv_q = (st == S_QKVWB) && (r < 7'd16);   // QKV write-back of a q row
  wire ffn_a = (st == S_FFN2 && m_ack) || st == S_FRES;

  wire a0_rot = ((st == S_QKVWB) && !qkv_q) || st == S_ONRM ||
                ((st == S_KVW || st == S_P2V) && m_ack) || (ffn_a && !c[3]);
  wire a1_rot = qkv_q || st == S_ONRM ||
                (((st == S_P1 && !c[3]) || st == S_P2K || st == S_WO) && m_ack) || (ffn_a && c[3]);

  // A0 during QKV write-back: insert the k / v nibble (r = 16..47 -> k0, k1, v0, v1)
  wire [3:0]  kv_n   = sat4(ps);
  wire [1:0]  kv_f   = {r[5], r[3]};   // 00 k0 [15:12], 01 k1 [7:4], 10 v0 [11:8], 11 v1 [3:0]
  wire [15:0] a0_kv  = {kv_f == 2'd0 ? kv_n : a0_hd[15:12],
                        kv_f == 2'd2 ? kv_n : a0_hd[11:8],
                        kv_f == 2'd1 ? kv_n : a0_hd[7:4],
                        kv_f == 2'd3 ? kv_n : a0_hd[3:0]};
  wire [AB-1:0] a0_tail = (st == S_P2V || st == S_FFN2) ? acc_next :
                          (st == S_QKVWB) ? a0_kv : a0_hd;

  // A1: insert q (QKV write-back) or the attention output (ONRM) into its byte
  wire [7:0]  q_new  = sat8(ps);
  wire [15:0] a1_q   = qb_sel ? {a1_hd[15:8], q_new} : {q_new, a1_hd[7:0]};
  wire [AB-1:0] a1_tail = (st == S_FFN2) ? acc_next :
                          (qkv_q || st == S_ONRM) ? a1_q : a1_hd;

  sf_ring #(.W(XB), .N(16)) u_x  (.clk(clk), .rot(x_rot),  .tail(x_tail),  .head(x_rd));
  sf_ring #(.W(AB), .N(8))  u_a0 (.clk(clk), .rot(a0_rot), .tail(a0_tail), .head(a0_hd));
  sf_ring #(.W(AB), .N(8))  u_a1 (.clk(clk), .rot(a1_rot), .tail(a1_tail), .head(a1_hd));

  // ------------------------------------------------------------ sequencer (control, reset)
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= S_IDLE; start_s <= 1'b0; start_q <= 1'b0; t <= 7'd0; tok_out <= 7'd0; tok <= 7'd0;
      l <= 4'd0; h <= 1'b0; r <= 7'd0; c <= 4'd0; p <= 7'd0; nret <= 1'b0; fptr <= 21'd0;
      lfsr <= 16'hACE1; nl <= 4'd1; vocab <= 7'd1;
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
          c <= c + 4'd1;
          fptr <= fptr + 21'd1;
          if (c == 4'd7) begin c <= 4'd0; nret <= 1'b0; st <= S_NORM; end
        end

        S_NORM: begin
          c <= c + 4'd1;
          if (c == 4'd15) st <= S_NORMF;
        end

        S_NORMF: begin
          c <= 4'd0; r <= 7'd0;
          st <= nret ? S_FFN1 : S_QKV;
        end

        S_QKV, S_WO, S_FFN1, S_LOG: if (m_ack) begin
          c <= c + 4'd1;
          fptr <= fptr + 21'd1;
          if (c == 4'd15)
            st <= (st == S_QKV) ? S_QKVWB : (st == S_WO) ? S_WOWB : (st == S_FFN1) ? S_FFNH : S_LOGWB;
        end

        S_QKVWB: begin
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
          p <= 7'd0; c <= 4'd0;
          st <= S_P1;
        end

        S_P1: if (m_ack) begin
          c <= c + 4'd1;
          if (c == 4'd15) begin
            if (p == t) begin p <= 7'd0; st <= S_P2K; end
            else p <= p + 7'd1;
          end
        end

        S_P2K: if (m_ack) begin
          c <= c + 4'd1;
          if (c == 4'd7) st <= S_P2PV;
        end

        S_P2PV: st <= S_P2V;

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
            else begin h <= 1'b0; r <= 7'd0; st <= S_WO; end
          end
        end

        S_WOWB: begin
          r <= r + 7'd1;
          if (r == 7'd15) begin c <= 4'd0; nret <= 1'b1; st <= S_NORM; end
          else st <= S_WO;
        end

        S_FFNH: st <= S_FFN2;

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
              fptr <= 21'd8; r <= 7'd0; st <= S_LOG;
            end else begin
              l <= l + 4'd1; st <= S_LHDR;
            end
          end
        end

        S_LOGWB: begin
          lfsr <= lfsr_nx;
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

  // ------------------------------------------------------------ datapath registers (no reset)
  // Each of these is written before it is read in every token, so they need no
  // reset (and no reset-hold logic). The state they depend on is all reset above.
  always @(posedge clk) begin
    case (st)
      S_HDR: if (m_ack) begin
        case (c[2:0])
          3'd3: s_emb <= m_rnib;
          3'd6: samp <= (m_rnib != 4'd0);
          default: ;
        endcase
      end

      S_LHDR: if (m_ack) begin
        case (c[2:0])
          3'd0: sq <= m_rnib;  3'd1: sk <= m_rnib;  3'd2: sv <= m_rnib;  3'd3: sa4 <= nib4;
          3'd4: so <= m_rnib;  3'd5: swo4 <= nib4; 3'd6: sf1 <= m_rnib; default: sf24 <= nib4;
        endcase
        if (c == 4'd7) sum16 <= 16'd0;
      end

      S_NORM: sum16 <= sum16 + {4'd0, xabs};

      S_NORMF: begin
        ne <= {1'b0, rc[7:4]};
        nm <= rc[3:0];
        mac <= {MW{1'b0}};
      end

      S_QKV, S_P2K, S_WO, S_FFN1, S_LOG: if (m_ack) mac <= mac_next;

      S_QKVWB, S_P2PV, S_WOWB, S_FFNH: mac <= {MW{1'b0}};

      S_ACLR: begin
        mmax <= -12'sd2048; mac <= {MW{1'b0}}; sum16 <= 16'd0;
      end

      S_P1: if (m_ack) begin
        if (!c[3]) mac <= mac_next;
        if (c == 4'd15) begin
          if (sc2 > mmax) mmax <= sc2;
          mac <= {MW{1'b0}};
        end
      end

      S_ONRM: if (c == 4'd7 && h) mac <= {MW{1'b0}};

      S_FRES: if (c == 4'd15 && l == nl - 4'd1) mac <= noise;

      S_LOGWB: begin
        if (r == 7'd0 || mac > best) begin best <= mac; arg <= r; end   // mac = logit + noise
        mac <= noise;
      end

      default: ;
    endcase
    // separate statements so each register's enable stays narrow
    if (st == S_P2PV) begin pv8 <= pnew; sum16 <= sum16 + {8'd0, pnew}; end
    if (st == S_FFNH) pv8 <= relu8(ps);
    if (st == S_WOWB && r == 7'd15) sum16 <= 16'd0;
  end

endmodule
