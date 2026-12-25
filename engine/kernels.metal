// goc-infer's kernels.
//
// Weights stay in the GGUF layout and are read in place. Every kernel binds
// its buffers first and an array of ints ("a") last.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#define UNROLL _Pragma("clang loop unroll(full)")

// ---- weight formats ----------------------------------------------------------
//
// Two views of a row of weights:
//   load + dot   the weights one lane takes of a block, for mat-vec. The 32
//                lanes of a simdgroup take STEP blocks of SPAN weights at a
//                time, so that a lane unpacks few scales for many weights;
//   deq16        16 consecutive weights, for everything else.

inline float4 nib4(uint w) { return float4(as_type<uchar4>(w & 0x0f0f0f0fu)); }

// The scale and min of 32-weight block b of a q4_k superblock.
inline float2 q4k_scale(device const uchar * s, short b) {
    const short j = b & 3;
    const uchar a = s[j], m = s[4 + j], c = s[8 + j];
    return b < 4 ? float2(a & 63, m & 63)
                 : float2((c & 15) | ((a >> 6) << 4), (c >> 4) | ((m >> 6) << 4));
}

// E2M1 nibbles as half bits: exact, 2^-14 too small.
inline half4 e2m1(uint w) {
    const ushort4 c = ushort4(as_type<uchar4>(w & 0x0f0f0f0fu));
    return as_type<half4>(ushort4(((c & 8) << 12) | ((c & 7) << 9)));
}
// UE4M3 as half bits: exact, 2^-8 too small.
inline half ue4m3(uchar s) { return as_type<half>(ushort(ushort(s & 0x7f) << 7)); }
constant float NV = 16384.0f * 256.0f;

struct Q4K {
    static constexpr constant int SPAN = 256, BYTES = 144, STEP = 4;
    // One of 8 lanes: 16 bytes, so 16 weights of each of two 32-weight blocks.
    struct X { float4x4 lo, hi; float sl, sh; };
    static X load(device const float * x, short j) {
        device const packed_float4 * p = (device const packed_float4 *)(x + (j >> 1) * 64 + (j & 1) * 16);
        X r;
        r.lo = float4x4(p[0], p[1], p[2], p[3]);
        r.hi = float4x4(p[8], p[9], p[10], p[11]);
        r.sl = dot(r.lo[0] + r.lo[1] + r.lo[2] + r.lo[3], float4(1));
        r.sh = dot(r.hi[0] + r.hi[1] + r.hi[2] + r.hi[3], float4(1));
        return r;
    }
    static float dot(float4 a, float4 b) { return metal::dot(a, b); }
    static float dot(device const uchar * b, short j, thread const X & x) {
        const uint4 w = *(device const uint4 *)(b + 16 + j * 16);
        // The header: two halves, then the packed scales, read as words.
        const uint4 hd = *(device const uint4 *)b;
        const short g = j >> 1, k = (g & 1) * 16;
        const uint a = hd.y >> k, m = hd.z >> k, c = hd.w >> k;
        float4 sm; // scale lo, scale hi, min lo, min hi
        if (g < 2) sm = float4(a & 63, (a >> 8) & 63, m & 63, (m >> 8) & 63);
        else sm = float4((c & 15) | ((a >> 2) & 48), ((c >> 8) & 15) | ((a >> 10) & 48),
                         ((c >> 4) & 15) | ((m >> 2) & 48), ((c >> 12) & 15) | ((m >> 10) & 48));
        const float2 d = float2(as_type<half2>(hd.x));
        const uint4 l = w & 0x0f0f0f0fu, h = (w >> 4) & 0x0f0f0f0fu;
        const float dl = dot(float4(as_type<uchar4>(l.x)), x.lo[0]) + dot(float4(as_type<uchar4>(l.y)), x.lo[1])
                       + dot(float4(as_type<uchar4>(l.z)), x.lo[2]) + dot(float4(as_type<uchar4>(l.w)), x.lo[3]);
        const float dh = dot(float4(as_type<uchar4>(h.x)), x.hi[0]) + dot(float4(as_type<uchar4>(h.y)), x.hi[1])
                       + dot(float4(as_type<uchar4>(h.z)), x.hi[2]) + dot(float4(as_type<uchar4>(h.w)), x.hi[3]);
        return d.x * (sm.x * dl + sm.y * dh) - d.y * (sm.z * x.sl + sm.w * x.sh);
    }
    static float4x4 deq16(device const uchar * row, int k) {
        device const uchar * b = row + (k >> 8) * 144;
        const short in = k & 255;
        const float2 s = q4k_scale(b + 4, in >> 5);
        const half2 d = *(device const half2 *)b;
        const uint4 w = *(device const packed_uint4 *)(b + 16 + (in >> 6) * 32 + (in & 31)) >> ((in >> 5 & 1) * 4);
        const float sc = float(d.x) * s.x, mn = float(d.y) * s.y;
        return float4x4(nib4(w.x)*sc - mn, nib4(w.y)*sc - mn, nib4(w.z)*sc - mn, nib4(w.w)*sc - mn);
    }
};

inline uint rd32(device const uchar * p) { return as_type<uint>(*(device const packed_ushort2 *)p); }

struct Q6K {
    static constexpr constant int SPAN = 256, BYTES = 210, STEP = 2;
    // One of 16 lanes: 8 bytes, so 8 weights of each of two 16-weight blocks.
    struct X { float2x4 lo, hi; };
    static X load(device const float * x, short j) {
        device const packed_float4 * p = (device const packed_float4 *)(x + (j >> 3) * 128 + (j & 7) * 8);
        X r;
        r.lo = float2x4(p[0], p[1]);
        r.hi = float2x4(p[16], p[17]);
        return r;
    }
    static float dot(device const uchar * b, short j, thread const X & x) {
        const short h = j >> 3, i = j & 7;
        const uint2 w = uint2(rd32(b + j * 8), rd32(b + j * 8 + 4));
        device const uchar * qh = b + 128 + h * 32 + (i & 3) * 8;
        const uint2 q = uint2(rd32(qh), rd32(qh + 4)) >> (2 * (i >> 2));
        device const char * sc = (device const char *)(b + 192) + h * 8 + (i >> 1);
        const float d = float(*(device const half *)(b + 208));
        const uint2 l = (w & 0x0f0f0f0fu) | ((q & 0x03030303u) << 4);
        const uint2 g = ((w >> 4) & 0x0f0f0f0fu) | (q & 0x30303030u);
        const float dl = metal::dot(float4(as_type<uchar4>(l.x)) - 32.0f, x.lo[0]) + metal::dot(float4(as_type<uchar4>(l.y)) - 32.0f, x.lo[1]);
        const float dh = metal::dot(float4(as_type<uchar4>(g.x)) - 32.0f, x.hi[0]) + metal::dot(float4(as_type<uchar4>(g.y)) - 32.0f, x.hi[1]);
        return d * (float(sc[0]) * dl + float(sc[4]) * dh);
    }
    static float4x4 deq16(device const uchar * row, int k) {
        device const uchar * b = row + (k >> 8) * 210;
        const short in = k & 255, h = in >> 7, r = in & 127;
        const float sc = float(*(device const half *)(b + 208)) * float(((device const char *)(b + 192))[in >> 4]);
        device const uchar * ql = b + h * 64 + (r & 63);
        device const uchar * qh = b + 128 + h * 32 + (r & 31);
        const short nl = (r >> 6) * 4, nh = (r >> 5) * 2;
        float4x4 m;
        UNROLL for (short i = 0; i < 4; i++) {
            const uint w = (rd32(ql + 4*i) >> nl) & 0x0f0f0f0fu;
            const uint q = (rd32(qh + 4*i) >> nh) & 0x03030303u;
            m[i] = (float4(as_type<uchar4>(w | (q << 4))) - 32.0f) * sc;
        }
        return m;
    }
};

struct NVF {
    static constexpr constant int SPAN = 64, BYTES = 36, STEP = 16;
    // One of 2 lanes: 16 bytes, two 16-weight groups with a scale each.
    struct X { float4 a[8]; };
    static X load(device const float * x, short j) {
        device const packed_float4 * p = (device const packed_float4 *)(x + j * 32);
        X r;
        UNROLL for (short i = 0; i < 8; i++) r.a[i] = p[i];
        return r;
    }
    static float dot(device const uchar * b, short j, thread const X & x) {
        const packed_uint4 w = *(device const packed_uint4 *)(b + 4 + j * 16);
        const float d0 = metal::dot(float4(e2m1(w[0])), x.a[0]) + metal::dot(float4(e2m1(w[1])), x.a[1])
                       + metal::dot(float4(e2m1(w[0] >> 4)), x.a[2]) + metal::dot(float4(e2m1(w[1] >> 4)), x.a[3]);
        const float d1 = metal::dot(float4(e2m1(w[2])), x.a[4]) + metal::dot(float4(e2m1(w[3])), x.a[5])
                       + metal::dot(float4(e2m1(w[2] >> 4)), x.a[6]) + metal::dot(float4(e2m1(w[3] >> 4)), x.a[7]);
        return NV * (float(ue4m3(b[2*j])) * d0 + float(ue4m3(b[2*j + 1])) * d1);
    }
    static float4x4 deq16(device const uchar * row, int k) {
        device const uchar * b = row + (k >> 6) * 36;
        const short s = (k & 63) >> 4;
        const uint2 w = *(device const packed_uint2 *)(b + 4 + s * 8);
        const float d = NV * float(ue4m3(b[s]));
        return float4x4(float4(e2m1(w.x))*d, float4(e2m1(w.y))*d, float4(e2m1(w.x >> 4))*d, float4(e2m1(w.y >> 4))*d);
    }
};

struct Q80 {
    static constexpr constant int SPAN = 32, BYTES = 34, STEP = 16;
    // One of 2 lanes: 16 weights.
    struct X { float4x4 a; };
    static X load(device const float * x, short j) {
        device const packed_float4 * p = (device const packed_float4 *)(x + j * 16);
        X r;
        r.a = float4x4(p[0], p[1], p[2], p[3]);
        return r;
    }
    static float dot(device const uchar * b, short j, thread const X & x) {
        device const packed_char4 * w = (device const packed_char4 *)(b + 2 + j * 16);
        return float(*(device const half *)b) * (metal::dot(float4(char4(w[0])), x.a[0]) + metal::dot(float4(char4(w[1])), x.a[1])
             + metal::dot(float4(char4(w[2])), x.a[2]) + metal::dot(float4(char4(w[3])), x.a[3]));
    }
    static float4x4 deq16(device const uchar * row, int k) {
        device const uchar * b = row + (k >> 5) * 34;
        const float d = float(*(device const half *)b);
        float4x4 m;
        UNROLL for (short i = 0; i < 4; i++) m[i] = float4(as_type<char4>(rd32(b + 2 + (k & 31) + 4*i))) * d;
        return m;
    }
};

struct F16 {
    static constexpr constant int SPAN = 16, BYTES = 32, STEP = 32;
    struct X { float4x4 a; };
    static X load(device const float * x, short j) {
        device const packed_float4 * p = (device const packed_float4 *)x;
        X r;
        r.a = float4x4(p[0], p[1], p[2], p[3]);
        return r;
    }
    static float dot(device const uchar * b, short j, thread const X & x) {
        device const half4 * w = (device const half4 *)b;
        return metal::dot(float4(w[0]), x.a[0]) + metal::dot(float4(w[1]), x.a[1]) + metal::dot(float4(w[2]), x.a[2]) + metal::dot(float4(w[3]), x.a[3]);
    }
    static float4x4 deq16(device const uchar * row, int k) {
        device const packed_half4 * w = (device const packed_half4 *)row + k / 4;
        return float4x4(float4(half4(w[0])), float4(half4(w[1])), float4(half4(w[2])), float4(half4(w[3])));
    }
};

struct BF16 {
    static constexpr constant int SPAN = 16, BYTES = 32, STEP = 32;
    using X = F16::X;
    static X load(device const float * x, short j) { return F16::load(x, j); }
    static float4 f4(device const uchar * b, short i) { return float4(as_type<bfloat4>(*(device const ushort4 *)(b + 8*i))); }
    static float dot(device const uchar * b, short j, thread const X & x) {
        return metal::dot(f4(b, 0), x.a[0]) + metal::dot(f4(b, 1), x.a[1]) + metal::dot(f4(b, 2), x.a[2]) + metal::dot(f4(b, 3), x.a[3]);
    }
    static float4x4 deq16(device const uchar * row, int k) {
        row += k * 2;
        return float4x4(f4(row, 0), f4(row, 1), f4(row, 2), f4(row, 3));
    }
};

// ---- mat-vec: y = W x ----------------------------------------------------------
// constants: 0 cols, 1 rows; a[1] as below

constant int FC0 [[function_constant(0)]];
constant int FC1 [[function_constant(1)]];
constant int FC2 [[function_constant(2)]];
constant int FC3 [[function_constant(3)]];
constant int FC4 [[function_constant(4)]];

#ifndef MVR
#define MVR 4
#endif
constant short MV_ROWS = MVR;

template<typename W>
kernel void mv(device const uchar * w [[buffer(0)]],
               device const float * x [[buffer(1)]],
               device       float * y [[buffer(2)]],
               constant int * a       [[buffer(3)]],
               uint tg   [[threadgroup_position_in_grid]],
               ushort sg [[simdgroup_index_in_threadgroup]],
               ushort nsg [[simdgroups_per_threadgroup]],
               ushort lane [[thread_index_in_simdgroup]]) {
    const int stride = FC0 / W::SPAN * W::BYTES;
    const int r0 = (tg * nsg + sg) * MV_ROWS;
    if (r0 >= FC1) return;
    const int first = min(r0, FC1 - MV_ROWS); // the last group overlaps
    w += (long)first * stride;
    constexpr short per = 32 / W::STEP;
    const short j = lane % per;
    float acc[MV_ROWS] = {0};
    for (int sb = lane / per; sb < FC0 / W::SPAN; sb += W::STEP) {
        const typename W::X xs = W::load(x + sb * W::SPAN, j);
        device const uchar * b = w + sb * W::BYTES;
        UNROLL for (short r = 0; r < MV_ROWS; r++) acc[r] += W::dot(b + r * stride, j, xs);
    }
    float out[MV_ROWS];
    UNROLL for (short r = 0; r < MV_ROWS; r++) out[r] = simd_sum(acc[r]);
    if (lane < MV_ROWS) y[first + lane] = out[lane] * as_type<float>(a[1]);
}

#define MV(name, W) template [[host_name("mv_" name)]] kernel void mv<W>(device const uchar *, device const float *, device float *, constant int *, uint, ushort, ushort, ushort);
MV("q4_k", Q4K)
MV("q6_k", Q6K)
MV("nvfp4", NVF)
MV("q8_0", Q80)
MV("f16", F16)
MV("bf16", BF16)

// ---- mat-mat: Y[n][rows] = X[n][cols] W^T, on the neural accelerators ----------
// constants: 0 cols, 1 rows; a[0] = n, a[1] a scale of the whole matrix (float bits)

constant int MM_R = 64, MM_K = 32;

// MM_N rows of X are multiplied at a time: few for the short batches of
// speculative decoding, many for prompts.
template<typename W, int MM_N>
kernel void mm(device const uchar * w [[buffer(0)]],
               device       float * x [[buffer(1)]],
               device       float * y [[buffer(2)]],
               constant int * a       [[buffer(3)]],
               threadgroup half * tile [[threadgroup(0)]],
               uint2 tg [[threadgroup_position_in_grid]],
               ushort t [[thread_index_in_threadgroup]]) {
    const int n = a[0];
    const int stride = FC0 / W::SPAN * W::BYTES;
    const int r0 = tg.y * MM_R, n0 = tg.x * MM_N;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        MM_N, MM_R, MM_K, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    using TA = tensor<threadgroup half, extents<int, MM_K, MM_R>, tensor_inline>;
    using TB = tensor<device float, dextents<int, 2>, tensor_inline>;
    TA wt(tile, extents<int, MM_K, MM_R>());
    auto c = op.template get_destination_cooperative_tensor<TB, TA, float>();
    UNROLL for (ushort i = 0; i < c.get_capacity(); i++) c[i] = 0;

    // 128 threads each decode 16 weights: one of 64 rows, one half of 32 columns.
    const int row = r0 + (t >> 1);
    const int kh = (t & 1) * 16;
    threadgroup half4x4 * out = (threadgroup half4x4 *)(tile + (t >> 1) * MM_K + kh);
    device const uchar * wr = w + (long)min(row, FC1 - 1) * stride;
    for (int k = 0; k < FC0; k += MM_K) {
        *out = half4x4(W::deq16(wr, k + kh));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        TB xt(x + (long)n0 * FC0 + k, dextents<int, 2>(MM_K, n - n0), array<int, 2>({1, FC0}));
        op.run(xt, wt, c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    UNROLL for (ushort i = 0; i < c.get_capacity(); i++) c[i] *= as_type<float>(a[1]);
    tensor<device float, dextents<int, 2>, tensor_inline> yt(
        y + (long)n0 * FC1 + r0, dextents<int, 2>(min(MM_R, FC1 - r0), min(MM_N, n - n0)), array<int, 2>({1, FC1}));
    c.store(yt);
}

#define MM1(name, W, N) template [[host_name("mm" #N "_" name)]] kernel void mm<W, N>(device const uchar *, device float *, device float *, constant int *, threadgroup half *, uint2, ushort);
#define MM(name, W) MM1(name, W, 16) MM1(name, W, 32) MM1(name, W, 64) MM1(name, W, 128)
MM("q4_k", Q4K)
MM("q6_k", Q6K)
MM("nvfp4", NVF)
MM("q8_0", Q80)
MM("f16", F16)
MM("bf16", BF16)

// ---- embedding lookup ----------------------------------------------------------
// constants: 0 cols; a[1] a scale of the whole matrix

template<typename W>
kernel void embed(device const uchar * w [[buffer(0)]],
                  device const int   * tok [[buffer(1)]],
                  device       float * y [[buffer(2)]],
                  constant int * a       [[buffer(3)]],
                  uint2 tg [[threadgroup_position_in_grid]],
                  ushort lane [[thread_index_in_simdgroup]]) {
    const int stride = FC0 / W::SPAN * W::BYTES;
    device const uchar * row = w + (long)tok[tg.y] * stride;
    const int k = (tg.x * 32 + lane) * 16;
    if (k >= FC0) return;
    const float4x4 m = W::deq16(row, k) * as_type<float>(a[1]);
    device packed_float4 * o = (device packed_float4 *)(y + (long)tg.y * FC0 + k);
    UNROLL for (short i = 0; i < 4; i++) o[i] = m[i];
}
#define EMBED(name, W) template [[host_name("embed_" name)]] kernel void embed<W>(device const uchar *, device const int *, device float *, constant int *, uint2, ushort);
EMBED("q4_k", Q4K)
EMBED("q6_k", Q6K)
EMBED("nvfp4", NVF)
EMBED("q8_0", Q80)
EMBED("f16", F16)
EMBED("bf16", BF16)

// ---- normalization ---------------------------------------------------------------
// One threadgroup per token.
// constants: 0 width, 1 mode bits: 1 add y to x first, 2 y is normalized by its
// own weight before that, 4 x starts out normalized without weights (embeddings)
// a[0] eps, a[1] eps of y's norm (float bits)

template<typename F>
inline float sumsq(int n, ushort t, ushort nt, ushort sg, ushort nsg, threadgroup float * part, F get) {
    float s = 0;
    for (int i = t; i < n / 4; i += nt) { const float4 v = get(i); s += dot(v, v); }
    part[sg] = simd_sum(s);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = 0;
    for (ushort i = 0; i < nsg; i++) s += part[i];
    return s;
}

kernel void norm(device       float4 * x  [[buffer(0)]],
                 device const float4 * y  [[buffer(1)]],
                 device       float4 * h  [[buffer(2)]],
                 device const float4 * w  [[buffer(3)]],
                 device const float4 * wy [[buffer(4)]],
                 constant int * a [[buffer(5)]],
                 threadgroup float * part [[threadgroup(0)]],
                 uint tg [[threadgroup_position_in_grid]],
                 ushort t [[thread_index_in_threadgroup]],
                 ushort nt [[threads_per_threadgroup]],
                 ushort sg [[simdgroup_index_in_threadgroup]],
                 ushort nsg [[simdgroups_per_threadgroup]]) {
    const long base = (long)tg * (FC0 / 4);
    x += base; y += base; h += base;
    const float eps = as_type<float>(a[0]);
    if (FC1 & 1) {
        float sy = 1;
        if (FC1 & 2) {
            sy = sumsq(FC0, t, nt, sg, nsg, part, [&](int i) { return y[i]; });
            sy = rsqrt(sy / FC0 + as_type<float>(a[1]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float s = 0;
        for (int i = t; i < FC0 / 4; i += nt) {
            float4 v = y[i];
            if (FC1 & 2) v = v * sy * wy[i];
            v += x[i];
            x[i] = v;
            s += dot(v, v);
        }
        part[sg] = simd_sum(s);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s = 0;
        for (ushort i = 0; i < nsg; i++) s += part[i];
        s = rsqrt(s / FC0 + eps);
        for (int i = t; i < FC0 / 4; i += nt) h[i] = x[i] * s * w[i];
        return;
    }
    float s = sumsq(FC0, t, nt, sg, nsg, part, [&](int i) { return x[i]; });
    s = rsqrt(s / FC0 + eps);
    if (FC1 & 4) {
        float s2 = 0;
        for (int i = t; i < FC0 / 4; i += nt) { const float4 v = x[i] * s; x[i] = v; s2 += dot(v, v); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        part[sg] = simd_sum(s2);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s = 0;
        for (ushort i = 0; i < nsg; i++) s += part[i];
        s = rsqrt(s / FC0 + eps);
    }
    for (int i = t; i < FC0 / 4; i += nt) h[i] = x[i] * s * w[i];
}

// ---- queries and keys: norm, rotate, store ------------------------------------------
// One simdgroup per head and token.
// constants: 0 head size, 1 heads, 2 rope pairs (0: i with i+d/2, 1: 2i with 2i+1),
// 3 where: 0 in place, 1 into the cache; a[0] position of token 0, a[1] eps, a[2] cache length

kernel void qknorm(device       float * q [[buffer(0)]],
                   device const float * w [[buffer(1)]],
                   device const float * freq [[buffer(2)]],
                   device       half  * cache [[buffer(3)]],
                   constant int * a [[buffer(4)]],
                   uint2 tg [[threadgroup_position_in_grid]],
                   ushort lane [[thread_index_in_simdgroup]]) {
    const int d = FC0, half_ = d / 2, per = half_ / 32;
    device float * v = q + ((long)tg.y * FC1 + tg.x) * d;
    const int p1 = FC2 ? 2 : 1, off = FC2 ? 1 : half_;
    float s = 0;
    for (int i = lane * per; i < (lane + 1) * per; i++) { const float2 e(v[i*p1], v[i*p1 + off]); s += dot(e, e); }
    s = rsqrt(simd_sum(s) / d + as_type<float>(a[1]));
    const int pos = a[0] + tg.y;
    device half * c = cache + ((long)tg.x * a[2] + pos) * d;
    for (int i = lane * per; i < (lane + 1) * per; i++) {
        const int i0 = i * p1, i1 = i0 + off;
        const float2 e = float2(v[i0] * w[i0], v[i1] * w[i1]) * s;
        float co; const float si = sincos(pos * freq[i], co);
        const float r0 = e.x * co - e.y * si, r1 = e.x * si + e.y * co;
        if (FC3) { c[i0] = r0; c[i1] = r1; } else { v[i0] = r0; v[i1] = r1; }
    }
}

kernel void vstore(device const float4 * v [[buffer(0)]],
                   device       half4  * cache [[buffer(1)]],
                   constant int * a [[buffer(2)]],
                   uint2 tg [[threadgroup_position_in_grid]],
                   ushort lane [[thread_index_in_simdgroup]]) {
    if (lane >= FC0 / 4) return;
    cache[((long)tg.x * a[2] + a[0] + tg.y) * (FC0/4) + lane] = half4(v[((long)tg.y * FC1 + tg.x) * (FC0/4) + lane]);
}

// ---- attention of single queries -------------------------------------------------------
// One threadgroup per head and token; its simdgroups split the keys and each keeps a
// running softmax, merged at the end.
// constants: 0 head size, 1 heads, 2 key heads, 3 window (0: none), 4 gated
// a[0] position of token 0, a[2] cache length

constant int ATT_SG = 8;

kernel void attn(device const float * q [[buffer(0)]],
                 device const half  * kc [[buffer(1)]],
                 device const half  * vc [[buffer(2)]],
                 device       float * o [[buffer(3)]],
                 device const float * gate [[buffer(4)]],
                 constant int * a [[buffer(5)]],
                 threadgroup float * part [[threadgroup(0)]],
                 uint2 tg [[threadgroup_position_in_grid]],
                 ushort sg [[simdgroup_index_in_threadgroup]],
                 ushort nsg [[simdgroups_per_threadgroup]],
                 ushort lane [[thread_index_in_simdgroup]]) {
    const int d = FC0, per = d / 32;
    const int kh = tg.x / (FC1 / FC2);
    const int pos = a[0] + tg.y;
    const int from = FC3 ? max(0, pos - FC3 + 1) : 0;
    const long at = ((long)tg.y * FC1 + tg.x) * d;
    q += at + lane * per;
    kc += (long)kh * a[2] * d + lane * per;
    vc += (long)kh * a[2] * d + lane * per;
    float4 qv = 0;
    const float scale = rsqrt((float)d);
    for (int i = 0; i < per; i++) qv[i] = q[i] * scale;
    float top = -INFINITY, sum = 0;
    float4 acc = 0;
    for (int i = from + sg; i <= pos; i += nsg) {
        const float4 k = float4(*(device const packed_half4 *)(kc + (long)i * d));
        const float4 v = float4(*(device const packed_half4 *)(vc + (long)i * d));
        const float s = simd_sum(dot(qv, k));
        const float nt = max(top, s);
        const float f = exp(top - nt), e = exp(s - nt);
        top = nt;
        sum = sum * f + e;
        acc = acc * f + v * e;
    }
    // part: per simdgroup its top and sum, then its 128 values
    threadgroup float2 * head = (threadgroup float2 *)part;
    threadgroup float4 * vals = (threadgroup float4 *)(part + 2 * ATT_SG);
    if (lane == 0) head[sg] = float2(top, sum);
    vals[sg * 32 + lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    float best = -INFINITY;
    for (ushort i = 0; i < nsg; i++) best = max(best, head[i].x);
    float total = 0;
    float4 r = 0;
    for (ushort i = 0; i < nsg; i++) {
        const float f = exp(head[i].x - best);
        total += head[i].y * f;
        r += vals[i * 32 + lane] * f;
    }
    r /= total;
    if (FC4) {
        const float4 g = *(device const packed_float4 *)(gate + at + lane * per);
        r /= 1.0f + exp(-g);
    }
    *(device packed_float4 *)(o + at + lane * per) = r;
}

// ---- attention of many queries, on the neural accelerators ------------------------------
// One threadgroup per head and 32 tokens. The keys go by 64 at a time: scores by one
// matmul, a running softmax, values by another. Constants and arguments as attn;
// a[3] is the number of tokens; a[4] says that they all see each other.

constant int AM_Q = 32, AM_K = 64;

kernel void attnm(device const float * q [[buffer(0)]],
                  device half  * kc [[buffer(1)]],
                  device half  * vc [[buffer(2)]],
                  device       float * o [[buffer(3)]],
                  device const float * gate [[buffer(4)]],
                  constant int * a [[buffer(5)]],
                  threadgroup half * mem [[threadgroup(0)]],
                  uint2 tg [[threadgroup_position_in_grid]],
                  ushort sg [[simdgroup_index_in_threadgroup]],
                  ushort t [[thread_index_in_threadgroup]],
                  ushort lane [[thread_index_in_simdgroup]]) {
    using namespace mpp::tensor_ops;
    const int d = FC0, n = a[3], n0 = tg.y * AM_Q;
    const int kh = tg.x / (FC1 / FC2);
    const int p0 = a[0] + n0, end = a[0] + n - 1;
    const int p1 = a[4] ? end : a[0] + min(n, n0 + AM_Q) - 1;
    kc += (long)kh * a[2] * d;
    vc += (long)kh * a[2] * d;
    threadgroup half  * qt = mem;                                          // AM_Q × d
    threadgroup half  * pt = mem + AM_Q * d;                               // AM_Q × AM_K
    threadgroup float * st = (threadgroup float *)(pt + AM_Q * AM_K);      // AM_Q × AM_K
    threadgroup float * top = st + AM_Q * AM_K, * sum = top + AM_Q, * fac = sum + AM_Q;

    for (int i = t; i < AM_Q * d / 4; i += 128) {
        const int r = i / (d / 4), c = i % (d / 4);
        ((threadgroup half4 *)qt)[i] = n0 + r < n
            ? half4(*(device const packed_float4 *)(q + ((long)(n0 + r) * FC1 + tg.x) * d + c * 4)) : half4(0);
    }
    if (t < AM_Q) { top[t] = -INFINITY; sum[t] = 0; }

    constexpr auto ds = matmul2d_descriptor(AM_Q, AM_K, static_cast<int>(dynamic_extent), false, true, true);
    constexpr auto dv = matmul2d_descriptor(AM_Q, 128, AM_K, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<ds, execution_simdgroups<4>> ms;
    matmul2d<dv, execution_simdgroups<4>> mv;
    using TQ = tensor<threadgroup half, dextents<int, 2>, tensor_inline>;
    using TC = tensor<device half, dextents<int, 2>, tensor_inline>;
    TQ qm(qt, dextents<int, 2>(d, AM_Q)), pm(pt, dextents<int, 2>(AM_K, AM_Q));
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> sm(st, dextents<int, 2>(AM_K, AM_Q));
    auto acc = mv.template get_destination_cooperative_tensor<TQ, TC, float>();
    UNROLL for (ushort i = 0; i < acc.get_capacity(); i++) acc[i] = 0;
    const float scale = rsqrt((float)d);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int from = FC3 ? max(0, p0 - FC3 + 1) / AM_K * AM_K : 0;
    for (int k = from; k <= p1; k += AM_K) {
        {
            auto sc = ms.template get_destination_cooperative_tensor<TQ, TC, float>();
            TC km(kc + (long)k * d, dextents<int, 2>(d, AM_K));
            ms.run(qm, km, sc);
            sc.store(sm);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Each simdgroup takes 8 rows, each lane 2 scores of a row.
        UNROLL for (short r = 0; r < AM_Q / 4; r++) {
            const short row = sg * (AM_Q / 4) + r;
            const int pos = p0 + row;
            float2 v = *(threadgroup const float2 *)(st + row * AM_K + lane * 2) * scale;
            const int2 at = k + lane * 2 + int2(0, 1);
            v = select(v, float2(-INFINITY), at > (a[4] ? end : pos));
            if (FC3) v = select(v, float2(-INFINITY), at <= pos - FC3);
            const float old = top[row];
            const float m = max(old, simd_max(max(v.x, v.y)));
            const float2 e = m == -INFINITY ? float2(0) : exp(v - m);
            const float f = old == -INFINITY ? 0.0f : exp(old - m);
            const float s = simd_sum(e.x + e.y);
            *(threadgroup half2 *)(pt + row * AM_K + lane * 2) = half2(e);
            if (lane == 0) { top[row] = m; fac[row] = f; sum[row] = sum[row] * f + s; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (ushort i = 0; i < acc.get_capacity(); i++) acc[i] *= fac[acc.get_multidimensional_index(i)[1]];
        TC vm(vc + (long)k * d, dextents<int, 2>(d, AM_K));
        mv.run(pm, vm, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    UNROLL for (ushort i = 0; i < acc.get_capacity(); i++) {
        const auto ix = acc.get_multidimensional_index(i);
        const int r = ix[1], c = ix[0];
        if (n0 + r >= n || c >= d) continue;
        float v = acc[i] / sum[r];
        const long at = ((long)(n0 + r) * FC1 + tg.x) * d + c;
        if (FC4) v /= 1.0f + exp(-gate[at]);
        o[at] = v;
    }
}

// ---- SwiGLU's product: u = silu(g) * u ---------------------------------------------------
kernel void swiglu(device const float4 * g [[buffer(0)]],
                   device       float4 * u [[buffer(1)]],
                   constant int * a [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    if ((int)i >= a[0]) return;
    const float4 v = g[i];
    u[i] = u[i] * v / (1.0f + exp(-v));
}

// ---- greedy choice -------------------------------------------------------------------------
// One threadgroup per row; the lowest index wins a tie. a[0] vocabulary size
kernel void argmax(device const float * l [[buffer(0)]],
                   device       int   * tok [[buffer(1)]],
                   constant int * a [[buffer(2)]],
                   threadgroup float2 * part [[threadgroup(0)]],
                   uint row [[threadgroup_position_in_grid]],
                   ushort t [[thread_index_in_threadgroup]],
                   ushort nt [[threads_per_threadgroup]],
                   ushort sg [[simdgroup_index_in_threadgroup]],
                   ushort nsg [[simdgroups_per_threadgroup]],
                   ushort lane [[thread_index_in_simdgroup]]) {
    l += (long)row * a[0];
    float best = -INFINITY; int at = 0x7fffffff;
    for (int i = t; i < a[0]; i += nt) if (l[i] > best) { best = l[i]; at = i; }
    float m = simd_max(best);
    int i = simd_min(best == m ? at : 0x7fffffff);
    if (lane == 0) part[sg] = float2(m, as_type<float>(i));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t != 0) return;
    for (ushort s = 0; s < nsg; s++) {
        const int j = as_type<int>(part[s].y);
        if (part[s].x > m || (part[s].x == m && j < i)) { m = part[s].x; i = j; }
    }
    tok[row] = i;
}

// ---- the DFlash2 draft model -----------------------------------------------------------------

// Copies the residual of n rows into tap k of the features.
// a: width, taps, k, n
kernel void tap(device const float4 * x [[buffer(0)]],
                device       float4 * f [[buffer(1)]],
                constant int * a [[buffer(2)]],
                uint i [[thread_position_in_grid]]) {
    const int w = a[0] / 4, r = i / w;
    if (r >= a[3]) return;
    f[((long)r * a[1] + a[2]) * w + i % w] = x[i];
}

// y[t] = sum over s of (dyn[t][side][s][group] + base[side][s]) * x[t-s], where
// tokens before the block are zero.
// a: width, taps, group size, side, n
kernel void conv(device const float4 * x [[buffer(0)]],
                 device       float4 * y [[buffer(1)]],
                 device const float  * dyn [[buffer(2)]],
                 device const float4 * base [[buffer(3)]],
                 constant int * a [[buffer(4)]],
                 uint i [[thread_position_in_grid]]) {
    const int w = a[0] / 4, t = i / w, c = i % w, groups = a[0] / a[2];
    if (t >= a[4]) return;
    dyn += (long)t * 2 * a[1] * groups + a[3] * a[1] * groups + c * 4 / a[2];
    base += a[3] * a[1] * w + c;
    float4 v = 0;
    for (int s = 0; s < a[1] && s <= t; s++) v += (dyn[s * groups] + base[s * w]) * x[i - s * w];
    y[i] = v;
}

// The best 16 of each row of logits, best first. One threadgroup of 128 per row.
// a[0] vocabulary size
kernel void top16(device const float * l [[buffer(0)]],
                  device       int   * id [[buffer(1)]],
                  device       float * val [[buffer(2)]],
                  constant int * a [[buffer(3)]],
                  threadgroup float2 * part [[threadgroup(0)]],
                  uint row [[threadgroup_position_in_grid]],
                  ushort t [[thread_index_in_threadgroup]],
                  ushort sg [[simdgroup_index_in_threadgroup]],
                  ushort lane [[thread_index_in_simdgroup]]) {
    l += (long)row * a[0];
    float v[16]; int at[16];
    UNROLL for (short i = 0; i < 16; i++) { v[i] = -INFINITY; at[i] = 0x7fffffff; }
    for (int i = t; i < a[0]; i += 128) {
        const float x = l[i];
        if (!(x > v[15])) continue;
        short j = 15;
        for (; j > 0 && x > v[j - 1]; j--) { v[j] = v[j - 1]; at[j] = at[j - 1]; }
        v[j] = x; at[j] = i;
    }
    short next = 0;
    for (short k = 0; k < 16; k++) {
        const float x = next < 16 ? v[next] : -INFINITY;
        const int i = next < 16 ? at[next] : 0x7fffffff;
        const float m = simd_max(x);
        const int mi = simd_min(x == m ? i : 0x7fffffff);
        if (lane == 0) part[sg] = float2(m, as_type<float>(mi));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float bv = part[0].x; int bi = as_type<int>(part[0].y);
        for (short s = 1; s < 4; s++) {
            const int j = as_type<int>(part[s].y);
            if (part[s].x > bv || (part[s].x == bv && j < bi)) { bv = part[s].x; bi = j; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i == bi) next++;
        if (t == 0) { id[row * 16 + k] = bi; val[row * 16 + k] = bv; }
    }
}
