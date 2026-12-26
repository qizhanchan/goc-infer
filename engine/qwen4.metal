
// ---- Qwen 4: hyper-connections -------------------------------------------------------------
//
// The residual is FC1 streams of FC0 numbers for each token. A mixer norms the
// streams and folds them into the one input of a block; the block's output
// goes back to every stream, with a weight for each.

// x[t][s] = the embedding of t. a: width, streams, tokens
kernel void hcinit(device const float4 * e [[buffer(0)]],
                   device       float4 * x [[buffer(1)]],
                   constant int * a [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    const int w = a[0] / 4, t = i / (w * a[1]);
    if (t >= a[2]) return;
    x[i] = e[t * w + i % w];
}

// With FC2, first x[t][s] += y[t] * w[t][s]. Then h = norm(x) * gamma, by stream.
// With FC3, h is of half floats, which many rows are multiplied from anyway.
// One threadgroup for each stream (x) and token (y). a[0] eps
kernel void hcnorm(device       float4 * x [[buffer(0)]],
                   device const float4 * y [[buffer(1)]],
                   device const float  * w [[buffer(2)]],
                   device const float4 * gamma [[buffer(3)]],
                   device       float4 * h [[buffer(4)]],
                   constant int * a [[buffer(5)]],
                   threadgroup float * part [[threadgroup(0)]],
                   uint2 tg [[threadgroup_position_in_grid]],
                   ushort t [[thread_index_in_threadgroup]],
                   ushort2 nt2 [[threads_per_threadgroup]],
                   ushort sg [[simdgroup_index_in_threadgroup]],
                   ushort nsg [[simdgroups_per_threadgroup]]) {
    const int n = FC0 / 4;
    const ushort nt = nt2.x;
    const long at = ((long)tg.y * FC1 + tg.x) * n;
    x += at; h += at; gamma += tg.x * n; y += (long)tg.y * n;
    const float f = FC2 ? w[tg.y * FC1 + tg.x] : 0;
    float s = 0;
    for (int i = t; i < n; i += nt) {
        float4 v = x[i];
        if (FC2) { v += y[i] * f; x[i] = v; }
        s += dot(v, v);
    }
    part[sg] = simd_sum(s);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = 0;
    for (ushort i = 0; i < nsg; i++) s += part[i];
    s = rsqrt(s / FC0 + as_type<float>(a[0]));
    if (FC3) {
        device half4 * hh = (device half4 *)(h - at) + at;
        for (int i = t; i < n; i += nt) hh[i] = half4(x[i] * s * gamma[i]);
        return;
    }
    for (int i = t; i < n; i += nt) h[i] = x[i] * s * gamma[i];
}

// Splits what the first matrix of a mixer gives: silu of the first FC0
// numbers, 2 sigmoid of the other FC1, the weights of the streams. a[0] tokens
kernel void hcsplit(device const float * v [[buffer(0)]],
                    device       float * lo [[buffer(1)]],
                    device       float * w [[buffer(2)]],
                    constant int * a [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    const int all = FC0 + FC1, t = i / all, c = i % all;
    if (t >= a[0]) return;
    const float x = v[i], g = 1 / (1 + exp(-x));
    if (c < FC0) lo[t * FC0 + c] = x * g; else w[t * FC1 + c - FC0] = 2 * g;
}

// h[t] = the mean over the streams of x * sigmoid(gate). a[0] tokens; FC3 as above
kernel void hcmix(device const float4 * x [[buffer(0)]],
                  device const float4 * gate [[buffer(1)]],
                  device       float4 * h [[buffer(2)]],
                  constant int * a [[buffer(3)]],
                  uint i [[thread_position_in_grid]]) {
    const int w = FC0 / 4, t = i / w, c = i % w;
    if (t >= a[0]) return;
    float4 v = 0;
    for (int s = 0; s < FC1; s++) { const long j = ((long)t * FC1 + s) * w + c; v += (FC3 ? float4(((device const half4 *)x)[j]) : x[j]) / (1 + exp(-gate[j])); }
    h[i] = v / FC1;
}

// ---- Qwen 4: gated delta net, a linear attention ---------------------------------------------
//
// Heads of 128. Of the input u of a token come q and k (FC0 heads each), v and
// the output gate z (FC1 heads each). q, k and v go through a convolution over
// 4 tokens first.

// One simdgroup for each head of q, k and v (x) and token (y).
// a: numbers of u in a token, eps
kernel void gdnconv(device const float4 * u [[buffer(0)]],
                    device const float4 * hist [[buffer(1)]],
                    device const float4 * w [[buffer(2)]],
                    device       float4 * o [[buffer(3)]],
                    constant int * a [[buffer(4)]],
                    uint2 tg [[threadgroup_position_in_grid]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    const int all = (2 * FC0 + FC1) * 32, c = tg.x * 32 + lane, t = tg.y, us = a[0] / 4;
    float4 x[4];
    UNROLL for (short k = 0; k < 4; k++) { const int r = t - 3 + k; x[k] = r < 0 ? hist[(r + 3) * all + c] : u[(long)r * us + c]; }
    float4 v;
    UNROLL for (short j = 0; j < 4; j++) v[j] = dot(w[c * 4 + j], float4(x[0][j], x[1][j], x[2][j], x[3][j]));
    v /= 1 + exp(-v);
    if ((int)tg.x < 2 * FC0) v *= rsqrt(simd_sum(dot(v, v)) + as_type<float>(a[1]));
    o[(long)t * all + c] = v;
}

// The last a[0] rows of hist and then the a[1] rows of x, a[2] numbers apart,
// become hist. a[3] numbers in a row
kernel void shift(device const float4 * x [[buffer(0)]],
                  device       float4 * hist [[buffer(1)]],
                  constant int * a [[buffer(2)]],
                  uint i [[thread_position_in_grid]]) {
    const int w = a[3] / 4;
    if ((int)i >= w) return;
    for (int j = 0; j < a[0]; j++) {
        const int r = j + a[1];
        hist[j * w + i] = r < a[0] ? hist[r * w + i] : x[(long)(r - a[0]) * (a[2] / 4) + i];
    }
}

// The state of a head is a matrix of 128 × 128 whose rows do not know of each
// other. One simdgroup for 8 rows (x) of a head (y), through all a[0] tokens.
// FC2 is 1 to leave the state as it was, 2 to give nothing but the new state.
kernel void gdn(device float4 * state [[buffer(0)]],
                device const float4 * qkv [[buffer(1)]],
                device const float  * ba [[buffer(2)]],
                device const float  * dt [[buffer(3)]],
                device const float  * la [[buffer(4)]],
                device       float4 * o [[buffer(5)]],
                constant int * a [[buffer(6)]],
                uint2 tg [[threadgroup_position_in_grid]],
                ushort lane [[thread_index_in_simdgroup]]) {
    const int h = tg.y, all = (2 * FC0 + FC1) * 32, qh = (h % FC0) * 32;
    state += ((long)h * 128 + tg.x * 8) * 32 + lane;
    qkv += lane;
    float4 m[8];
    UNROLL for (short r = 0; r < 8; r++) m[r] = state[r * 32];
    for (int t = 0; t < a[0]; t++) {
        const float4 q = qkv[qh], k = qkv[FC0 * 32 + qh];
        device const float4 * v = qkv - lane + 2 * FC0 * 32 + h * 32 + tg.x * 2;
        const float beta = 1 / (1 + exp(-ba[h])), al = ba[FC1 + h] + dt[h];
        const float keep = exp((al > 20 ? al : log(1 + exp(al))) * la[h]);
        float4 s[2];
        UNROLL for (short r = 0; r < 8; r++) { m[r] *= keep; s[r / 4][r % 4] = dot(m[r], k); }
        const float4 d[2] = {(v[0] - simd_sum(s[0])) * beta, (v[1] - simd_sum(s[1])) * beta};
        UNROLL for (short r = 0; r < 8; r++) { m[r] += d[r / 4][r % 4] * k; s[r / 4][r % 4] = dot(m[r], q); }
        s[0] = simd_sum(s[0]) * rsqrt(128.0f); s[1] = simd_sum(s[1]) * rsqrt(128.0f);
        if (FC2 != 2 && lane < 2) o[h * 32 + tg.x * 2 + lane] = s[lane];
        qkv += all; ba += 2 * FC1; o += FC1 * 32;
    }
    if (FC2 != 1) UNROLL for (short r = 0; r < 8; r++) state[r * 32] = m[r];
}

// o = norm(o) * w * sigmoid(z), by head (x) and token (y).
// a: numbers of u in a token, eps
kernel void gdnout(device float4 * o [[buffer(0)]],
                   device const float4 * w [[buffer(1)]],
                   device const float4 * u [[buffer(2)]],
                   constant int * a [[buffer(3)]],
                   uint2 tg [[threadgroup_position_in_grid]],
                   ushort lane [[thread_index_in_simdgroup]]) {
    o += ((long)tg.y * FC1 + tg.x) * 32 + lane;
    const float4 z = u[(long)tg.y * (a[0] / 4) + (2 * FC0 + FC1 + tg.x) * 32 + lane];
    const float4 v = *o;
    *o = v * rsqrt(simd_sum(dot(v, v)) / 128 + as_type<float>(a[1])) * w[lane] / (1 + exp(-z));
}

// ---- Qwen 4: attention to the best blocks of 4 tokens ------------------------------------------
//
// An index of small keys, one for each full block of 4 tokens, says which FC2
// blocks a token sees. The tokens after the last full block are always seen.

// Norms heads and rotates the first 64 numbers of each. One simdgroup for each
// head (x) and token (y). constants: 0 head size, 1 heads, 2 how far apart
// heads are in x, 3 where to: 0 floats by token, 1 half floats by head, a cache
// a: index of token 0, eps, cache length
//
// A token has three positions: time, row and column. They are the same but in
// pictures. The angles take turns between them.
inline float turnby(device const packed_int3 * at, device const float * freq, short i) { return int3(*at)[i % 3] * freq[i]; }

kernel void turn(device const float * x [[buffer(0)]],
                 device const float * w [[buffer(1)]],
                 device const float * freq [[buffer(2)]],
                 device       float * o [[buffer(3)]],
                 device       half  * cache [[buffer(4)]],
                 device const packed_int3 * at [[buffer(5)]],
                 constant int * a [[buffer(6)]],
                 uint2 tg [[threadgroup_position_in_grid]],
                 ushort lane [[thread_index_in_simdgroup]]) {
    x += ((long)tg.y * FC1 + tg.x) * FC2 + lane;
    w += lane;
    float v[8], s = 0;
    for (int j = 0; j < FC0 / 32; j++) { v[j] = x[j * 32]; s += v[j] * v[j]; }
    s = rsqrt(simd_sum(s) / FC0 + as_type<float>(a[1]));
    for (int j = 0; j < FC0 / 32; j++) v[j] *= s * w[j * 32];
    const int pos = a[0] + tg.y;
    float co; const float si = sincos(turnby(at + pos, freq, lane), co);
    const float2 e(v[0], v[1]);
    v[0] = e.x * co - e.y * si; v[1] = e.x * si + e.y * co;
    if (FC3) {
        cache += ((long)tg.x * a[2] + pos) * FC0 + lane;
        for (int j = 0; j < FC0 / 32; j++) cache[j * 32] = v[j];
    } else {
        o += ((long)tg.y * FC1 + tg.x) * FC0 + lane;
        for (int j = 0; j < FC0 / 32; j++) o[j * 32] = v[j];
    }
}

// Stores values. a: position of token 0, tokens, cache length
kernel void keep(device const float4 * v [[buffer(0)]],
                 device       half4  * cache [[buffer(1)]],
                 constant int * a [[buffer(2)]],
                 uint2 i [[thread_position_in_grid]]) {
    const int w = FC0 / 4, h = i.x / w;
    if ((int)i.y >= a[1] || h >= FC1) return;
    cache[((long)h * a[2] + a[0] + i.y) * w + i.x % w] = half4(v[(long)i.y * FC1 * w + i.x]);
}

// The key of block a[0] + tg: the mean of its 4 keys, normed and rotated.
kernel void blockkey(device const float * raw [[buffer(0)]],
                     device const float * w [[buffer(1)]],
                     device const float * freq [[buffer(2)]],
                     device       float * o [[buffer(3)]],
                     device const packed_int3 * at [[buffer(4)]],
                     constant int * a [[buffer(5)]],
                     uint tg [[threadgroup_position_in_grid]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    const int b = a[0] + tg;
    raw += (long)b * 4 * 128 + lane; o += (long)b * 128 + lane; w += lane;
    float v[4], s = 0;
    UNROLL for (short j = 0; j < 4; j++) {
        v[j] = (raw[j * 32] + raw[128 + j * 32] + raw[256 + j * 32] + raw[384 + j * 32]) / 4;
        s += v[j] * v[j];
    }
    s = rsqrt(simd_sum(s) / 128 + as_type<float>(a[1]));
    UNROLL for (short j = 0; j < 4; j++) v[j] *= s * w[j * 32];
    float co; const float si = sincos(turnby(at + 4 * b, freq, lane), co);
    o[0] = v[0] * co - v[1] * si; o[32] = v[0] * si + v[1] * co; o[64] = v[2]; o[96] = v[3];
}

// How well block x fits token y: the sum over FC1 heads of the positive scores.
// a: position of token 0, room for blocks
kernel void blockfit(device const float4 * q [[buffer(0)]],
                     device const float4 * k [[buffer(1)]],
                     device       float * o [[buffer(2)]],
                     constant int * a [[buffer(3)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort nsg [[simdgroups_per_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    const int b = tg.x * nsg + sg;
    if (b >= (a[0] + (int)tg.y + 1) / 4) return;
    const float4 kv = k[(long)b * 32 + lane];
    q += (long)tg.y * FC1 * 32 + lane;
    float s = 0;
    UNROLL for (short h = 0; h < FC1; h++) s += max(0.0f, simd_sum(dot(q[h * 32], kv)));
    if (lane == 0) o[(long)tg.y * a[1] + b] = s;
}

// The FC2 best blocks of each token as bits; of equal ones the first.
// Their bits as numbers have the order of the scores, which are not negative:
// four rounds of counting bytes find the least score that is taken.
kernel void blockpick(device const uint * fit [[buffer(0)]],
                      device       uint * bits [[buffer(1)]],
                      constant int * a [[buffer(2)]],
                      threadgroup atomic_uint * count [[threadgroup(0)]],
                      uint tg [[threadgroup_position_in_grid]],
                      ushort t [[thread_index_in_threadgroup]],
                      ushort nt [[threads_per_threadgroup]]) {
    const int n = (a[0] + (int)tg + 1) / 4, words = a[1] / 32;
    fit += (long)tg * a[1]; bits += (long)tg * words;
    if (n <= FC2) {
        for (int i = t; i < words; i += nt) bits[i] = ~0u;
        return;
    }
    uint least = 0, need = FC2;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += nt) atomic_store_explicit(count + i, 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = t; i < n; i += nt) {
            const uint v = fit[i];
            if (shift == 24 || (v >> (shift + 8)) == (least >> (shift + 8))) atomic_fetch_add_explicit(count + ((v >> shift) & 255), 1, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int b = 255; b >= 0; b--) {
            const uint c = atomic_load_explicit(count + b, memory_order_relaxed);
            if (c >= need) { least |= (uint)b << shift; break; }
            need -= c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = t; i < words; i += nt) {
        uint m = 0;
        for (int j = 0; j < 32 && i * 32 + j < n; j++) m |= (uint)(fit[i * 32 + j] > least) << j;
        bits[i] = m;
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (t != 0) return;
    for (int i = 0; i < n && need > 0; i++) if (fit[i] == least) { bits[i / 32] |= 1u << (i & 31); need--; }
}

// Attention of single queries, as attn, for heads of 256.
// constants: 0 head size, 1 heads, 2 key heads
// a: position of token 0, tokens, cache length, whether to look at bits, its words for a token
kernel void look(device const float * q [[buffer(0)]],
                 device const half  * kc [[buffer(1)]],
                 device const half  * vc [[buffer(2)]],
                 device const uint  * bits [[buffer(3)]],
                 device const float * u [[buffer(4)]],
                 device       float * o [[buffer(5)]],
                 constant int * a [[buffer(6)]],
                 threadgroup float * part [[threadgroup(0)]],
                 uint2 tg [[threadgroup_position_in_grid]],
                 ushort sg [[simdgroup_index_in_threadgroup]],
                 ushort nsg [[simdgroups_per_threadgroup]],
                 ushort lane [[thread_index_in_simdgroup]]) {
    using half4x2 = packed_half4;
    const int d = FC0, pos = a[0] + tg.y, kh = tg.x / (FC1 / FC2), blocks = (pos + 1) / 4;
    const long at = ((long)tg.y * FC1 + tg.x) * d;
    bits += (long)tg.y * a[4];
    kc += (long)kh * a[2] * d + lane * 8;
    vc += (long)kh * a[2] * d + lane * 8;
    const float scale = rsqrt((float)d);
    const float4 q0 = float4(*(device const packed_float4 *)(q + at + lane * 8)) * scale;
    const float4 q1 = float4(*(device const packed_float4 *)(q + at + lane * 8 + 4)) * scale;
    float top = -INFINITY, sum = 0;
    float4 r0 = 0, r1 = 0;
    for (int b = sg; b * 4 <= pos; b += nsg) {
        if (a[3] && b < blocks && !((bits[b / 32] >> (b & 31)) & 1)) continue;
        for (int i = b * 4; i < b * 4 + 4 && i <= pos; i++) {
            device const half4x2 * k = (device const half4x2 *)(kc + (long)i * d);
            device const half4x2 * v = (device const half4x2 *)(vc + (long)i * d);
            const float s = simd_sum(dot(q0, float4(half4(k[0]))) + dot(q1, float4(half4(k[1]))));
            const float nt = max(top, s);
            const float f = exp(top - nt), e = exp(s - nt);
            top = nt;
            sum = sum * f + e;
            r0 = r0 * f + float4(half4(v[0])) * e;
            r1 = r1 * f + float4(half4(v[1])) * e;
        }
    }
    threadgroup float2 * head = (threadgroup float2 *)part;
    threadgroup float4 * vals = (threadgroup float4 *)(part + 16);
    if (lane == 0) head[sg] = float2(top, sum);
    vals[sg * 64 + lane * 2] = r0; vals[sg * 64 + lane * 2 + 1] = r1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    float best = -INFINITY, total = 0;
    for (ushort i = 0; i < nsg; i++) best = max(best, head[i].x);
    r0 = 0; r1 = 0;
    for (ushort i = 0; i < nsg; i++) {
        const float f = exp(head[i].x - best);
        total += head[i].y * f;
        r0 += vals[i * 64 + lane * 2] * f; r1 += vals[i * 64 + lane * 2 + 1] * f;
    }
    device const packed_float4 * g = (device const packed_float4 *)(u + 2 * at + d + lane * 8);
    device packed_float4 * to = (device packed_float4 *)(o + at + lane * 8);
    to[0] = r0 / total / (1 + exp(-float4(g[0])));
    to[1] = r1 / total / (1 + exp(-float4(g[1])));
}

// Attention of many queries, as attnm. Arguments as look.
kernel void lookm(device const float * q [[buffer(0)]],
                  device half  * kc [[buffer(1)]],
                  device half  * vc [[buffer(2)]],
                  device const uint  * bits [[buffer(3)]],
                  device const float * u [[buffer(4)]],
                  device       float * o [[buffer(5)]],
                  constant int * a [[buffer(6)]],
                  threadgroup half * mem [[threadgroup(0)]],
                  uint2 tg [[threadgroup_position_in_grid]],
                  ushort sg [[simdgroup_index_in_threadgroup]],
                  ushort t [[thread_index_in_threadgroup]],
                  ushort lane [[thread_index_in_simdgroup]]) {
    using namespace mpp::tensor_ops;
    const int d = FC0, n = a[1], n0 = tg.y * AM_Q;
    const int kh = tg.x / (FC1 / FC2);
    const int p0 = a[0] + n0, p1 = a[0] + min(n, n0 + AM_Q) - 1;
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
    constexpr auto dv = matmul2d_descriptor(AM_Q, 256, AM_K, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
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

    for (int k = 0; k <= p1; k += AM_K) {
        const int kb = k / 4; // of 16 blocks, half a word of bits
        if (a[3] && k + AM_K <= p0) {
            uint any = 0;
            for (int r = n0; r < min(n, n0 + AM_Q); r++) any |= bits[(long)r * a[4] + kb / 32] >> (kb & 31) & 0xffff;
            if (!any) continue;
        }
        {
            auto sc = ms.template get_destination_cooperative_tensor<TQ, TC, float>();
            TC km(kc + (long)k * d, dextents<int, 2>(d, AM_K));
            ms.run(qm, km, sc);
            sc.store(sm);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (short r = 0; r < AM_Q / 4; r++) {
            const short row = sg * (AM_Q / 4) + r;
            const int pos = p0 + row;
            float2 v = *(threadgroup const float2 *)(st + row * AM_K + lane * 2) * scale;
            const int2 at = k + lane * 2 + int2(0, 1);
            v = select(v, float2(-INFINITY), at > pos);
            if (a[3] && n0 + row < n) {
                const int b = at.x / 4;
                if (b < (pos + 1) / 4 && !((bits[(long)(n0 + row) * a[4] + b / 32] >> (b & 31)) & 1)) v = -INFINITY;
            }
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
        const long at = ((long)(n0 + r) * FC1 + tg.x) * d;
        o[at + c] = acc[i] / sum[r] / (1 + exp(-u[2 * at + d + c]));
    }
}

// ---- Qwen 4: the expert that all tokens use, and the n-gram memory ---------------------------------

// y[t] += z[t] * sigmoid(w · x[t]), one threadgroup for each token.
kernel void share(device const float4 * x [[buffer(0)]],
                  device const float4 * w [[buffer(1)]],
                  device const float4 * z [[buffer(2)]],
                  device       float4 * y [[buffer(3)]],
                  uint tg [[threadgroup_position_in_grid]],
                  ushort lane [[thread_index_in_simdgroup]]) {
    const int n = FC0 / 4;
    x += (long)tg * n; z += (long)tg * n; y += (long)tg * n;
    float s = 0;
    for (int i = lane; i < n; i += 32) s += dot(x[i], w[i]);
    s = 1 / (1 + exp(-simd_sum(s)));
    for (int i = lane; i < n; i += 32) y[i] += z[i] * s;
}

// What the memory says of token y goes into stream x as far as the stream
// asks for it: x += v * gate. o is that, normed, for the convolution after it.
kernel void recall(device       float4 * x [[buffer(0)]],
                   device const float4 * key [[buffer(1)]],
                   device const float4 * v [[buffer(2)]],
                   device const float4 * wk [[buffer(3)]],
                   device const float4 * wq [[buffer(4)]],
                   device const float4 * wo [[buffer(5)]],
                   device       float4 * o [[buffer(6)]],
                   constant int * a [[buffer(7)]],
                   uint2 tg [[threadgroup_position_in_grid]],
                   ushort lane [[thread_index_in_simdgroup]]) {
    const int n = FC0 / 4, st = tg.x * n;
    const long at = ((long)tg.y * FC1 + tg.x) * n;
    x += at; key += at; o += at; wk += st; wq += st; wo += st; v += (long)tg.y * n;
    const float eps = as_type<float>(a[0]);
    float4 s = 0;
    for (int i = lane; i < n; i += 32) {
        const float4 q = x[i], k = key[i], e = v[i];
        s += float4(dot(q, q), dot(k, k), dot(q * wq[i], k * wk[i]), dot(e, e));
    }
    s = simd_sum(s);
    const float z = s.z * rsqrt(s.x / FC0 + eps) * rsqrt(s.y / FC0 + eps) * rsqrt((float)FC0);
    const float g = 1 / (1 + exp(-sign(z) * sqrt(max(abs(z), 1e-6f))));
    const float r = g * rsqrt(g * g * s.w / FC0 + eps);
    for (int i = lane; i < n; i += 32) { x[i] += v[i] * g; o[i] = v[i] * r * wo[i]; }
}

// x[t] += silu of the convolution of o over 4 tokens that are FC1 apart. Of
// the 3 FC1 rows before o, hist has the last. a: numbers in a row, tokens
kernel void recallconv(device float4 * x [[buffer(0)]],
                       device const float4 * o [[buffer(1)]],
                       device const float4 * hist [[buffer(2)]],
                       device const half4 * w [[buffer(3)]],
                       constant int * a [[buffer(4)]],
                       uint i [[thread_position_in_grid]]) {
    const int n = a[0] / 4, t = i / n, c = i % n;
    if (t >= a[1]) return;
    float4 r[4];
    UNROLL for (short k = 0; k < 4; k++) { const int j = t - (3 - k) * FC1; r[k] = j < 0 ? hist[(j + 3 * FC1) * n + c] : o[(long)j * n + c]; }
    float4 v;
    UNROLL for (short j = 0; j < 4; j++) v[j] = dot(float4(w[c * 4 + j]), float4(r[0][j], r[1][j], r[2][j], r[3][j]));
    x[i] += v / (1 + exp(-v));
}

// ---- Qwen 4: guessing ahead -------------------------------------------------------------------------

// o[t][s] = e[t] and then h[t][s]: the input of the block that guesses.
// constants: 0 width, 1 streams, 2 halves; a[0] tokens
kernel void pairup(device const float4 * e [[buffer(0)]],
                   device const float4 * h [[buffer(1)]],
                   device       float4 * o [[buffer(2)]],
                   constant int * a [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
    const int w = FC0 / 4, row = i / (2 * w), c = i % (2 * w), t = row / FC1;
    if (t >= a[0]) return;
    const float4 v = c < w ? e[(long)t * w + c] : h[(long)row * w + c - w];
    if (FC2) ((device half4 *)o)[i] = half4(v); else o[i] = v;
}

// The best token of a row of logits and how likely it is.
// a[0] vocabulary size
kernel void surest(device const float * l [[buffer(0)]],
                   device       int   * tok [[buffer(1)]],
                   device       float * p [[buffer(2)]],
                   constant int * a [[buffer(3)]],
                   threadgroup float2 * part [[threadgroup(0)]],
                   ushort t [[thread_index_in_threadgroup]],
                   ushort nt [[threads_per_threadgroup]],
                   ushort sg [[simdgroup_index_in_threadgroup]],
                   ushort nsg [[simdgroups_per_threadgroup]],
                   ushort lane [[thread_index_in_simdgroup]]) {
    float best = -INFINITY, sum = 0; int at = 0x7fffffff;
    for (int i = t; i < a[0]; i += nt) if (l[i] > best) { best = l[i]; at = i; }
    float m = simd_max(best);
    int i = simd_min(best == m ? at : 0x7fffffff);
    if (lane == 0) part[sg] = float2(m, as_type<float>(i));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort s = 0; s < nsg; s++) {
        const int j = as_type<int>(part[s].y);
        if (part[s].x > m || (part[s].x == m && j < i)) { m = part[s].x; i = j; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = t; k < a[0]; k += nt) sum += exp(l[k] - m);
    sum = simd_sum(sum);
    if (lane == 0) part[sg].x = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t != 0) return;
    sum = 0;
    for (ushort s = 0; s < nsg; s++) sum += part[s].x;
    tok[0] = i; p[0] = 1 / sum;
}
