#ifndef SILIQWEN2_KERNELS_SM86_CU
#define SILIQWEN2_KERNELS_SM86_CU
// Bare-metal Ampere sm_86 kernels for SiliQwen 2.0 (Qwen2.5-1.5B-Instruct).
// Supports:
//   - L1..L26 + tied lm_head: U-1 (Sloane Had.16.3, rot_mode=1) & Block-H4 (rot_mode=0) at 4.500 bpw g=32
//     with inline 64-bit Hamming(72,64) SECDED + dp4a22 (B=1) + FP16-split HMMA m16n8k16 (B=16).
//   - L0 & L27 outlier cliff layers: MXFP8 (E4M3FN + UE8M0 g=32) with full 64-bit Hamming(72,64) SECDED
//     across all data words AND scale bytes.
//   - On-device Murmur3-fmix32 IRIS segment+hidden digest & zero-logits-on-poison pre-commit DED guard.
//   - <= 48 registers, 0 B stack frame, 0 B spill, 0 LDL/STL in SASS across .o, .so, and bench.

#include "siliqwen2_arena.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace siliqwen2 {

__constant__ uint16_t d_had163_row_neg[16] = {
    0x0000u, 0xaaaau, 0xccccu, 0x6666u, 0xf0f0u, 0x5a5au, 0x3c3cu, 0x9696u,
    0xff00u, 0x17e8u, 0x8b74u, 0x639cu, 0x2dd2u, 0xc53au, 0x59a6u, 0xb14eu
};

__constant__ uint16_t d_had163_col_neg[16] = {
    0x0000u, 0xf0aau, 0xccccu, 0xaa66u, 0x3cf0u, 0x665au, 0x963cu, 0x5a96u,
    0xff00u, 0x0faau, 0x33ccu, 0x5566u, 0xc3f0u, 0x995au, 0x693cu, 0xa596u
};

__device__ __forceinline__ int32_t dp4a_s32(int32_t a, int32_t b, int32_t c) {
    int32_t d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ void mma_m16n8k16_f16(float* d, const uint32_t* a, const uint32_t* b, const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t* reg, uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(reg[0]), "=r"(reg[1]), "=r"(reg[2]), "=r"(reg[3]) : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t* reg, uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(reg[0]), "=r"(reg[1]) : "r"(smem_addr));
}

__device__ __forceinline__ void decode8_to_h2(uint32_t w32, uint32_t* out_u32_4) {
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t b0 = (w32 >> (p * 8)) & 0xFu;
        const uint32_t b1 = (w32 >> (p * 8 + 4)) & 0xFu;
        const __half2 h2 = __floats2half2_rn(float(int(b0 ^ 8u) - 8), float(int(b1 ^ 8u) - 8));
        out_u32_4[p] = *reinterpret_cast<const uint32_t*>(&h2);
    }
}

__device__ __forceinline__ float e4m3fn_u8_to_f32(uint32_t b) {
    if ((b & 0x7Fu) == 0x7Fu) return __uint_as_float(0x7FC00000u);  // E4M3FN NaN (0x7F / 0xFF)
    const uint32_t sign = (b & 0x80u) << 24;
    const uint32_t exp = (b >> 3) & 0xFu;
    const uint32_t man = b & 0x7u;
    if (exp == 0u) {
        const float mag = static_cast<float>(man) * (1.0f / 512.0f);
        return (sign != 0u) ? -mag : mag;
    }
    const uint32_t bits = sign | ((exp + 120u) << 23) | (man << 20);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float ue8m0_u8_to_f32(uint32_t u_sc) {
    if (u_sc == 0u) return ldexpf(1.0f, -127);
    const uint32_t bits = u_sc << 23;
    return __uint_as_float(bits);
}

template<int ROT_MODE, bool DEQUANT_COL = false>
__device__ __forceinline__ float apply_rot_warp(float xv, int lane) {
    if constexpr (ROT_MODE == 0) {
        const float v1 = __shfl_xor_sync(0xFFFFFFFFu, xv, 1); xv = ((lane & 1) == 0) ? (xv + v1) : (v1 - xv);
        const float v2 = __shfl_xor_sync(0xFFFFFFFFu, xv, 2); xv = ((lane & 2) == 0) ? (xv + v2) : (v2 - xv);
        return xv * 0.5f;
    } else {
        const int base = lane & 16;
        const uint16_t m = DEQUANT_COL ? d_had163_col_neg[lane & 15] : d_had163_row_neg[lane & 15];
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float v = __shfl_sync(0xFFFFFFFFu, xv, base | j);
            acc += ((m >> j) & 1u) ? -v : v;
        }
        return acc * 0.25f;
    }
}

__device__ __forceinline__ int secded72_check32_heal_dev(uint32_t& w0, uint32_t& w1, uint32_t ecc8, uint32_t& out_syn) {
    uint32_t syn = ecc8 & 0x7Fu;
    syn ^= (static_cast<uint32_t>(__popc((w0 & 0x56aaad5bu) ^ (w1 & 0xab555555u))) & 1u) << 0;
    syn ^= (static_cast<uint32_t>(__popc((w0 & 0x9b33366du) ^ (w1 & 0xcd999999u))) & 1u) << 1;
    syn ^= (static_cast<uint32_t>(__popc((w0 & 0xe3c3c78eu) ^ (w1 & 0xf1e1e1e1u))) & 1u) << 2;
    syn ^= (static_cast<uint32_t>(__popc((w0 & 0x03fc07f0u) ^ (w1 & 0x01fe01feu))) & 1u) << 3;
    syn ^= (static_cast<uint32_t>(__popc((w0 & 0x03fff800u) ^ (w1 & 0x01fffe00u))) & 1u) << 4;
    syn ^= (static_cast<uint32_t>(__popc((w0 & 0xfc000000u) ^ (w1 & 0x01ffffffu))) & 1u) << 5;
    syn ^= (static_cast<uint32_t>(__popc(w1 & 0xfe000000u)) & 1u) << 6;
    const uint32_t perr = static_cast<uint32_t>(__popc(w0 ^ w1 ^ (ecc8 & 0xFFu))) & 1u;
    out_syn = syn;
    if (__builtin_expect((syn | perr) == 0u, 1)) return 0;
    if (perr == 1u) {
        if (syn == 0u || (syn & (syn - 1u)) == 0u) return 1;
        if (syn > 71u) return 2;
        const uint32_t p2_le = 32u - static_cast<uint32_t>(__clz(syn));
        const uint32_t bit = syn - 1u - p2_le;
        if (bit < 32u) w0 ^= (1u << bit);
        else w1 ^= (1u << (bit - 32u));
        return 1;
    }
    return 2;
}

__device__ __forceinline__ void record_u4_secded72(uint4& w128, uint32_t ecc16, HoloSphereRazorCanary64* can) {
    uint32_t syn0 = 0u, syn1 = 0u;
    const int st0 = secded72_check32_heal_dev(w128.x, w128.y, ecc16 & 0xFFu, syn0);
    const int st1 = secded72_check32_heal_dev(w128.z, w128.w, (ecc16 >> 8) & 0xFFu, syn1);
    const uint32_t sec = static_cast<uint32_t>(st0 == 1) + static_cast<uint32_t>(st1 == 1);
    const uint32_t ded = static_cast<uint32_t>(st0 == 2) + static_cast<uint32_t>(st1 == 2);
    const int any = st0 | st1;
    // Uniform warp ballot keeps cold-path register pressure minimal (called from uniform warp loops).
    if (__builtin_expect(__ballot_sync(0xFFFFFFFFu, any != 0) != 0u, 0)) {
        if (any != 0 && can != nullptr) {
            if (sec != 0u) atomicAdd(&can->sec_cnt, sec);
            if (ded != 0u) { atomicAdd(&can->ded_cnt, ded); atomicOr(&can->poisoned, 1u); }
            atomicExch(&can->last_syndrome_u32, (syn1 << 8) | syn0);
        }
    }
}

__device__ __forceinline__ void record_mxfp8_secded72(
    uint4& w0, uint4& w1, uint32_t& u_sc, const uint2& sc_ecc, HoloSphereRazorCanary64* can
) {
    uint32_t syn = 0u, sec = 0u, ded = 0u, syn_pack = 0u;
    const uint32_t ecc0123 = sc_ecc.x;
    int st = secded72_check32_heal_dev(w0.x, w0.y, (ecc0123 >> 0) & 0xFFu, syn);
    syn_pack |= syn; sec += uint32_t(st == 1); ded += uint32_t(st == 2);
    st = secded72_check32_heal_dev(w0.z, w0.w, (ecc0123 >> 8) & 0xFFu, syn);
    syn_pack |= (syn << 8); sec += uint32_t(st == 1); ded += uint32_t(st == 2);
    st = secded72_check32_heal_dev(w1.x, w1.y, (ecc0123 >> 16) & 0xFFu, syn);
    syn_pack |= (syn << 16); sec += uint32_t(st == 1); ded += uint32_t(st == 2);
    st = secded72_check32_heal_dev(w1.z, w1.w, (ecc0123 >> 24) & 0xFFu, syn);
    syn_pack |= (syn << 24); sec += uint32_t(st == 1); ded += uint32_t(st == 2);
    uint32_t sc_lo = u_sc, sc_hi = 0u, syn_sc = 0u;
    st = secded72_check32_heal_dev(sc_lo, sc_hi, (sc_ecc.y >> 8) & 0xFFu, syn_sc);
    sec += uint32_t(st == 1); ded += uint32_t(st == 2);
    u_sc = sc_lo & 0xFFu;
    const uint32_t any = sec | ded;
    if (__builtin_expect(__ballot_sync(0xFFFFFFFFu, any != 0u) != 0u, 0)) {
        if (any != 0u && can != nullptr) {
            if (sec != 0u) atomicAdd(&can->sec_cnt, sec);
            if (ded != 0u) { atomicAdd(&can->ded_cnt, ded); atomicOr(&can->poisoned, 1u); }
            if (syn_pack != 0u) atomicExch(&can->last_syndrome_u32, syn_pack);
            if (st != 0) atomicExch(&can->last_mxfp8_scale_syndrome_u32, syn_sc);
        }
    }
}

__device__ __forceinline__ float tree_reduce_128_sm86(float val, float* smem) {
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 1);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 2);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 4);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 8);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 16);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    if (wid == 0) {
        const float w = (lane < 4) ? smem[lane] : 0.0f;
        const float w0 = __shfl_sync(0xFFFFFFFFu, w, 0);
        const float w1 = __shfl_sync(0xFFFFFFFFu, w, 1);
        const float w2 = __shfl_sync(0xFFFFFFFFu, w, 2);
        const float w3 = __shfl_sync(0xFFFFFFFFu, w, 3);
        if (lane == 0) smem[0] = (w0 + w1) + (w2 + w3);
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float tree_reduce_256_sm86(float val, float* smem) {
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 1);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 2);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 4);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 8);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 16);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    if (wid == 0) {
        const float w = (lane < 8) ? smem[lane] : 0.0f;
        float s = w;
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        if (lane == 0) smem[0] = s;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ void warp_quant22_smem_write(
    float xv, int g, int wid, int lane, int8_t (*sm_b)[3][32],
    int4* hm_b, int2* lo_b, float* sc_b, int32_t* sq_b
) {
    float amax = fabsf(xv);
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
    const float sc = fmaxf(amax / 2064384.0f, 1e-12f);
    const int32_t q = __float2int_rn(xv / sc);
    const int32_t q_hi = (q >= 0) ? ((q + 8192) >> 14) : -((-q + 8192) >> 14);
    const int32_t r1 = q - (q_hi * 16384);
    const int32_t q_md = (r1 >= 0) ? ((r1 + 64) >> 7) : -((-r1 + 64) >> 7);
    const int32_t q_lo = r1 - (q_md * 128);
    int32_t qsum = q;
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, m);
    if (lane == 0) { sc_b[g] = sc; sq_b[g] = qsum; }
    const int dst_slot = (lane & ~7) | ((lane & 1) << 2) | ((lane >> 1) & 3);
    sm_b[wid][0][dst_slot] = static_cast<int8_t>(q_hi);
    sm_b[wid][1][dst_slot] = static_cast<int8_t>(q_md);
    sm_b[wid][2][dst_slot] = static_cast<int8_t>(q_lo);
    __syncwarp();
    if ((lane & 7) == 0) {
        const int j = lane >> 3;
        const int32_t* p0 = reinterpret_cast<const int32_t*>(&sm_b[wid][0][j * 8]);
        const int32_t* p1 = reinterpret_cast<const int32_t*>(&sm_b[wid][1][j * 8]);
        const int32_t* p2 = reinterpret_cast<const int32_t*>(&sm_b[wid][2][j * 8]);
        hm_b[g * 4 + j] = make_int4(p0[0], p0[1], p1[0], p1[1]);
        lo_b[g * 4 + j] = make_int2(p2[0], p2[1]);
    }
}

__global__ __launch_bounds__(128, 8)
void had163_probe_sm86(const float* __restrict__ in32, float* __restrict__ out_row, float* __restrict__ out_col) {
    const int lane = threadIdx.x & 31;
    const float xv = in32[lane];
    out_row[lane] = apply_rot_warp<1, false>(xv, lane);
    out_col[lane] = apply_rot_warp<1, true>(xv, lane);
}

// BOS / Token & Position Bounds Validator across ALL b >= 0 rows!
__global__ __launch_bounds__(128, 10)
void validate_tokens_bos_sm86(
    const int32_t* __restrict__ token_ids, const int32_t* __restrict__ d_pos,
    HoloSphereRazorCanary64* can, int B, int vocab_size, int expected_bos, int T_cap
) {
    const int b = threadIdx.x + blockIdx.x * 128;
    if (b >= B) return;
    const int tok = token_ids[b];
    const int pos = d_pos[b];
    if (tok < 0 || tok >= vocab_size || pos < 0 || pos >= T_cap || (pos == 0 && tok != expected_bos)) {
        if (can != nullptr) {
            atomicAdd(&can->bos_violations, 1u);
            atomicOr(&can->poisoned, 1u);
        }
    }
}

template<int ROT_MODE>
__global__ __launch_bounds__(128, 10)
void embed_lookup_g32_sm86(
    const uint4* __restrict__ w_u4, const uint32_t* __restrict__ w_sc_ecc,
    const int32_t* __restrict__ token_ids, float* __restrict__ out,
    HoloSphereRazorCanary64* can, int B, int D, int vocab_size
) {
    const int b = blockIdx.y, wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = blockIdx.x * 4 + wid, n_grp = D >> 5;
    const bool act = (b < B && g < n_grp);
    int tok = act ? token_ids[b] : 0;
    if (tok < 0 || tok >= vocab_size) tok = 0;
    uint4 wv = act ? __ldg(&w_u4[int64_t(tok) * n_grp + g]) : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t sce = act ? __ldg(&w_sc_ecc[int64_t(tok) * n_grp + g]) : 0u;
    record_u4_secded72(wv, sce >> 16, can);
    if (!act) return;
    const uint16_t sc_u16 = static_cast<uint16_t>(sce & 0xFFFFu);
    const float sc = __half2float(*reinterpret_cast<const __half*>(&sc_u16));
    const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
    const int nib = static_cast<int>((words[lane >> 3] >> ((lane & 7) * 4)) & 0xFu);
    const float xv = float((nib ^ 8) - 8) * sc;
    out[int64_t(b) * D + g * 32 + lane] = apply_rot_warp<ROT_MODE, true>(xv, lane);
}

__global__ __launch_bounds__(256, 6)
void stageA_norm_res_v2_sm86(
    const float* __restrict__ val_part, int n_sp,
    const float* res_in, const float* __restrict__ nw_pre,
    float* res_out, float* __restrict__ scr_out, int D, float eps
) {
    __shared__ float smem[8];
    const int tid = threadIdx.x;
    float ss_pre = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = 0.0f;
        for (int sp = 0; sp < n_sp; ++sp) v += __ldg(&val_part[int64_t(sp) * D + d]);
        const float h = res_in ? (res_in[d] + v) : v;
        if (res_out) res_out[d] = h;
        scr_out[d] = h;
        if (nw_pre) ss_pre = fmaf(h, h, ss_pre);
    }
    const float inv_pre = nw_pre ? float(1.0 / sqrt(double(tree_reduce_256_sm86(ss_pre, smem)) / double(D) + double(eps))) : 1.0f;
    if (nw_pre) {
        for (int d = tid; d < D; d += 256) scr_out[d] = scr_out[d] * inv_pre * __ldg(&nw_pre[d]);
    }
}

template<int ROT_MODE>
__global__ __launch_bounds__(128, 10)
void stageB_parallel_rot_q22_sm86(
    const float* __restrict__ in_f32,
    int4* __restrict__ x_hm4, int2* __restrict__ x_lo2,
    float* __restrict__ x_sc, int32_t* __restrict__ x_sumq,
    int B, int D
) {
    __shared__ int8_t sm_b[4][3][32];
    const int b = blockIdx.y, wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = blockIdx.x * 4 + wid, n_grp = D >> 5;
    if (b >= B || g >= n_grp) return;
    const float xv = apply_rot_warp<ROT_MODE, false>(__ldg(&in_f32[int64_t(b) * D + g * 32 + lane]), lane);
    warp_quant22_smem_write(
        xv, g, wid, lane, sm_b,
        x_hm4 + int64_t(b) * (D >> 3), x_lo2 + int64_t(b) * (D >> 3),
        x_sc + int64_t(b) * n_grp, x_sumq + int64_t(b) * n_grp);
}

// B=1 dp4a22 GEMV for U-1 / Block-H4 (1 row/warp or 2 rows/warp)
template<int TPR, int SPLIT_K>
__global__ __launch_bounds__(128, 10)
void gemv_b1_dp4a22_sm86(
    const int4* __restrict__ x_hm4, const int2* __restrict__ x_lo2,
    const float* __restrict__ x_sc, const int32_t* __restrict__ x_sumq,
    const uint4* __restrict__ w_u4, const uint32_t* __restrict__ w_sc_ecc,
    float* __restrict__ y_part, HoloSphereRazorCanary64* can, int M, int K
) {
    constexpr int ROWS_PER_CTA = 128 / TPR;
    const int tid = threadIdx.x, row_loc = tid / TPR, lane_r = tid & (TPR - 1);
    const int row = blockIdx.x * ROWS_PER_CTA + row_loc, sp = blockIdx.y, n_grp = K >> 5;
    const int g_per_sp = (SPLIT_K == 1) ? n_grp : ((n_grp + SPLIT_K - 1) / SPLIT_K);
    const int g_beg = (SPLIT_K == 1) ? 0 : (sp * g_per_sp);
    const int g_end = (SPLIT_K == 1) ? n_grp : min(n_grp, g_beg + g_per_sp);
    const bool act_row = (row < M);
    const uint4* row_w = act_row ? (w_u4 + int64_t(row) * n_grp) : nullptr;
    const uint32_t* row_s = act_row ? (w_sc_ecc + int64_t(row) * n_grp) : nullptr;
    float acc = 0.0f;
    #pragma unroll 1
    for (int g0 = g_beg; g0 < g_end; g0 += TPR) {
        const int g = g0 + lane_r;
        const bool in_g = (act_row && (g < g_end));
        uint4 wv = in_g ? __ldg(&row_w[g]) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t sce = in_g ? __ldg(&row_s[g]) : 0u;
        record_u4_secded72(wv, sce >> 16, can);
        if (in_g) {
            const uint32_t wwords[4] = {wv.x, wv.y, wv.z, wv.w};
            int32_t ih = 0, im = 0, il = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t u = wwords[j] ^ 0x88888888u;
                const int32_t we = static_cast<int32_t>(u & 0x0F0F0F0Fu);
                const int32_t wo = static_cast<int32_t>((u >> 4) & 0x0F0F0F0Fu);
                const int4 hm = __ldg(&x_hm4[g * 4 + j]);
                const int2 lo = __ldg(&x_lo2[g * 4 + j]);
                ih = dp4a_s32(we, hm.x, ih); ih = dp4a_s32(wo, hm.y, ih);
                im = dp4a_s32(we, hm.z, im); im = dp4a_s32(wo, hm.w, im);
                il = dp4a_s32(we, lo.x, il); il = dp4a_s32(wo, lo.y, il);
            }
            const uint16_t s_u16 = static_cast<uint16_t>(sce & 0xFFFFu);
            acc = fmaf(float(ih * 16384 + im * 128 + il - 8 * __ldg(&x_sumq[g])),
                       __half2float(*reinterpret_cast<const __half*>(&s_u16)) * __ldg(&x_sc[g]), acc);
        }
    }
    #pragma unroll
    for (int m = TPR >> 1; m >= 1; m >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
    if (act_row && lane_r == 0) {
        if constexpr (SPLIT_K == 1) y_part[row] = acc;
        else y_part[int64_t(sp) * M + row] = acc;
    }
}

template<int TPR, int SPLIT_K, int MAX_GRP>
__global__ __launch_bounds__(128, 10)
void gemv_b1_dp4a22_2row_smem_sk_sm86(
    const int4* __restrict__ x_hm4, const int2* __restrict__ x_lo2,
    const float* __restrict__ x_sc, const int32_t* __restrict__ x_sumq,
    const uint4* __restrict__ w_u4, const uint32_t* __restrict__ w_sc_ecc,
    float* __restrict__ y_part, HoloSphereRazorCanary64* can, int M, int K
) {
    __shared__ int4 sm_hm[MAX_GRP * 4];
    __shared__ int2 sm_lo[MAX_GRP * 4];
    __shared__ float sm_xsc[MAX_GRP];
    __shared__ int32_t sm_sq8[MAX_GRP];
    constexpr int RPC = (128 / TPR) * 2;
    const int tid = threadIdx.x, pair_id = tid / TPR, lane_r = tid & (TPR - 1);
    const int base_row = blockIdx.x * RPC + pair_id * 2, sp = blockIdx.y, n_grp = K >> 5;
    const int g_per_sp = (SPLIT_K == 1) ? n_grp : ((n_grp + SPLIT_K - 1) / SPLIT_K);
    const int g_beg = (SPLIT_K == 1) ? 0 : (sp * g_per_sp);
    const int g_end = (SPLIT_K == 1) ? n_grp : min(n_grp, g_beg + g_per_sp);
    const int g_cnt = (g_end > g_beg) ? (g_end - g_beg) : 0;
    if (g_cnt > MAX_GRP) {
        if (tid == 0 && can) { atomicAdd(&can->ded_cnt, 1u); atomicOr(&can->poisoned, 1u); }
        return;
    }
    for (int i = tid; i < g_cnt * 4; i += 128) {
        sm_hm[i] = __ldg(&x_hm4[g_beg * 4 + i]);
        sm_lo[i] = __ldg(&x_lo2[g_beg * 4 + i]);
    }
    if (tid < g_cnt) {
        sm_xsc[tid] = __ldg(&x_sc[g_beg + tid]);
        sm_sq8[tid] = 8 * __ldg(&x_sumq[g_beg + tid]);
    }
    __syncthreads();

    const bool act0 = (base_row < M), act1 = ((base_row + 1) < M);
    const uint4* rw0 = act0 ? (w_u4 + int64_t(base_row) * n_grp) : nullptr;
    const uint32_t* rs0 = act0 ? (w_sc_ecc + int64_t(base_row) * n_grp) : nullptr;
    float acc[2] = {0.0f, 0.0f};
    #pragma unroll 1
    for (int gl0 = 0; gl0 < g_cnt; gl0 += TPR) {
        const int gl = gl0 + lane_r;
        const bool in_g = (gl < g_cnt);
        const int g = g_beg + gl;
        uint4 w0 = (act0 && in_g) ? __ldg(&rw0[g]) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t se0 = (act0 && in_g) ? __ldg(&rs0[g]) : 0u;
        uint4 w1 = (act1 && in_g) ? __ldg(&rw0[int64_t(n_grp) + g]) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t se1 = (act1 && in_g) ? __ldg(&rs0[int64_t(n_grp) + g]) : 0u;
        record_u4_secded72(w0, se0 >> 16, can);
        record_u4_secded72(w1, se1 >> 16, can);
        if (in_g) {
            const uint32_t wwords[2][4] = {{w0.x, w0.y, w0.z, w0.w}, {w1.x, w1.y, w1.z, w1.w}};
            const uint32_t ses[2] = {se0, se1};
            const bool acts[2] = {act0, act1};
            int32_t ih[2] = {0, 0}, im[2] = {0, 0}, il[2] = {0, 0};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int4 hm = sm_hm[gl * 4 + j];
                const int2 lo = sm_lo[gl * 4 + j];
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    if (acts[r]) {
                        const uint32_t u = wwords[r][j] ^ 0x88888888u;
                        const int32_t we = static_cast<int32_t>(u & 0x0F0F0F0Fu);
                        const int32_t wo = static_cast<int32_t>((u >> 4) & 0x0F0F0F0Fu);
                        ih[r] = dp4a_s32(we, hm.x, ih[r]); ih[r] = dp4a_s32(wo, hm.y, ih[r]);
                        im[r] = dp4a_s32(we, hm.z, im[r]); im[r] = dp4a_s32(wo, hm.w, im[r]);
                        il[r] = dp4a_s32(we, lo.x, il[r]); il[r] = dp4a_s32(wo, lo.y, il[r]);
                    }
                }
            }
            const float xs = sm_xsc[gl];
            const int32_t xsq8 = sm_sq8[gl];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                if (acts[r]) {
                    const uint16_t s_u16 = static_cast<uint16_t>(ses[r] & 0xFFFFu);
                    acc[r] = fmaf(float(ih[r] * 16384 + im[r] * 128 + il[r] - xsq8),
                                  __half2float(*reinterpret_cast<const __half*>(&s_u16)) * xs, acc[r]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        float a = acc[r];
        #pragma unroll
        for (int m = TPR >> 1; m >= 1; m >>= 1) a += __shfl_xor_sync(0xFFFFFFFFu, a, m);
        const int row = base_row + r;
        if (lane_r == 0 && row < M) {
            if constexpr (SPLIT_K == 1) y_part[row] = a;
            else y_part[int64_t(sp) * M + row] = a;
        }
    }
}

__global__ __launch_bounds__(128, 10)
void gemv_b1_qkv_fused_2row_smem_sm86(
    const int4* __restrict__ x_hm4, const int2* __restrict__ x_lo2,
    const float* __restrict__ x_sc, const int32_t* __restrict__ x_sumq,
    const uint4* __restrict__ wq_u4, const uint32_t* __restrict__ wq_sc_ecc, int Mq, float* __restrict__ yq,
    const uint4* __restrict__ wk_u4, const uint32_t* __restrict__ wk_sc_ecc, int Mk, float* __restrict__ yk,
    const uint4* __restrict__ wv_u4, const uint32_t* __restrict__ wv_sc_ecc, int Mv, float* __restrict__ yv,
    HoloSphereRazorCanary64* can, int K
) {
    __shared__ int4 sm_hm[48 * 4];
    __shared__ int2 sm_lo[48 * 4];
    __shared__ float sm_xsc[48];
    __shared__ int32_t sm_sq8[48];
    const int bq = (Mq + 31) / 32, bk = (Mk + 31) / 32, n_grp = K >> 5;
    if (n_grp > 48) {
        if (threadIdx.x == 0 && can) { atomicAdd(&can->ded_cnt, 1u); atomicOr(&can->poisoned, 1u); }
        return;
    }
    const uint4* w_u4; const uint32_t* w_sc_ecc; float* y_out; int M_loc; int blk_loc;
    if (blockIdx.x < bq) { w_u4 = wq_u4; w_sc_ecc = wq_sc_ecc; y_out = yq; M_loc = Mq; blk_loc = blockIdx.x; }
    else if (blockIdx.x < bq + bk) { w_u4 = wk_u4; w_sc_ecc = wk_sc_ecc; y_out = yk; M_loc = Mk; blk_loc = blockIdx.x - bq; }
    else { w_u4 = wv_u4; w_sc_ecc = wv_sc_ecc; y_out = yv; M_loc = Mv; blk_loc = blockIdx.x - bq - bk; }

    const int tid = threadIdx.x;
    for (int i = tid; i < n_grp * 4; i += 128) {
        sm_hm[i] = __ldg(&x_hm4[i]);
        sm_lo[i] = __ldg(&x_lo2[i]);
    }
    if (tid < n_grp) {
        sm_xsc[tid] = __ldg(&x_sc[tid]);
        sm_sq8[tid] = 8 * __ldg(&x_sumq[tid]);
    }
    __syncthreads();

    const int pair_id = tid >> 3, lane_r = tid & 7, base_row = blk_loc * 32 + pair_id * 2;
    const bool act0 = (base_row < M_loc), act1 = ((base_row + 1) < M_loc);
    const uint4* rw0 = act0 ? (w_u4 + int64_t(base_row) * n_grp) : nullptr;
    const uint32_t* rs0 = act0 ? (w_sc_ecc + int64_t(base_row) * n_grp) : nullptr;
    float acc[2] = {0.0f, 0.0f};
    #pragma unroll 1
    for (int g0 = 0; g0 < n_grp; g0 += 8) {
        const int g = g0 + lane_r;
        const bool in_g = (g < n_grp);
        uint4 w0 = (act0 && in_g) ? __ldg(&rw0[g]) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t se0 = (act0 && in_g) ? __ldg(&rs0[g]) : 0u;
        uint4 w1 = (act1 && in_g) ? __ldg(&rw0[int64_t(n_grp) + g]) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t se1 = (act1 && in_g) ? __ldg(&rs0[int64_t(n_grp) + g]) : 0u;
        record_u4_secded72(w0, se0 >> 16, can);
        record_u4_secded72(w1, se1 >> 16, can);
        if (in_g) {
            const uint32_t wwords[2][4] = {{w0.x, w0.y, w0.z, w0.w}, {w1.x, w1.y, w1.z, w1.w}};
            const uint32_t ses[2] = {se0, se1};
            const bool acts[2] = {act0, act1};
            int32_t ih[2] = {0, 0}, im[2] = {0, 0}, il[2] = {0, 0};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int4 hm = sm_hm[g * 4 + j];
                const int2 lo = sm_lo[g * 4 + j];
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    if (acts[r]) {
                        const uint32_t u = wwords[r][j] ^ 0x88888888u;
                        const int32_t we = static_cast<int32_t>(u & 0x0F0F0F0Fu);
                        const int32_t wo = static_cast<int32_t>((u >> 4) & 0x0F0F0F0Fu);
                        ih[r] = dp4a_s32(we, hm.x, ih[r]); ih[r] = dp4a_s32(wo, hm.y, ih[r]);
                        im[r] = dp4a_s32(we, hm.z, im[r]); im[r] = dp4a_s32(wo, hm.w, im[r]);
                        il[r] = dp4a_s32(we, lo.x, il[r]); il[r] = dp4a_s32(wo, lo.y, il[r]);
                    }
                }
            }
            const float xs = sm_xsc[g];
            const int32_t xsq8 = sm_sq8[g];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                if (acts[r]) {
                    const uint16_t s_u16 = static_cast<uint16_t>(ses[r] & 0xFFFFu);
                    acc[r] = fmaf(float(ih[r] * 16384 + im[r] * 128 + il[r] - xsq8),
                                  __half2float(*reinterpret_cast<const __half*>(&s_u16)) * xs, acc[r]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        float a = acc[r];
        a += __shfl_xor_sync(0xFFFFFFFFu, a, 4);
        a += __shfl_xor_sync(0xFFFFFFFFu, a, 2);
        a += __shfl_xor_sync(0xFFFFFFFFu, a, 1);
        const int row = base_row + r;
        if (lane_r == 0 && row < M_loc) y_out[row] = a;
    }
}

template<int ROT_MODE>
__global__ __launch_bounds__(256, 5)
void gemv_b1_swiglu_rot_q22_smem_sm86(
    const int4* __restrict__ x_hm4, const int2* __restrict__ x_lo2,
    const float* __restrict__ x_sc, const int32_t* __restrict__ x_sumq,
    const uint4* __restrict__ wg_u4, const uint32_t* __restrict__ wg_sc_ecc,
    const uint4* __restrict__ wu_u4, const uint32_t* __restrict__ wu_sc_ecc,
    int4* __restrict__ out_hm4, int2* __restrict__ out_lo2,
    float* __restrict__ out_sc, int32_t* __restrict__ out_sumq,
    HoloSphereRazorCanary64* can, int M, int K
) {
    __shared__ int4 sm_hm[48 * 4];
    __shared__ int2 sm_lo[48 * 4];
    __shared__ float sm_xsc[48];
    __shared__ int32_t sm_sq8[48];
    __shared__ int8_t sm_b[8][3][32];
    __shared__ float sm_act[2][32];

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, n_grp = K >> 5;
    if (n_grp > 48) {
        if (tid == 0 && can) { atomicAdd(&can->ded_cnt, 1u); atomicOr(&can->poisoned, 1u); }
        return;
    }
    for (int i = tid; i < n_grp * 4; i += 256) {
        sm_hm[i] = __ldg(&x_hm4[i]);
        sm_lo[i] = __ldg(&x_lo2[i]);
    }
    if (tid < n_grp) {
        sm_xsc[tid] = __ldg(&x_sc[tid]);
        sm_sq8[tid] = 8 * __ldg(&x_sumq[tid]);
    }
    __syncthreads();

    const int g_out = blockIdx.x * 2 + (wid >> 2);
    const int sub = wid & 3;
    const int row_base = g_out * 32 + sub * 8;
    const int pair = lane >> 3, lr = lane & 7;
    const int r0 = row_base + pair * 2, r1 = r0 + 1;

    auto eval_pair = [&](const uint4* w_ptr, const uint32_t* s_ptr, float* out_acc) {
        out_acc[0] = 0.0f;
        out_acc[1] = 0.0f;
        for (int r = 0; r < 2; ++r) {
            const int row = r0 + r;
            const bool act = (row < M);
            const uint4* rw = act ? (w_ptr + int64_t(row) * n_grp) : nullptr;
            const uint32_t* rs = act ? (s_ptr + int64_t(row) * n_grp) : nullptr;
            float acc = 0.0f;
            #pragma unroll 1
            for (int g0 = 0; g0 < n_grp; g0 += 8) {
                const int g = g0 + lr;
                const bool in_g = (act && (g < n_grp));
                uint4 wv = in_g ? __ldg(&rw[g]) : make_uint4(0u,0u,0u,0u);
                const uint32_t se = in_g ? __ldg(&rs[g]) : 0u;
                record_u4_secded72(wv, se >> 16, can);
                if (in_g) {
                    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
                    int32_t ih = 0, im = 0, il = 0;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t u = ww[j] ^ 0x88888888u;
                        const int32_t we = static_cast<int32_t>(u & 0x0F0F0F0Fu);
                        const int32_t wo = static_cast<int32_t>((u >> 4) & 0x0F0F0F0Fu);
                        const int4 hm = sm_hm[g * 4 + j];
                        const int2 lo = sm_lo[g * 4 + j];
                        ih = dp4a_s32(we, hm.x, ih); ih = dp4a_s32(wo, hm.y, ih);
                        im = dp4a_s32(we, hm.z, im); im = dp4a_s32(wo, hm.w, im);
                        il = dp4a_s32(we, lo.x, il); il = dp4a_s32(wo, lo.y, il);
                    }
                    const uint16_t s16 = static_cast<uint16_t>(se & 0xFFFFu);
                    acc = fmaf(float(ih * 16384 + im * 128 + il - sm_sq8[g]),
                               __half2float(*reinterpret_cast<const __half*>(&s16)) * sm_xsc[g], acc);
                }
            }
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
            out_acc[r] = acc;
        }
    };

    float ag[2], au[2];
    eval_pair(wg_u4, wg_sc_ecc, ag);
    eval_pair(wu_u4, wu_sc_ecc, au);
    if (lr == 0) {
        sm_act[wid >> 2][sub * 8 + pair * 2 + 0] = (r0 < M) ? (silu_f32(ag[0]) * au[0]) : 0.0f;
        sm_act[wid >> 2][sub * 8 + pair * 2 + 1] = (r1 < M) ? (silu_f32(ag[1]) * au[1]) : 0.0f;
    }
    __syncthreads();
    if (sub == 0 && g_out < (M >> 5)) {
        const float xv = apply_rot_warp<ROT_MODE, false>(sm_act[wid >> 2][lane], lane);
        warp_quant22_smem_write(xv, g_out, wid, lane, sm_b, out_hm4, out_lo2, out_sc, out_sumq);
    }
}

// B=1 MXFP8 (E4M3FN + UE8M0 + 5x SECDED72) GEMV kernels for L0 and L27
template<int TPR, int SPLIT_K>
__global__ __launch_bounds__(128, 10)
void gemv_b1_mxfp8_sk_sm86(
    const float* __restrict__ x_in,
    const uint4* __restrict__ w_mx_u4, const uint2* __restrict__ w_mx_sc_ecc,
    float* __restrict__ y_part, HoloSphereRazorCanary64* can, int M, int K
) {
    constexpr int ROWS_PER_CTA = 128 / TPR;
    const int tid = threadIdx.x, row_loc = tid / TPR, lane_r = tid & (TPR - 1);
    const int row = blockIdx.x * ROWS_PER_CTA + row_loc, sp = blockIdx.y, n_grp = K >> 5;
    const int g_per_sp = (SPLIT_K == 1) ? n_grp : ((n_grp + SPLIT_K - 1) / SPLIT_K);
    const int g_beg = (SPLIT_K == 1) ? 0 : (sp * g_per_sp);
    const int g_end = (SPLIT_K == 1) ? n_grp : min(n_grp, g_beg + g_per_sp);
    const bool act_row = (row < M);
    const uint4* rw = act_row ? (w_mx_u4 + int64_t(row) * n_grp * 2) : nullptr;
    const uint2* rs = act_row ? (w_mx_sc_ecc + int64_t(row) * n_grp) : nullptr;
    float acc = 0.0f;
    #pragma unroll 1
    for (int g0 = g_beg; g0 < g_end; g0 += TPR) {
        const int g = g0 + lane_r;
        const bool in_g = (act_row && (g < g_end));
        uint4 w0 = in_g ? __ldg(&rw[g * 2 + 0]) : make_uint4(0u, 0u, 0u, 0u);
        uint4 w1 = in_g ? __ldg(&rw[g * 2 + 1]) : make_uint4(0u, 0u, 0u, 0u);
        const uint2 se = in_g ? __ldg(&rs[g]) : make_uint2(0u, 0u);
        uint32_t u_sc = se.y & 0xFFu;
        record_mxfp8_secded72(w0, w1, u_sc, se, can);
        if (in_g) {
            const float sc = ue8m0_u8_to_f32(u_sc);
            const uint32_t ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            const int k0 = g * 32;
            float ga = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t wj = ww[j];
                const float4 xf = __ldg(reinterpret_cast<const float4*>(x_in + k0 + j * 4));
                ga = fmaf(e4m3fn_u8_to_f32((wj >> 0) & 0xFFu), xf.x, ga);
                ga = fmaf(e4m3fn_u8_to_f32((wj >> 8) & 0xFFu), xf.y, ga);
                ga = fmaf(e4m3fn_u8_to_f32((wj >> 16) & 0xFFu), xf.z, ga);
                ga = fmaf(e4m3fn_u8_to_f32((wj >> 24) & 0xFFu), xf.w, ga);
            }
            acc = fmaf(ga, sc, acc);
        }
    }
    #pragma unroll
    for (int m = TPR >> 1; m >= 1; m >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
    if (act_row && lane_r == 0) {
        if constexpr (SPLIT_K == 1) y_part[row] = acc;
        else y_part[int64_t(sp) * M + row] = acc;
    }
}

__global__ __launch_bounds__(128, 10)
void gemv_b1_mxfp8_qkv_sm86(
    const float* __restrict__ x_in,
    const uint4* __restrict__ wq_u4, const uint2* __restrict__ wq_sc, int Mq, float* __restrict__ yq,
    const uint4* __restrict__ wk_u4, const uint2* __restrict__ wk_sc, int Mk, float* __restrict__ yk,
    const uint4* __restrict__ wv_u4, const uint2* __restrict__ wv_sc, int Mv, float* __restrict__ yv,
    HoloSphereRazorCanary64* can, int K
) {
    __shared__ float sm_x[1536];
    const int tid = threadIdx.x;
    for (int i = tid; i < K; i += 128) sm_x[i] = __ldg(&x_in[i]);
    __syncthreads();
    const int bq = (Mq + 15) / 16, bk = (Mk + 15) / 16, n_grp = K >> 5;
    const uint4* w_u4; const uint2* w_sc; float* y_out; int M_loc; int blk_loc;
    if (blockIdx.x < bq) { w_u4 = wq_u4; w_sc = wq_sc; y_out = yq; M_loc = Mq; blk_loc = blockIdx.x; }
    else if (blockIdx.x < bq + bk) { w_u4 = wk_u4; w_sc = wk_sc; y_out = yk; M_loc = Mk; blk_loc = blockIdx.x - bq; }
    else { w_u4 = wv_u4; w_sc = wv_sc; y_out = yv; M_loc = Mv; blk_loc = blockIdx.x - bq - bk; }

    const int row = blk_loc * 16 + (tid >> 3), lr = tid & 7;
    const bool act = (row < M_loc);
    const uint4* rw = act ? (w_u4 + int64_t(row) * n_grp * 2) : nullptr;
    const uint2* rs = act ? (w_sc + int64_t(row) * n_grp) : nullptr;
    float acc = 0.0f;
    #pragma unroll 1
    for (int g0 = 0; g0 < n_grp; g0 += 8) {
        const int g = g0 + lr;
        const bool in_g = (act && (g < n_grp));
        uint4 w0 = in_g ? __ldg(&rw[g * 2 + 0]) : make_uint4(0u, 0u, 0u, 0u);
        uint4 w1 = in_g ? __ldg(&rw[g * 2 + 1]) : make_uint4(0u, 0u, 0u, 0u);
        const uint2 se = in_g ? __ldg(&rs[g]) : make_uint2(0u, 0u);
        uint32_t u_sc = se.y & 0xFFu;
        record_mxfp8_secded72(w0, w1, u_sc, se, can);
        if (in_g) {
            const float sc = ue8m0_u8_to_f32(u_sc);
            const uint32_t ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            const int k0 = g * 32;
            float ga = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t wj = ww[j];
                const float4 xf = *reinterpret_cast<const float4*>(&sm_x[k0 + j * 4]);
                ga = fmaf(e4m3fn_u8_to_f32((wj >> 0) & 0xFFu), xf.x, ga);
                ga = fmaf(e4m3fn_u8_to_f32((wj >> 8) & 0xFFu), xf.y, ga);
                ga = fmaf(e4m3fn_u8_to_f32((wj >> 16) & 0xFFu), xf.z, ga);
                ga = fmaf(e4m3fn_u8_to_f32((wj >> 24) & 0xFFu), xf.w, ga);
            }
            acc = fmaf(ga, sc, acc);
        }
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    if (act && lr == 0) y_out[row] = acc;
}

__global__ __launch_bounds__(256, 5)
void gemv_b1_mxfp8_swiglu_sm86(
    const float* __restrict__ x_in,
    const uint4* __restrict__ wg_u4, const uint2* __restrict__ wg_sc,
    const uint4* __restrict__ wu_u4, const uint2* __restrict__ wu_sc,
    float* __restrict__ out_f32, HoloSphereRazorCanary64* can, int M, int K
) {
    __shared__ float sm_x[1536];
    const int tid = threadIdx.x, n_grp = K >> 5;
    for (int i = tid; i < K; i += 256) sm_x[i] = __ldg(&x_in[i]);
    __syncthreads();

    const int row = blockIdx.x * 32 + (tid >> 3), lr = tid & 7;
    const bool act = (row < M);
    auto eval_mxfp8_row = [&](const uint4* w_ptr, const uint2* s_ptr) -> float {
        const uint4* rw = act ? (w_ptr + int64_t(row) * n_grp * 2) : nullptr;
        const uint2* rs = act ? (s_ptr + int64_t(row) * n_grp) : nullptr;
        float acc = 0.0f;
        #pragma unroll 1
        for (int g0 = 0; g0 < n_grp; g0 += 8) {
            const int g = g0 + lr;
            const bool in_g = (act && (g < n_grp));
            uint4 w0 = in_g ? __ldg(&rw[g * 2 + 0]) : make_uint4(0u,0u,0u,0u);
            uint4 w1 = in_g ? __ldg(&rw[g * 2 + 1]) : make_uint4(0u,0u,0u,0u);
            const uint2 sg = in_g ? __ldg(&rs[g]) : make_uint2(0u, 0u);
            uint32_t u_sc = sg.y & 0xFFu;
            record_mxfp8_secded72(w0, w1, u_sc, sg, can);
            if (in_g) {
                const float sc = ue8m0_u8_to_f32(u_sc);
                const uint32_t ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                const int k0 = g * 32;
                float ga = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t wj = ww[j];
                    const float4 xf = *reinterpret_cast<const float4*>(&sm_x[k0 + j * 4]);
                    ga = fmaf(e4m3fn_u8_to_f32((wj >> 0) & 0xFFu), xf.x, ga);
                    ga = fmaf(e4m3fn_u8_to_f32((wj >> 8) & 0xFFu), xf.y, ga);
                    ga = fmaf(e4m3fn_u8_to_f32((wj >> 16) & 0xFFu), xf.z, ga);
                    ga = fmaf(e4m3fn_u8_to_f32((wj >> 24) & 0xFFu), xf.w, ga);
                }
                acc = fmaf(ga, sc, acc);
            }
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        return acc;
    };
    const float ag = eval_mxfp8_row(wg_u4, wg_sc);
    const float au = eval_mxfp8_row(wu_u4, wu_sc);
    if (act && lr == 0) out_f32[row] = silu_f32(ag) * au;
}

// Qwen2 QKV Bias + Half-Split RoPE + BF16 KV Write (supports B=1 and B=16)
__global__ __launch_bounds__(128, 10)
void qkv_bias_rope_kv_write_sm86(
    float* __restrict__ q_buf, const float* __restrict__ k_buf, const float* __restrict__ v_buf,
    const float* __restrict__ b_q, const float* __restrict__ b_k, const float* __restrict__ b_v,
    const float* __restrict__ inv_freq, void* __restrict__ k_cache, void* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos, int B, int n_heads, int n_kv_heads, int hd, int T_cap
) {
    const int blk = blockIdx.x, b = blockIdx.y;
    if (b >= B) return;
    const int tid = threadIdx.x, pos = d_pos[b];
    if (pos < 0 || pos >= T_cap) return;
    const int ts = pos % T_cap, half_hd = hd >> 1;
    const float attn_scale = 0.08838834764831845f;  // 1 / sqrt(128)
    if (blk < n_heads) {
        const int h = blk;
        float* qh = q_buf + (int64_t(b) * n_heads + h) * hd;
        const float* bqh = b_q + h * hd;
        if (tid < half_hd) {
            const float x0 = qh[tid] + __ldg(&bqh[tid]);
            const float x1 = qh[tid + half_hd] + __ldg(&bqh[tid + half_hd]);
            const float ang = float(pos) * __ldg(&inv_freq[tid]);
            float sn, cs; __sincosf(ang, &sn, &cs);
            qh[tid]           = (x0 * cs - x1 * sn) * attn_scale;
            qh[tid + half_hd] = (x1 * cs + x0 * sn) * attn_scale;
        }
    } else {
        const int kvh = blk - n_heads;
        if (kvh >= n_kv_heads) return;
        const float* kh = k_buf + (int64_t(b) * n_kv_heads + kvh) * hd;
        const float* vh = v_buf + (int64_t(b) * n_kv_heads + kvh) * hd;
        const float* bkh = b_k + kvh * hd;
        const float* bvh = b_v + kvh * hd;
        const int64_t kv_off = (int64_t(b) * T_cap + ts) * (n_kv_heads * hd) + int64_t(kvh) * hd;
        uint16_t* dst_k = reinterpret_cast<uint16_t*>(k_cache) + kv_off;
        uint16_t* dst_v = reinterpret_cast<uint16_t*>(v_cache) + kv_off;
        if (tid < half_hd) {
            const float x0 = kh[tid] + __ldg(&bkh[tid]);
            const float x1 = kh[tid + half_hd] + __ldg(&bkh[tid + half_hd]);
            const float ang = float(pos) * __ldg(&inv_freq[tid]);
            float sn, cs; __sincosf(ang, &sn, &cs);
            const __nv_bfloat16 k0 = __float2bfloat16(x0 * cs - x1 * sn);
            const __nv_bfloat16 k1 = __float2bfloat16(x1 * cs + x0 * sn);
            const __nv_bfloat16 v0 = __float2bfloat16(vh[tid] + __ldg(&bvh[tid]));
            const __nv_bfloat16 v1 = __float2bfloat16(vh[tid + half_hd] + __ldg(&bvh[tid + half_hd]));
            dst_k[tid]           = *reinterpret_cast<const uint16_t*>(&k0);
            dst_k[tid + half_hd] = *reinterpret_cast<const uint16_t*>(&k1);
            dst_v[tid]           = *reinterpret_cast<const uint16_t*>(&v0);
            dst_v[tid + half_hd] = *reinterpret_cast<const uint16_t*>(&v1);
        }
    }
}

template<int SPLIT_T>
__global__ __launch_bounds__(128, 10)
void attention_kv_split_qwen2_sm86(
    const float* __restrict__ q_buf, const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    float* __restrict__ out_part, float* __restrict__ m_part, float* __restrict__ l_part,
    const int32_t* __restrict__ d_pos, int B, int n_heads, int n_kv_heads, int hd, int T_cap
) {
    __shared__ float smem_q[128], smem_m[4], smem_l[4], smem_v[4][128];
    const int h = blockIdx.x, b = blockIdx.y % B, sp = blockIdx.y / B;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int kv_h = h / (n_heads / n_kv_heads), pos = d_pos[b];
    const int pos_clamped = (pos >= 0 && pos < T_cap) ? pos : -1;
    const int t_per = (pos_clamped >= 0) ? (((pos_clamped + 1) + SPLIT_T - 1) / SPLIT_T) : 0;
    const int t_beg = sp * t_per, t_end = (pos_clamped >= 0) ? min(pos_clamped + 1, t_beg + t_per) : 0;

    const float* qh = q_buf + (int64_t(b) * n_heads + h) * hd;
    if (tid < hd) smem_q[tid] = __ldg(&qh[tid]);
    __syncthreads();

    float ov[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float wm = -1e30f, wl = 0.0f;
    const int t_stride = n_kv_heads * hd;

    for (int t = t_beg + wid; t < t_end; t += 4) {
        const int ts = t % T_cap;
        const int64_t kv_off = (int64_t(b) * T_cap + ts) * t_stride + int64_t(kv_h) * hd;
        float dot = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int d = s * 32 + lane;
            const uint16_t kb = __ldg(reinterpret_cast<const uint16_t*>(k_cache) + kv_off + d);
            const float kv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&kb));
            dot = fmaf(smem_q[d], kv, dot);
        }
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, m);
        const float mn = fmaxf(wm, dot), al = (wl > 0.0f) ? expf(wm - mn) : 0.0f, p = expf(dot - mn);
        wl = wl * al + p; wm = mn;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int d = s * 32 + lane;
            const uint16_t vb = __ldg(reinterpret_cast<const uint16_t*>(v_cache) + kv_off + d);
            const float vv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&vb));
            ov[s] = fmaf(p, vv, ov[s] * al);
        }
    }
    if (lane == 0) { smem_m[wid] = wm; smem_l[wid] = wl; }
    __syncthreads();
    float ma = smem_m[0];
    #pragma unroll
    for (int w = 1; w < 4; ++w) ma = fmaxf(ma, smem_m[w]);
    float la = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) if (smem_l[w] > 0.0f) la += smem_l[w] * expf(smem_m[w] - ma);
    const float ms = (wl > 0.0f) ? expf(wm - ma) : 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) smem_v[wid][s * 32 + lane] = ov[s] * ms;
    __syncthreads();

    if constexpr (SPLIT_T == 1) {
        float* oh = out_part + (int64_t(b) * n_heads + h) * hd;
        const float inv_l = (la > 0.0f) ? (1.0f / la) : 0.0f;
        if (tid < hd) oh[tid] = ((smem_v[0][tid] + smem_v[1][tid]) + (smem_v[2][tid] + smem_v[3][tid])) * inv_l;
    } else {
        float* oh = out_part + ((int64_t(sp) * B + b) * n_heads + h) * hd;
        if (tid < hd) oh[tid] = (smem_v[0][tid] + smem_v[1][tid]) + (smem_v[2][tid] + smem_v[3][tid]);
        if (tid == 0) { m_part[(sp * B + b) * n_heads + h] = ma; l_part[(sp * B + b) * n_heads + h] = la; }
    }
}

template<int SPLIT_T, int ROT_MODE>
__global__ __launch_bounds__(128, 10)
void attention_merge_rot_q22_qwen2_sm86(
    const float* __restrict__ out_part, const float* __restrict__ m_part, const float* __restrict__ l_part,
    int4* __restrict__ x_hm4, int2* __restrict__ x_lo2, float* __restrict__ x_sc, int32_t* __restrict__ x_sumq,
    float* __restrict__ raw_out, bool write_raw_only, int B, int n_heads, int hd
) {
    __shared__ int8_t sm_b[4][3][32];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, b = blockIdx.y, g = blockIdx.x * 4 + wid;
    const int D = n_heads * hd, n_grp = D >> 5;
    if (g >= n_grp || b >= B) return;
    const int idx = g * 32 + lane, h = idx / hd;
    float ma = -1e30f, ms[SPLIT_T], ls[SPLIT_T];
    #pragma unroll
    for (int sp = 0; sp < SPLIT_T; ++sp) {
        ms[sp] = m_part[(sp * B + b) * n_heads + h];
        ls[sp] = l_part[(sp * B + b) * n_heads + h];
        if (ls[sp] > 0.0f) ma = fmaxf(ma, ms[sp]);
    }
    float la = 0.0f, acc = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < SPLIT_T; ++sp) {
        const float w = (ls[sp] > 0.0f) ? expf(ms[sp] - ma) : 0.0f;
        la += ls[sp] * w;
        acc = fmaf(w, out_part[(int64_t(sp) * B + b) * D + idx], acc);
    }
    const float val = (la > 0.0f) ? (acc / la) : 0.0f;
    if (write_raw_only) {
        raw_out[int64_t(b) * D + idx] = val;
        return;
    }
    const float xv = apply_rot_warp<ROT_MODE, false>(val, lane);
    warp_quant22_smem_write(
        xv, g, wid, lane, sm_b,
        x_hm4 + int64_t(b) * (D >> 3), x_lo2 + int64_t(b) * (D >> 3),
        x_sc + int64_t(b) * n_grp, x_sumq + int64_t(b) * n_grp);
}

// B=16 Norm & FP16-split kernels
__global__ __launch_bounds__(128, 10)
void norm_b16_smem_stageA_sm86(
    const float* __restrict__ val_part, int n_sp,
    const float* res_in, const float* __restrict__ nw_pre,
    float* res_out, float* __restrict__ norm_out, int B, int D, float eps
) {
    __shared__ float sm_h[1536];
    __shared__ float smem[4];
    const int b = blockIdx.x, tid = threadIdx.x;
    const float* rb = res_in ? (res_in + int64_t(b) * D) : nullptr;
    float* ro = res_out ? (res_out + int64_t(b) * D) : nullptr;
    float* no = norm_out + int64_t(b) * D;
    float ss_pre = 0.0f;
    for (int d = tid; d < D; d += 128) {
        float v = 0.0f;
        for (int sp = 0; sp < n_sp; ++sp) v += val_part[(int64_t(sp) * B + b) * D + d];
        const float h = rb ? (rb[d] + v) : v;
        if (ro) ro[d] = h;
        sm_h[d] = h;
        if (nw_pre) ss_pre = fmaf(h, h, ss_pre);
    }
    const float inv_pre = nw_pre ? float(1.0 / sqrt(double(tree_reduce_128_sm86(ss_pre, smem)) / double(D) + double(eps))) : 1.0f;
    for (int d = tid; d < D; d += 128) no[d] = nw_pre ? (sm_h[d] * inv_pre * nw_pre[d]) : sm_h[d];
}

template<bool APPLY_ROT, int ROT_MODE>
__global__ __launch_bounds__(128, 10)
void fp16split_b16_coalesced_sm86(
    const float* __restrict__ norm_in, __half* __restrict__ x_hi_T, __half* __restrict__ x_lo_T, int B, int D
) {
    __shared__ uint16_t sm_hi[32][16];
    __shared__ uint16_t sm_lo[32][16];
    const int g = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, idx = g * 32 + lane;
    for (int b = wid; b < 16; b += 4) {
        uint16_t u_hi = 0u, u_lo = 0u;
        if (b < B) {
            const float raw = __ldg(&norm_in[int64_t(b) * D + idx]);
            const float xv = APPLY_ROT ? apply_rot_warp<ROT_MODE, false>(raw, lane) : raw;
            const __half h0 = __float2half(xv);
            const __half h1 = __float2half(xv - __half2float(h0));
            u_hi = *reinterpret_cast<const uint16_t*>(&h0); u_lo = *reinterpret_cast<const uint16_t*>(&h1);
        }
        sm_hi[lane][b] = u_hi; sm_lo[lane][b] = u_lo;
    }
    __syncthreads();
    if (tid < 64) {
        const int r = tid >> 1, c8 = (tid & 1) * 8, k = g * 32 + r;
        *reinterpret_cast<uint4*>(x_hi_T + int64_t(k) * 16 + c8) = *reinterpret_cast<const uint4*>(&sm_hi[r][c8]);
        *reinterpret_cast<uint4*>(x_lo_T + int64_t(k) * 16 + c8) = *reinterpret_cast<const uint4*>(&sm_lo[r][c8]);
    }
}

template<bool APPLY_ROT, int ROT_MODE>
__global__ __launch_bounds__(128, 10)
void fused_swiglu_b16_rot_fp16split_sm86(
    const float* __restrict__ a_in, const float* __restrict__ b_in,
    __half* __restrict__ x_hi_T, __half* __restrict__ x_lo_T, int B, int D
) {
    __shared__ uint16_t sm_hi[32][16];
    __shared__ uint16_t sm_lo[32][16];
    const int g = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, idx = g * 32 + lane;
    for (int b = wid; b < 16; b += 4) {
        uint16_t u_hi = 0u, u_lo = 0u;
        if (b < B) {
            const float av = __ldg(&a_in[int64_t(b) * D + idx]);
            const float bv = __ldg(&b_in[int64_t(b) * D + idx]);
            const float sw = silu_f32(av) * bv;
            const float xv = APPLY_ROT ? apply_rot_warp<ROT_MODE, false>(sw, lane) : sw;
            const __half h0 = __float2half(xv);
            const __half h1 = __float2half(xv - __half2float(h0));
            u_hi = *reinterpret_cast<const uint16_t*>(&h0); u_lo = *reinterpret_cast<const uint16_t*>(&h1);
        }
        sm_hi[lane][b] = u_hi; sm_lo[lane][b] = u_lo;
    }
    __syncthreads();
    if (tid < 64) {
        const int r = tid >> 1, c8 = (tid & 1) * 8, k = g * 32 + r;
        *reinterpret_cast<uint4*>(x_hi_T + int64_t(k) * 16 + c8) = *reinterpret_cast<const uint4*>(&sm_hi[r][c8]);
        *reinterpret_cast<uint4*>(x_lo_T + int64_t(k) * 16 + c8) = *reinterpret_cast<const uint4*>(&sm_lo[r][c8]);
    }
}

// B=16 HMMA U-1 / Block-H4 kernels with SECDED(72,64) across all (bt, b0) tiles
template<int SPLIT_K>
__global__ __launch_bounds__(128, 10)
void gemm_b16_hmma_64x16_k64_sk_sm86(
    const __half* __restrict__ x_hi_T, const __half* __restrict__ x_lo_T,
    const uint4* __restrict__ w_u4, const uint32_t* __restrict__ w_sc_ecc,
    float* __restrict__ y_out, HoloSphereRazorCanary64* can, int B, int M, int K
) {
    __shared__ __half smem_wf16[64][72];
    __shared__ float smem_sc[64][2];
    __shared__ __half smem_x_hi[64][24];
    __shared__ __half smem_x_lo[64][24];
    const int cta_row0 = blockIdx.x * 64, sp = blockIdx.y;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, wm = wid >> 1, wn = wid & 1, n_grp = K >> 5;
    const int g_per_sp = (SPLIT_K == 1) ? n_grp : (((n_grp + SPLIT_K - 1) / SPLIT_K + 1) & ~1);
    const int g_beg = (SPLIT_K == 1) ? 0 : (sp * g_per_sp);
    const int g_end = (SPLIT_K == 1) ? n_grp : min(n_grp, g_beg + g_per_sp);
    float acc0[4] = {0,0,0,0}, acc1[4] = {0,0,0,0};
    #pragma unroll 1
    for (int g0 = g_beg; g0 < g_end; g0 += 2) {
        const int r_loc = tid >> 1, g_loc = tid & 1, r_glob = cta_row0 + r_loc, g_glob = g0 + g_loc;
        const bool act = (r_glob < M) && (g_glob < g_end);
        uint4 wv = act ? __ldg(&w_u4[int64_t(r_glob) * n_grp + g_glob]) : make_uint4(0u,0u,0u,0u);
        const uint32_t sce = act ? __ldg(&w_sc_ecc[int64_t(r_glob) * n_grp + g_glob]) : 0u;
        record_u4_secded72(wv, sce >> 16, can);
        const uint16_t sc_u16 = static_cast<uint16_t>(sce & 0xFFFFu);
        smem_sc[r_loc][g_loc] = act ? __half2float(*reinterpret_cast<const __half*>(&sc_u16)) : 0.0f;
        uint32_t h0[4], h1[4], h2[4], h3[4];
        decode8_to_h2(wv.x, h0); decode8_to_h2(wv.y, h1); decode8_to_h2(wv.z, h2); decode8_to_h2(wv.w, h3);
        uint32_t* dst = reinterpret_cast<uint32_t*>(&smem_wf16[r_loc][g_loc * 32]);
        dst[0]=h0[0]; dst[1]=h0[1]; dst[2]=h0[2]; dst[3]=h0[3];
        dst[4]=h1[0]; dst[5]=h1[1]; dst[6]=h1[2]; dst[7]=h1[3];
        dst[8]=h2[0]; dst[9]=h2[1]; dst[10]=h2[2]; dst[11]=h2[3];
        dst[12]=h3[0]; dst[13]=h3[1]; dst[14]=h3[2]; dst[15]=h3[3];
        const int kl = tid >> 1, b8 = (tid & 1) * 8, k_glob = g0 * 32 + kl;
        if (k_glob < K) {
            *reinterpret_cast<uint4*>(&smem_x_hi[kl][b8]) = __ldg(reinterpret_cast<const uint4*>(x_hi_T + int64_t(k_glob) * 16 + b8));
            *reinterpret_cast<uint4*>(&smem_x_lo[kl][b8]) = __ldg(reinterpret_cast<const uint4*>(x_lo_T + int64_t(k_glob) * 16 + b8));
        }
        __syncthreads();
        #pragma unroll
        for (int gl = 0; gl < 2; ++gl) {
            if (g0 + gl >= g_end) break;
            float ga0[4] = {0,0,0,0}, ga1[4] = {0,0,0,0};
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int ko = gl * 32 + ks * 16;
                uint32_t ra0[4], ra1[4], rbh[2], rbl[2];
                ldmatrix_x4(ra0, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_wf16[wm * 32 +  0 + (lane & 15)][ko + ((lane >> 4) * 8)])));
                ldmatrix_x4(ra1, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_wf16[wm * 32 + 16 + (lane & 15)][ko + ((lane >> 4) * 8)])));
                const int br = ko + (lane & 15);
                ldmatrix_x2_trans(rbh, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_x_hi[br][wn * 8])));
                ldmatrix_x2_trans(rbl, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_x_lo[br][wn * 8])));
                mma_m16n8k16_f16(ga0, ra0, rbh, ga0); mma_m16n8k16_f16(ga0, ra0, rbl, ga0);
                mma_m16n8k16_f16(ga1, ra1, rbh, ga1); mma_m16n8k16_f16(ga1, ra1, rbl, ga1);
            }
            const int mr = wm * 32 + (lane >> 2);
            const float s0 = smem_sc[mr + 0][gl], s1 = smem_sc[mr + 8][gl], s2 = smem_sc[mr + 16][gl], s3 = smem_sc[mr + 24][gl];
            acc0[0] = fmaf(ga0[0], s0, acc0[0]); acc0[1] = fmaf(ga0[1], s0, acc0[1]);
            acc0[2] = fmaf(ga0[2], s1, acc0[2]); acc0[3] = fmaf(ga0[3], s1, acc0[3]);
            acc1[0] = fmaf(ga1[0], s2, acc1[0]); acc1[1] = fmaf(ga1[1], s2, acc1[1]);
            acc1[2] = fmaf(ga1[2], s3, acc1[2]); acc1[3] = fmaf(ga1[3], s3, acc1[3]);
        }
        __syncthreads();
    }
    const int r0 = cta_row0 + wm * 32 + (lane >> 2), c0 = wn * 8 + (lane & 3) * 2;
    auto st2 = [&](int r, float v0, float v1) {
        if (r < M) {
            if (c0 + 0 < B) y_out[(int64_t(sp) * B + c0 + 0) * M + r] = v0;
            if (c0 + 1 < B) y_out[(int64_t(sp) * B + c0 + 1) * M + r] = v1;
        }
    };
    st2(r0 + 0, acc0[0], acc0[1]); st2(r0 + 8, acc0[2], acc0[3]);
    st2(r0 + 16, acc1[0], acc1[1]); st2(r0 + 24, acc1[2], acc1[3]);
}

__global__ __launch_bounds__(128, 10)
void gemm_b16_hmma_64x16_k64_pair_sm86(
    const __half* __restrict__ x_hi_T, const __half* __restrict__ x_lo_T,
    const uint4* __restrict__ w0_u4, const uint32_t* __restrict__ w0_sc_ecc, float* __restrict__ y0,
    const uint4* __restrict__ w1_u4, const uint32_t* __restrict__ w1_sc_ecc, float* __restrict__ y1,
    HoloSphereRazorCanary64* can, int B, int M_each, int K
) {
    __shared__ __half smem_wf16[64][72];
    __shared__ float smem_sc[64][2];
    __shared__ __half smem_x_hi[64][24];
    __shared__ __half smem_x_lo[64][24];
    const int blk_each = (M_each + 63) / 64, is1 = (blockIdx.x >= blk_each);
    const uint4* w_u4 = is1 ? w1_u4 : w0_u4; const uint32_t* w_sc_ecc = is1 ? w1_sc_ecc : w0_sc_ecc;
    float* y_out = is1 ? y1 : y0;
    const int cta_row0 = (is1 ? (blockIdx.x - blk_each) : blockIdx.x) * 64;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, wm = wid >> 1, wn = wid & 1, n_grp = K >> 5;
    float acc0[4] = {0,0,0,0}, acc1[4] = {0,0,0,0};
    #pragma unroll 1
    for (int g0 = 0; g0 < n_grp; g0 += 2) {
        const int r_loc = tid >> 1, g_loc = tid & 1, r_glob = cta_row0 + r_loc, g_glob = g0 + g_loc;
        const bool act = (r_glob < M_each) && (g_glob < n_grp);
        uint4 wv = act ? __ldg(&w_u4[int64_t(r_glob) * n_grp + g_glob]) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t sce = act ? __ldg(&w_sc_ecc[int64_t(r_glob) * n_grp + g_glob]) : 0u;
        record_u4_secded72(wv, sce >> 16, can);
        const uint16_t sc_u16 = static_cast<uint16_t>(sce & 0xFFFFu);
        smem_sc[r_loc][g_loc] = act ? __half2float(*reinterpret_cast<const __half*>(&sc_u16)) : 0.0f;
        uint32_t h0[4], h1[4], h2[4], h3[4];
        decode8_to_h2(wv.x, h0); decode8_to_h2(wv.y, h1); decode8_to_h2(wv.z, h2); decode8_to_h2(wv.w, h3);
        uint32_t* dst = reinterpret_cast<uint32_t*>(&smem_wf16[r_loc][g_loc * 32]);
        dst[0]=h0[0]; dst[1]=h0[1]; dst[2]=h0[2]; dst[3]=h0[3];
        dst[4]=h1[0]; dst[5]=h1[1]; dst[6]=h1[2]; dst[7]=h1[3];
        dst[8]=h2[0]; dst[9]=h2[1]; dst[10]=h2[2]; dst[11]=h2[3];
        dst[12]=h3[0]; dst[13]=h3[1]; dst[14]=h3[2]; dst[15]=h3[3];
        const int kl = tid >> 1, b8 = (tid & 1) * 8, k_glob = g0 * 32 + kl;
        if (k_glob < K) {
            *reinterpret_cast<uint4*>(&smem_x_hi[kl][b8]) = __ldg(reinterpret_cast<const uint4*>(x_hi_T + int64_t(k_glob) * 16 + b8));
            *reinterpret_cast<uint4*>(&smem_x_lo[kl][b8]) = __ldg(reinterpret_cast<const uint4*>(x_lo_T + int64_t(k_glob) * 16 + b8));
        }
        __syncthreads();
        #pragma unroll
        for (int gl = 0; gl < 2; ++gl) {
            if (g0 + gl >= n_grp) break;
            float ga0[4] = {0,0,0,0}, ga1[4] = {0,0,0,0};
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int ko = gl * 32 + ks * 16;
                uint32_t ra0[4], ra1[4], rbh[2], rbl[2];
                ldmatrix_x4(ra0, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_wf16[wm * 32 +  0 + (lane & 15)][ko + ((lane >> 4) * 8)])));
                ldmatrix_x4(ra1, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_wf16[wm * 32 + 16 + (lane & 15)][ko + ((lane >> 4) * 8)])));
                const int br = ko + (lane & 15);
                ldmatrix_x2_trans(rbh, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_x_hi[br][wn * 8])));
                ldmatrix_x2_trans(rbl, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_x_lo[br][wn * 8])));
                mma_m16n8k16_f16(ga0, ra0, rbh, ga0); mma_m16n8k16_f16(ga0, ra0, rbl, ga0);
                mma_m16n8k16_f16(ga1, ra1, rbh, ga1); mma_m16n8k16_f16(ga1, ra1, rbl, ga1);
            }
            const int mr = wm * 32 + (lane >> 2);
            const float s0 = smem_sc[mr + 0][gl], s1 = smem_sc[mr + 8][gl], s2 = smem_sc[mr + 16][gl], s3 = smem_sc[mr + 24][gl];
            acc0[0] = fmaf(ga0[0], s0, acc0[0]); acc0[1] = fmaf(ga0[1], s0, acc0[1]);
            acc0[2] = fmaf(ga0[2], s1, acc0[2]); acc0[3] = fmaf(ga0[3], s1, acc0[3]);
            acc1[0] = fmaf(ga1[0], s2, acc1[0]); acc1[1] = fmaf(ga1[1], s2, acc1[1]);
            acc1[2] = fmaf(ga1[2], s3, acc1[2]); acc1[3] = fmaf(ga1[3], s3, acc1[3]);
        }
        __syncthreads();
    }
    const int r0 = cta_row0 + wm * 32 + (lane >> 2), c0 = wn * 8 + (lane & 3) * 2;
    auto st2 = [&](int r, float v0, float v1) {
        if (r < M_each) {
            if (c0 + 0 < B) y_out[int64_t(c0 + 0) * M_each + r] = v0;
            if (c0 + 1 < B) y_out[int64_t(c0 + 1) * M_each + r] = v1;
        }
    };
    st2(r0 + 0, acc0[0], acc0[1]); st2(r0 + 8, acc0[2], acc0[3]);
    st2(r0 + 16, acc1[0], acc1[1]); st2(r0 + 24, acc1[2], acc1[3]);
}

__global__ __launch_bounds__(128, 10)
void gemm_b16_hmma_64x16_k64_qkv_sm86(
    const __half* __restrict__ x_hi_T, const __half* __restrict__ x_lo_T,
    const uint4* __restrict__ wq_u4, const uint32_t* __restrict__ wq_sc_ecc, int Mq, float* __restrict__ yq,
    const uint4* __restrict__ wk_u4, const uint32_t* __restrict__ wk_sc_ecc, int Mk, float* __restrict__ yk,
    const uint4* __restrict__ wv_u4, const uint32_t* __restrict__ wv_sc_ecc, int Mv, float* __restrict__ yv,
    HoloSphereRazorCanary64* can, int B, int K
) {
    __shared__ __half smem_wf16[64][72];
    __shared__ float smem_sc[64][2];
    __shared__ __half smem_x_hi[64][24];
    __shared__ __half smem_x_lo[64][24];
    const int bq = (Mq + 63) / 64, bk = (Mk + 63) / 64;
    const uint4* w_u4; const uint32_t* w_sc_ecc; float* y_out; int M_loc; int cta_row0;
    if (blockIdx.x < bq) { w_u4 = wq_u4; w_sc_ecc = wq_sc_ecc; y_out = yq; M_loc = Mq; cta_row0 = blockIdx.x * 64; }
    else if (blockIdx.x < bq + bk) { w_u4 = wk_u4; w_sc_ecc = wk_sc_ecc; y_out = yk; M_loc = Mk; cta_row0 = (blockIdx.x - bq) * 64; }
    else { w_u4 = wv_u4; w_sc_ecc = wv_sc_ecc; y_out = yv; M_loc = Mv; cta_row0 = (blockIdx.x - bq - bk) * 64; }
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, wm = wid >> 1, wn = wid & 1, n_grp = K >> 5;
    float acc0[4] = {0,0,0,0}, acc1[4] = {0,0,0,0};
    #pragma unroll 1
    for (int g0 = 0; g0 < n_grp; g0 += 2) {
        const int r_loc = tid >> 1, g_loc = tid & 1, r_glob = cta_row0 + r_loc, g_glob = g0 + g_loc;
        const bool act = (r_glob < M_loc) && (g_glob < n_grp);
        uint4 wv = act ? __ldg(&w_u4[int64_t(r_glob) * n_grp + g_glob]) : make_uint4(0u,0u,0u,0u);
        const uint32_t sce = act ? __ldg(&w_sc_ecc[int64_t(r_glob) * n_grp + g_glob]) : 0u;
        record_u4_secded72(wv, sce >> 16, can);
        const uint16_t sc_u16 = static_cast<uint16_t>(sce & 0xFFFFu);
        smem_sc[r_loc][g_loc] = act ? __half2float(*reinterpret_cast<const __half*>(&sc_u16)) : 0.0f;
        uint32_t h0[4], h1[4], h2[4], h3[4];
        decode8_to_h2(wv.x, h0); decode8_to_h2(wv.y, h1); decode8_to_h2(wv.z, h2); decode8_to_h2(wv.w, h3);
        uint32_t* dst = reinterpret_cast<uint32_t*>(&smem_wf16[r_loc][g_loc * 32]);
        dst[0]=h0[0]; dst[1]=h0[1]; dst[2]=h0[2]; dst[3]=h0[3];
        dst[4]=h1[0]; dst[5]=h1[1]; dst[6]=h1[2]; dst[7]=h1[3];
        dst[8]=h2[0]; dst[9]=h2[1]; dst[10]=h2[2]; dst[11]=h2[3];
        dst[12]=h3[0]; dst[13]=h3[1]; dst[14]=h3[2]; dst[15]=h3[3];
        const int kl = tid >> 1, b8 = (tid & 1) * 8, k_glob = g0 * 32 + kl;
        if (k_glob < K) {
            *reinterpret_cast<uint4*>(&smem_x_hi[kl][b8]) = __ldg(reinterpret_cast<const uint4*>(x_hi_T + int64_t(k_glob) * 16 + b8));
            *reinterpret_cast<uint4*>(&smem_x_lo[kl][b8]) = __ldg(reinterpret_cast<const uint4*>(x_lo_T + int64_t(k_glob) * 16 + b8));
        }
        __syncthreads();
        #pragma unroll
        for (int gl = 0; gl < 2; ++gl) {
            if (g0 + gl >= n_grp) break;
            float ga0[4] = {0,0,0,0}, ga1[4] = {0,0,0,0};
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int ko = gl * 32 + ks * 16;
                uint32_t ra0[4], ra1[4], rbh[2], rbl[2];
                ldmatrix_x4(ra0, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_wf16[wm * 32 +  0 + (lane & 15)][ko + ((lane >> 4) * 8)])));
                ldmatrix_x4(ra1, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_wf16[wm * 32 + 16 + (lane & 15)][ko + ((lane >> 4) * 8)])));
                const int br = ko + (lane & 15);
                ldmatrix_x2_trans(rbh, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_x_hi[br][wn * 8])));
                ldmatrix_x2_trans(rbl, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_x_lo[br][wn * 8])));
                mma_m16n8k16_f16(ga0, ra0, rbh, ga0); mma_m16n8k16_f16(ga0, ra0, rbl, ga0);
                mma_m16n8k16_f16(ga1, ra1, rbh, ga1); mma_m16n8k16_f16(ga1, ra1, rbl, ga1);
            }
            const int mr = wm * 32 + (lane >> 2);
            const float s0 = smem_sc[mr + 0][gl], s1 = smem_sc[mr + 8][gl], s2 = smem_sc[mr + 16][gl], s3 = smem_sc[mr + 24][gl];
            acc0[0] = fmaf(ga0[0], s0, acc0[0]); acc0[1] = fmaf(ga0[1], s0, acc0[1]);
            acc0[2] = fmaf(ga0[2], s1, acc0[2]); acc0[3] = fmaf(ga0[3], s1, acc0[3]);
            acc1[0] = fmaf(ga1[0], s2, acc1[0]); acc1[1] = fmaf(ga1[1], s2, acc1[1]);
            acc1[2] = fmaf(ga1[2], s3, acc1[2]); acc1[3] = fmaf(ga1[3], s3, acc1[3]);
        }
        __syncthreads();
    }
    const int r0 = cta_row0 + wm * 32 + (lane >> 2), c0 = wn * 8 + (lane & 3) * 2;
    auto st2 = [&](int r, float v0, float v1) {
        if (r < M_loc) {
            if (c0 + 0 < B) y_out[int64_t(c0 + 0) * M_loc + r] = v0;
            if (c0 + 1 < B) y_out[int64_t(c0 + 1) * M_loc + r] = v1;
        }
    };
    st2(r0 + 0, acc0[0], acc0[1]); st2(r0 + 8, acc0[2], acc0[3]);
    st2(r0 + 16, acc1[0], acc1[1]); st2(r0 + 24, acc1[2], acc1[3]);
}

// B=16 HMMA MXFP8 kernels for L0 & L27 with SECDED72 across all (bt, b0) tiles
__device__ __forceinline__ void store_mxfp8_tile32_to_smem(const uint4& w0, const uint4& w1, uint32_t* dst) {
    const uint32_t ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t wj = ww[j];
        const __half2 h0 = __floats2half2_rn(e4m3fn_u8_to_f32((wj >> 0) & 0xFFu), e4m3fn_u8_to_f32((wj >> 8) & 0xFFu));
        const __half2 h1 = __floats2half2_rn(e4m3fn_u8_to_f32((wj >> 16) & 0xFFu), e4m3fn_u8_to_f32((wj >> 24) & 0xFFu));
        dst[j * 2 + 0] = *reinterpret_cast<const uint32_t*>(&h0);
        dst[j * 2 + 1] = *reinterpret_cast<const uint32_t*>(&h1);
    }
}

template<int SPLIT_K>
__global__ __launch_bounds__(128, 10)
void gemm_b16_hmma_64x16_k64_mxfp8_sk_sm86(
    const __half* __restrict__ x_hi_T, const __half* __restrict__ x_lo_T,
    const uint4* __restrict__ w_mx_u4, const uint2* __restrict__ w_mx_sc_ecc,
    float* __restrict__ y_out, HoloSphereRazorCanary64* can, int B, int M, int K
) {
    __shared__ __half smem_wf16[64][72];
    __shared__ float smem_sc[64][2];
    __shared__ __half smem_x_hi[64][24];
    __shared__ __half smem_x_lo[64][24];
    const int cta_row0 = blockIdx.x * 64, sp = blockIdx.y;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, wm = wid >> 1, wn = wid & 1, n_grp = K >> 5;
    const int g_per_sp = (SPLIT_K == 1) ? n_grp : (((n_grp + SPLIT_K - 1) / SPLIT_K + 1) & ~1);
    const int g_beg = (SPLIT_K == 1) ? 0 : (sp * g_per_sp);
    const int g_end = (SPLIT_K == 1) ? n_grp : min(n_grp, g_beg + g_per_sp);
    float acc0[4] = {0,0,0,0}, acc1[4] = {0,0,0,0};
    #pragma unroll 1
    for (int g0 = g_beg; g0 < g_end; g0 += 2) {
        const int r_loc = tid >> 1, g_loc = tid & 1, r_glob = cta_row0 + r_loc, g_glob = g0 + g_loc;
        const bool act = (r_glob < M) && (g_glob < g_end);
        const int64_t idx_g = int64_t(r_glob) * n_grp + g_glob;
        uint4 w0 = act ? __ldg(&w_mx_u4[idx_g * 2 + 0]) : make_uint4(0u,0u,0u,0u);
        uint4 w1 = act ? __ldg(&w_mx_u4[idx_g * 2 + 1]) : make_uint4(0u,0u,0u,0u);
        const uint2 se = act ? __ldg(&w_mx_sc_ecc[idx_g]) : make_uint2(0u,0u);
        uint32_t u_sc = se.y & 0xFFu;
        record_mxfp8_secded72(w0, w1, u_sc, se, can);
        smem_sc[r_loc][g_loc] = act ? ue8m0_u8_to_f32(u_sc) : 0.0f;
        uint32_t* dst = reinterpret_cast<uint32_t*>(&smem_wf16[r_loc][g_loc * 32]);
        store_mxfp8_tile32_to_smem(w0, w1, dst);
        const int kl = tid >> 1, b8 = (tid & 1) * 8, k_glob = g0 * 32 + kl;
        if (k_glob < K) {
            *reinterpret_cast<uint4*>(&smem_x_hi[kl][b8]) = __ldg(reinterpret_cast<const uint4*>(x_hi_T + int64_t(k_glob) * 16 + b8));
            *reinterpret_cast<uint4*>(&smem_x_lo[kl][b8]) = __ldg(reinterpret_cast<const uint4*>(x_lo_T + int64_t(k_glob) * 16 + b8));
        }
        __syncthreads();
        #pragma unroll
        for (int gl = 0; gl < 2; ++gl) {
            if (g0 + gl >= g_end) break;
            float ga0[4] = {0,0,0,0}, ga1[4] = {0,0,0,0};
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int ko = gl * 32 + ks * 16;
                uint32_t ra0[4], ra1[4], rbh[2], rbl[2];
                ldmatrix_x4(ra0, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_wf16[wm * 32 +  0 + (lane & 15)][ko + ((lane >> 4) * 8)])));
                ldmatrix_x4(ra1, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_wf16[wm * 32 + 16 + (lane & 15)][ko + ((lane >> 4) * 8)])));
                const int br = ko + (lane & 15);
                ldmatrix_x2_trans(rbh, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_x_hi[br][wn * 8])));
                ldmatrix_x2_trans(rbl, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_x_lo[br][wn * 8])));
                mma_m16n8k16_f16(ga0, ra0, rbh, ga0); mma_m16n8k16_f16(ga0, ra0, rbl, ga0);
                mma_m16n8k16_f16(ga1, ra1, rbh, ga1); mma_m16n8k16_f16(ga1, ra1, rbl, ga1);
            }
            const int mr = wm * 32 + (lane >> 2);
            const float s0 = smem_sc[mr + 0][gl], s1 = smem_sc[mr + 8][gl], s2 = smem_sc[mr + 16][gl], s3 = smem_sc[mr + 24][gl];
            acc0[0] = fmaf(ga0[0], s0, acc0[0]); acc0[1] = fmaf(ga0[1], s0, acc0[1]);
            acc0[2] = fmaf(ga0[2], s1, acc0[2]); acc0[3] = fmaf(ga0[3], s1, acc0[3]);
            acc1[0] = fmaf(ga1[0], s2, acc1[0]); acc1[1] = fmaf(ga1[1], s2, acc1[1]);
            acc1[2] = fmaf(ga1[2], s3, acc1[2]); acc1[3] = fmaf(ga1[3], s3, acc1[3]);
        }
        __syncthreads();
    }
    const int r0 = cta_row0 + wm * 32 + (lane >> 2), c0 = wn * 8 + (lane & 3) * 2;
    auto st2 = [&](int r, float v0, float v1) {
        if (r < M) {
            if (c0 + 0 < B) y_out[(int64_t(sp) * B + c0 + 0) * M + r] = v0;
            if (c0 + 1 < B) y_out[(int64_t(sp) * B + c0 + 1) * M + r] = v1;
        }
    };
    st2(r0 + 0, acc0[0], acc0[1]); st2(r0 + 8, acc0[2], acc0[3]);
    st2(r0 + 16, acc1[0], acc1[1]); st2(r0 + 24, acc1[2], acc1[3]);
}

__global__ __launch_bounds__(128, 10)
void gemm_b16_hmma_64x16_k64_mxfp8_pair_sm86(
    const __half* __restrict__ x_hi_T, const __half* __restrict__ x_lo_T,
    const uint4* __restrict__ w0_u4, const uint2* __restrict__ w0_sc_ecc, float* __restrict__ y0,
    const uint4* __restrict__ w1_u4, const uint2* __restrict__ w1_sc_ecc, float* __restrict__ y1,
    HoloSphereRazorCanary64* can, int B, int M_each, int K
) {
    __shared__ __half smem_wf16[64][72];
    __shared__ float smem_sc[64][2];
    __shared__ __half smem_x_hi[64][24];
    __shared__ __half smem_x_lo[64][24];
    const int blk_each = (M_each + 63) / 64, is1 = (blockIdx.x >= blk_each);
    const uint4* w_u4 = is1 ? w1_u4 : w0_u4; const uint2* w_sc = is1 ? w1_sc_ecc : w0_sc_ecc;
    float* y_out = is1 ? y1 : y0;
    const int cta_row0 = (is1 ? (blockIdx.x - blk_each) : blockIdx.x) * 64;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, wm = wid >> 1, wn = wid & 1, n_grp = K >> 5;
    float acc0[4] = {0,0,0,0}, acc1[4] = {0,0,0,0};
    #pragma unroll 1
    for (int g0 = 0; g0 < n_grp; g0 += 2) {
        const int r_loc = tid >> 1, g_loc = tid & 1, r_glob = cta_row0 + r_loc, g_glob = g0 + g_loc;
        const bool act = (r_glob < M_each) && (g_glob < n_grp);
        const int64_t idx_g = int64_t(r_glob) * n_grp + g_glob;
        uint4 w0 = act ? __ldg(&w_u4[idx_g * 2 + 0]) : make_uint4(0u,0u,0u,0u);
        uint4 w1 = act ? __ldg(&w_u4[idx_g * 2 + 1]) : make_uint4(0u,0u,0u,0u);
        const uint2 se = act ? __ldg(&w_sc[idx_g]) : make_uint2(0u,0u);
        uint32_t u_sc = se.y & 0xFFu;
        record_mxfp8_secded72(w0, w1, u_sc, se, can);
        smem_sc[r_loc][g_loc] = act ? ue8m0_u8_to_f32(u_sc) : 0.0f;
        uint32_t* dst = reinterpret_cast<uint32_t*>(&smem_wf16[r_loc][g_loc * 32]);
        store_mxfp8_tile32_to_smem(w0, w1, dst);
        const int kl = tid >> 1, b8 = (tid & 1) * 8, k_glob = g0 * 32 + kl;
        if (k_glob < K) {
            *reinterpret_cast<uint4*>(&smem_x_hi[kl][b8]) = __ldg(reinterpret_cast<const uint4*>(x_hi_T + int64_t(k_glob) * 16 + b8));
            *reinterpret_cast<uint4*>(&smem_x_lo[kl][b8]) = __ldg(reinterpret_cast<const uint4*>(x_lo_T + int64_t(k_glob) * 16 + b8));
        }
        __syncthreads();
        #pragma unroll
        for (int gl = 0; gl < 2; ++gl) {
            if (g0 + gl >= n_grp) break;
            float ga0[4] = {0,0,0,0}, ga1[4] = {0,0,0,0};
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int ko = gl * 32 + ks * 16;
                uint32_t ra0[4], ra1[4], rbh[2], rbl[2];
                ldmatrix_x4(ra0, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_wf16[wm * 32 +  0 + (lane & 15)][ko + ((lane >> 4) * 8)])));
                ldmatrix_x4(ra1, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_wf16[wm * 32 + 16 + (lane & 15)][ko + ((lane >> 4) * 8)])));
                const int br = ko + (lane & 15);
                ldmatrix_x2_trans(rbh, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_x_hi[br][wn * 8])));
                ldmatrix_x2_trans(rbl, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_x_lo[br][wn * 8])));
                mma_m16n8k16_f16(ga0, ra0, rbh, ga0); mma_m16n8k16_f16(ga0, ra0, rbl, ga0);
                mma_m16n8k16_f16(ga1, ra1, rbh, ga1); mma_m16n8k16_f16(ga1, ra1, rbl, ga1);
            }
            const int mr = wm * 32 + (lane >> 2);
            const float s0 = smem_sc[mr + 0][gl], s1 = smem_sc[mr + 8][gl], s2 = smem_sc[mr + 16][gl], s3 = smem_sc[mr + 24][gl];
            acc0[0] = fmaf(ga0[0], s0, acc0[0]); acc0[1] = fmaf(ga0[1], s0, acc0[1]);
            acc0[2] = fmaf(ga0[2], s1, acc0[2]); acc0[3] = fmaf(ga0[3], s1, acc0[3]);
            acc1[0] = fmaf(ga1[0], s2, acc1[0]); acc1[1] = fmaf(ga1[1], s2, acc1[1]);
            acc1[2] = fmaf(ga1[2], s3, acc1[2]); acc1[3] = fmaf(ga1[3], s3, acc1[3]);
        }
        __syncthreads();
    }
    const int r0 = cta_row0 + wm * 32 + (lane >> 2), c0 = wn * 8 + (lane & 3) * 2;
    auto st2 = [&](int r, float v0, float v1) {
        if (r < M_each) {
            if (c0 + 0 < B) y_out[int64_t(c0 + 0) * M_each + r] = v0;
            if (c0 + 1 < B) y_out[int64_t(c0 + 1) * M_each + r] = v1;
        }
    };
    st2(r0 + 0, acc0[0], acc0[1]); st2(r0 + 8, acc0[2], acc0[3]);
    st2(r0 + 16, acc1[0], acc1[1]); st2(r0 + 24, acc1[2], acc1[3]);
}

__global__ __launch_bounds__(128, 10)
void gemm_b16_hmma_64x16_k64_mxfp8_qkv_sm86(
    const __half* __restrict__ x_hi_T, const __half* __restrict__ x_lo_T,
    const uint4* __restrict__ wq_u4, const uint2* __restrict__ wq_sc, int Mq, float* __restrict__ yq,
    const uint4* __restrict__ wk_u4, const uint2* __restrict__ wk_sc, int Mk, float* __restrict__ yk,
    const uint4* __restrict__ wv_u4, const uint2* __restrict__ wv_sc, int Mv, float* __restrict__ yv,
    HoloSphereRazorCanary64* can, int B, int K
) {
    __shared__ __half smem_wf16[64][72];
    __shared__ float smem_sc[64][2];
    __shared__ __half smem_x_hi[64][24];
    __shared__ __half smem_x_lo[64][24];
    const int bq = (Mq + 63) / 64, bk = (Mk + 63) / 64;
    const uint4* w_u4; const uint2* w_sc; float* y_out; int M_loc; int cta_row0;
    if (blockIdx.x < bq) { w_u4 = wq_u4; w_sc = wq_sc; y_out = yq; M_loc = Mq; cta_row0 = blockIdx.x * 64; }
    else if (blockIdx.x < bq + bk) { w_u4 = wk_u4; w_sc = wk_sc; y_out = yk; M_loc = Mk; cta_row0 = (blockIdx.x - bq) * 64; }
    else { w_u4 = wv_u4; w_sc = wv_sc; y_out = yv; M_loc = Mv; cta_row0 = (blockIdx.x - bq - bk) * 64; }
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, wm = wid >> 1, wn = wid & 1, n_grp = K >> 5;
    float acc0[4] = {0,0,0,0}, acc1[4] = {0,0,0,0};
    #pragma unroll 1
    for (int g0 = 0; g0 < n_grp; g0 += 2) {
        const int r_loc = tid >> 1, g_loc = tid & 1, r_glob = cta_row0 + r_loc, g_glob = g0 + g_loc;
        const bool act = (r_glob < M_loc) && (g_glob < n_grp);
        const int64_t idx_g = int64_t(r_glob) * n_grp + g_glob;
        uint4 w0 = act ? __ldg(&w_u4[idx_g * 2 + 0]) : make_uint4(0u,0u,0u,0u);
        uint4 w1 = act ? __ldg(&w_u4[idx_g * 2 + 1]) : make_uint4(0u,0u,0u,0u);
        const uint2 se = act ? __ldg(&w_sc[idx_g]) : make_uint2(0u,0u);
        uint32_t u_sc = se.y & 0xFFu;
        record_mxfp8_secded72(w0, w1, u_sc, se, can);
        smem_sc[r_loc][g_loc] = act ? ue8m0_u8_to_f32(u_sc) : 0.0f;
        uint32_t* dst = reinterpret_cast<uint32_t*>(&smem_wf16[r_loc][g_loc * 32]);
        store_mxfp8_tile32_to_smem(w0, w1, dst);
        const int kl = tid >> 1, b8 = (tid & 1) * 8, k_glob = g0 * 32 + kl;
        if (k_glob < K) {
            *reinterpret_cast<uint4*>(&smem_x_hi[kl][b8]) = __ldg(reinterpret_cast<const uint4*>(x_hi_T + int64_t(k_glob) * 16 + b8));
            *reinterpret_cast<uint4*>(&smem_x_lo[kl][b8]) = __ldg(reinterpret_cast<const uint4*>(x_lo_T + int64_t(k_glob) * 16 + b8));
        }
        __syncthreads();
        #pragma unroll
        for (int gl = 0; gl < 2; ++gl) {
            if (g0 + gl >= n_grp) break;
            float ga0[4] = {0,0,0,0}, ga1[4] = {0,0,0,0};
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int ko = gl * 32 + ks * 16;
                uint32_t ra0[4], ra1[4], rbh[2], rbl[2];
                ldmatrix_x4(ra0, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_wf16[wm * 32 +  0 + (lane & 15)][ko + ((lane >> 4) * 8)])));
                ldmatrix_x4(ra1, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_wf16[wm * 32 + 16 + (lane & 15)][ko + ((lane >> 4) * 8)])));
                const int br = ko + (lane & 15);
                ldmatrix_x2_trans(rbh, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_x_hi[br][wn * 8])));
                ldmatrix_x2_trans(rbl, static_cast<uint32_t>(__cvta_generic_to_shared(&smem_x_lo[br][wn * 8])));
                mma_m16n8k16_f16(ga0, ra0, rbh, ga0); mma_m16n8k16_f16(ga0, ra0, rbl, ga0);
                mma_m16n8k16_f16(ga1, ra1, rbh, ga1); mma_m16n8k16_f16(ga1, ra1, rbl, ga1);
            }
            const int mr = wm * 32 + (lane >> 2);
            const float s0 = smem_sc[mr + 0][gl], s1 = smem_sc[mr + 8][gl], s2 = smem_sc[mr + 16][gl], s3 = smem_sc[mr + 24][gl];
            acc0[0] = fmaf(ga0[0], s0, acc0[0]); acc0[1] = fmaf(ga0[1], s0, acc0[1]);
            acc0[2] = fmaf(ga0[2], s1, acc0[2]); acc0[3] = fmaf(ga0[3], s1, acc0[3]);
            acc1[0] = fmaf(ga1[0], s2, acc1[0]); acc1[1] = fmaf(ga1[1], s2, acc1[1]);
            acc1[2] = fmaf(ga1[2], s3, acc1[2]); acc1[3] = fmaf(ga1[3], s3, acc1[3]);
        }
        __syncthreads();
    }
    const int r0 = cta_row0 + wm * 32 + (lane >> 2), c0 = wn * 8 + (lane & 3) * 2;
    auto st2 = [&](int r, float v0, float v1) {
        if (r < M_loc) {
            if (c0 + 0 < B) y_out[int64_t(c0 + 0) * M_loc + r] = v0;
            if (c0 + 1 < B) y_out[int64_t(c0 + 1) * M_loc + r] = v1;
        }
    };
    st2(r0 + 0, acc0[0], acc0[1]); st2(r0 + 8, acc0[2], acc0[3]);
    st2(r0 + 16, acc1[0], acc1[1]); st2(r0 + 24, acc1[2], acc1[3]);
}

__global__ __launch_bounds__(128, 10)
void splitk_reduce_f32_sm86(
    const float* __restrict__ src_sp, int n_sp, float* __restrict__ dst_out, int n_elems
) {
    const int idx = blockIdx.x * 128 + threadIdx.x;
    if (idx >= n_elems) return;
    float acc = 0.0f;
    for (int sp = 0; sp < n_sp; ++sp) acc += __ldg(&src_sp[int64_t(sp) * n_elems + idx]);
    dst_out[idx] = acc;
}

__global__ __launch_bounds__(128, 10)
void splitk_reduce_b16_colmajor_sm86(
    const float* __restrict__ src_sp, int n_sp, float* __restrict__ dst_out, int B, int M
) {
    const int r = blockIdx.x * 128 + threadIdx.x, b = blockIdx.y;
    if (b >= B || r >= M) return;
    float acc = 0.0f;
    for (int sp = 0; sp < n_sp; ++sp) acc += __ldg(&src_sp[(int64_t(sp) * B + b) * M + r]);
    dst_out[int64_t(b) * M + r] = acc;
}

__global__ __launch_bounds__(256, 6)
void iris_canary_finalize_fmix32_sm86(
    const IrisSegDesc* __restrict__ segs, int n_segs,
    const float* __restrict__ h_in, int B, int D,
    uint32_t expected_digest, int check_expected,
    HoloSphereRazorCanary64* can
) {
    __shared__ uint32_t sm_sum[8];
    __shared__ uint32_t sm_xor[8];
    __shared__ uint32_t sm_hsum[8];
    __shared__ uint32_t sm_hxor[8];
    __shared__ uint32_t sm_nan;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    if (tid == 0) sm_nan = 0u;
    __syncthreads();

    uint32_t isum = 0u, ixor = 0u, hsum = 0u, hxor = 0u;
    uint32_t local_nan = 0u;

    if (segs != nullptr) {
        for (int s = 0; s < n_segs; ++s) {
            const IrisSegDesc seg = segs[s];
            for (uint32_t i = static_cast<uint32_t>(tid); i < seg.n_words; i += 256u) {
                iris_accum_word(seg.base_offset + i, __ldg(&seg.ptr[i]), isum, ixor);
            }
        }
    }
    if (h_in != nullptr) {
        const uint32_t n_h = static_cast<uint32_t>(B * D);
        const uint32_t h_base = 0x40000000u;
        for (uint32_t i = static_cast<uint32_t>(tid); i < n_h; i += 256u) {
            const float fv = h_in[i];
            if (!isfinite(fv)) local_nan = 1u;
            uint32_t u = 0u;
            memcpy(&u, &fv, 4);
            iris_accum_word(h_base + i, u, hsum, hxor);
        }
    }
    if (__any_sync(0xFFFFFFFFu, local_nan != 0u) && lane == 0) atomicOr(&sm_nan, 1u);

    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, m);
        ixor ^= __shfl_xor_sync(0xFFFFFFFFu, ixor, m);
        hsum += __shfl_xor_sync(0xFFFFFFFFu, hsum, m);
        hxor ^= __shfl_xor_sync(0xFFFFFFFFu, hxor, m);
    }
    if (lane == 0) {
        sm_sum[wid] = isum; sm_xor[wid] = ixor;
        sm_hsum[wid] = hsum; sm_hxor[wid] = hxor;
    }
    __syncthreads();
    if (wid == 0) {
        uint32_t ws = (lane < 8) ? sm_sum[lane] : 0u;
        uint32_t wx = (lane < 8) ? sm_xor[lane] : 0u;
        uint32_t whs = (lane < 8) ? sm_hsum[lane] : 0u;
        uint32_t whx = (lane < 8) ? sm_hxor[lane] : 0u;
        #pragma unroll
        for (int m = 4; m >= 1; m >>= 1) {
            ws += __shfl_xor_sync(0xFFFFFFFFu, ws, m);
            wx ^= __shfl_xor_sync(0xFFFFFFFFu, wx, m);
            whs += __shfl_xor_sync(0xFFFFFFFFu, whs, m);
            whx ^= __shfl_xor_sync(0xFFFFFFFFu, whx, m);
        }
        if (lane == 0 && can != nullptr) {
            // Note: non-fatal sec_cnt, mutable d_hid, and step_ctr are excluded from rt_digest
            // so rt_digest validates strictly against hdr.iris_step_device_fmix32!
            if (sm_nan != 0u) atomicOr(&can->poisoned, 1u);
            iris_accum_word(0x80000001u, can->ded_cnt, ws, wx);
            const uint32_t rt_digest = iris_finalize_fmix32(ws, wx);
            atomicExch(&can->iris_runtime_digest_u32, rt_digest);
            can->iris_state = (static_cast<uint64_t>(wx ^ whx) << 32) | static_cast<uint64_t>(ws + whs);
            if (check_expected != 0 && rt_digest != expected_digest) {
                atomicAdd(&can->iris_mismatch_count_u32, 1u);
                atomicOr(&can->poisoned, 1u);
            }
            if (can->ded_cnt != 0u || can->bos_violations != 0u || can->iris_mismatch_count_u32 != 0u) {
                can->poisoned = 1u;
            }
            can->step_ctr += 1u;
            can->checksum = compute_canary_checksum(*can);
        }
    }
}

__global__ __launch_bounds__(256, 6)
void iris_full_reset_sm86(HoloSphereRazorCanary64* can) {
    if (threadIdx.x == 0 && can != nullptr) {
        can->iris_full_acc_sum = 0u;
        can->iris_full_acc_xor = 0u;
    }
}

__global__ __launch_bounds__(256, 6)
void iris_full_accum_sm86(const IrisSegDesc* __restrict__ segs, int n_segs, HoloSphereRazorCanary64* can) {
    __shared__ uint32_t sm_sum[8];
    __shared__ uint32_t sm_xor[8];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const uint32_t gtid = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(tid);
    const uint32_t gstride = static_cast<uint32_t>(gridDim.x) * 256u;
    uint32_t isum = 0u, ixor = 0u;
    for (int s = 0; s < n_segs; ++s) {
        const IrisSegDesc seg = segs[s];
        for (uint32_t i = gtid; i < seg.n_words; i += gstride) {
            iris_accum_word(seg.base_offset + i, __ldg(&seg.ptr[i]), isum, ixor);
        }
    }
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, m);
        ixor ^= __shfl_xor_sync(0xFFFFFFFFu, ixor, m);
    }
    if (lane == 0) { sm_sum[wid] = isum; sm_xor[wid] = ixor; }
    __syncthreads();
    if (wid == 0) {
        uint32_t ws = (lane < 8) ? sm_sum[lane] : 0u;
        uint32_t wx = (lane < 8) ? sm_xor[lane] : 0u;
        #pragma unroll
        for (int m = 4; m >= 1; m >>= 1) {
            ws += __shfl_xor_sync(0xFFFFFFFFu, ws, m);
            wx ^= __shfl_xor_sync(0xFFFFFFFFu, wx, m);
        }
        if (lane == 0 && can != nullptr) {
            atomicAdd(&can->iris_full_acc_sum, ws);
            atomicXor(&can->iris_full_acc_xor, wx);
        }
    }
}

__global__ __launch_bounds__(128, 8)
void iris_full_finalize_sm86(uint32_t expected_full_digest, int check_expected, HoloSphereRazorCanary64* can) {
    if (threadIdx.x == 0 && can != nullptr) {
        uint32_t ws = can->iris_full_acc_sum;
        uint32_t wx = can->iris_full_acc_xor;
        iris_accum_word(0x80000001u, can->ded_cnt, ws, wx);
        const uint32_t rt_full = iris_finalize_fmix32(ws, wx);
        atomicExch(&can->iris_runtime_digest_u32, rt_full);
        can->iris_state = (static_cast<uint64_t>(wx) << 32) | static_cast<uint64_t>(ws);
        if (check_expected != 0 && rt_full != expected_full_digest) {
            atomicAdd(&can->iris_mismatch_count_u32, 1u);
            atomicOr(&can->poisoned, 1u);
        }
        if (can->ded_cnt != 0u || can->bos_violations != 0u || can->iris_mismatch_count_u32 != 0u) {
            can->poisoned = 1u;
        }
        can->step_ctr += 1u;
        can->checksum = compute_canary_checksum(*can);
    }
}

__global__ __launch_bounds__(256, 6)
void kv_slot_snap_or_restore_sm86(
    uint16_t* __restrict__ d_p5, uint64_t one_kv_u16,
    uint16_t* __restrict__ d_kv_slot_snap, const int32_t* __restrict__ d_pos,
    int B, int T_cap, int kv_dim, int restore
) {
    const int l = blockIdx.x, b = blockIdx.y;
    const int tid = threadIdx.x;
    if (b >= B || tid >= kv_dim) return;
    const int pos = d_pos[b];
    if (pos < 0 || pos >= T_cap) return;
    const int ts = pos % T_cap;
    const uint64_t slot_off = (static_cast<uint64_t>(b) * static_cast<uint64_t>(T_cap) + static_cast<uint64_t>(ts)) * static_cast<uint64_t>(kv_dim);
    uint16_t* k_ptr = d_p5 + static_cast<uint64_t>(l * 2) * one_kv_u16 + slot_off;
    uint16_t* v_ptr = d_p5 + static_cast<uint64_t>(l * 2 + 1) * one_kv_u16 + slot_off;
    const uint64_t snap_base = (static_cast<uint64_t>(l) * static_cast<uint64_t>(B) + static_cast<uint64_t>(b)) * 2ULL * static_cast<uint64_t>(kv_dim);
    uint16_t* sk = d_kv_slot_snap + snap_base;
    uint16_t* sv = d_kv_slot_snap + snap_base + static_cast<uint64_t>(kv_dim);
    if (restore == 0) {
        sk[tid] = k_ptr[tid];
        sv[tid] = v_ptr[tid];
    } else {
        k_ptr[tid] = sk[tid];
        v_ptr[tid] = sv[tid];
    }
}

__global__ __launch_bounds__(256, 6)
void zero_logits_on_poison_sm86(float* __restrict__ d_logits, const HoloSphereRazorCanary64* __restrict__ can, int n_elems) {
    if (can == nullptr || (can->ded_cnt == 0u && can->poisoned == 0u && can->bos_violations == 0u && can->iris_mismatch_count_u32 == 0u)) {
        return;
    }
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int stride = gridDim.x * 256;
    for (int i = idx; i < n_elems; i += stride) d_logits[i] = 0.0f;
}

__global__ __launch_bounds__(128, 10)
void fill_kv_pattern_bf16_sm86(uint16_t* __restrict__ dst_u16, uint64_t n_elems) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 128ULL + static_cast<uint64_t>(threadIdx.x);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 128ULL;
    for (uint64_t i = idx; i < n_elems; i += stride) {
        dst_u16[i] = ((i & 1ULL) == 0ULL) ? 0x3A80u : 0xBA00u;
    }
}

#if defined(SILIQWEN2_BUILD_SHARED_SO) || defined(SILIQWEN2_BUILD_OBJ)
template __global__ void embed_lookup_g32_sm86<0>(const uint4*, const uint32_t*, const int32_t*, float*, HoloSphereRazorCanary64*, int, int, int);
template __global__ void embed_lookup_g32_sm86<1>(const uint4*, const uint32_t*, const int32_t*, float*, HoloSphereRazorCanary64*, int, int, int);
template __global__ void stageB_parallel_rot_q22_sm86<0>(const float*, int4*, int2*, float*, int32_t*, int, int);
template __global__ void stageB_parallel_rot_q22_sm86<1>(const float*, int4*, int2*, float*, int32_t*, int, int);
template __global__ void gemv_b1_dp4a22_sm86<8, 1>(const int4*, const int2*, const float*, const int32_t*, const uint4*, const uint32_t*, float*, HoloSphereRazorCanary64*, int, int);
template __global__ void gemv_b1_dp4a22_2row_smem_sk_sm86<8, 1, 48>(const int4*, const int2*, const float*, const int32_t*, const uint4*, const uint32_t*, float*, HoloSphereRazorCanary64*, int, int);
template __global__ void gemv_b1_dp4a22_2row_smem_sk_sm86<8, 4, 48>(const int4*, const int2*, const float*, const int32_t*, const uint4*, const uint32_t*, float*, HoloSphereRazorCanary64*, int, int);
template __global__ void gemv_b1_dp4a22_2row_smem_sk_sm86<8, 8, 48>(const int4*, const int2*, const float*, const int32_t*, const uint4*, const uint32_t*, float*, HoloSphereRazorCanary64*, int, int);
template __global__ void gemv_b1_swiglu_rot_q22_smem_sm86<0>(const int4*, const int2*, const float*, const int32_t*, const uint4*, const uint32_t*, const uint4*, const uint32_t*, int4*, int2*, float*, int32_t*, HoloSphereRazorCanary64*, int, int);
template __global__ void gemv_b1_swiglu_rot_q22_smem_sm86<1>(const int4*, const int2*, const float*, const int32_t*, const uint4*, const uint32_t*, const uint4*, const uint32_t*, int4*, int2*, float*, int32_t*, HoloSphereRazorCanary64*, int, int);
template __global__ void gemv_b1_mxfp8_sk_sm86<8, 1>(const float*, const uint4*, const uint2*, float*, HoloSphereRazorCanary64*, int, int);
template __global__ void gemv_b1_mxfp8_sk_sm86<8, 4>(const float*, const uint4*, const uint2*, float*, HoloSphereRazorCanary64*, int, int);
template __global__ void gemv_b1_mxfp8_sk_sm86<8, 8>(const float*, const uint4*, const uint2*, float*, HoloSphereRazorCanary64*, int, int);
template __global__ void attention_kv_split_qwen2_sm86<1>(const float*, const void*, const void*, float*, float*, float*, const int32_t*, int, int, int, int, int);
template __global__ void attention_kv_split_qwen2_sm86<16>(const float*, const void*, const void*, float*, float*, float*, const int32_t*, int, int, int, int, int);
template __global__ void attention_merge_rot_q22_qwen2_sm86<16, 0>(const float*, const float*, const float*, int4*, int2*, float*, int32_t*, float*, bool, int, int, int);
template __global__ void attention_merge_rot_q22_qwen2_sm86<16, 1>(const float*, const float*, const float*, int4*, int2*, float*, int32_t*, float*, bool, int, int, int);
template __global__ void fp16split_b16_coalesced_sm86<false, 0>(const float*, __half*, __half*, int, int);
template __global__ void fp16split_b16_coalesced_sm86<false, 1>(const float*, __half*, __half*, int, int);
template __global__ void fp16split_b16_coalesced_sm86<true, 0>(const float*, __half*, __half*, int, int);
template __global__ void fp16split_b16_coalesced_sm86<true, 1>(const float*, __half*, __half*, int, int);
template __global__ void fused_swiglu_b16_rot_fp16split_sm86<false, 0>(const float*, const float*, __half*, __half*, int, int);
template __global__ void fused_swiglu_b16_rot_fp16split_sm86<false, 1>(const float*, const float*, __half*, __half*, int, int);
template __global__ void fused_swiglu_b16_rot_fp16split_sm86<true, 0>(const float*, const float*, __half*, __half*, int, int);
template __global__ void fused_swiglu_b16_rot_fp16split_sm86<true, 1>(const float*, const float*, __half*, __half*, int, int);
template __global__ void gemm_b16_hmma_64x16_k64_sk_sm86<1>(const __half*, const __half*, const uint4*, const uint32_t*, float*, HoloSphereRazorCanary64*, int, int, int);
template __global__ void gemm_b16_hmma_64x16_k64_sk_sm86<4>(const __half*, const __half*, const uint4*, const uint32_t*, float*, HoloSphereRazorCanary64*, int, int, int);
template __global__ void gemm_b16_hmma_64x16_k64_mxfp8_sk_sm86<4>(const __half*, const __half*, const uint4*, const uint2*, float*, HoloSphereRazorCanary64*, int, int, int);
#endif

}  // namespace siliqwen2

#endif  // SILIQWEN2_KERNELS_SM86_CU
