// SPDX-License-Identifier: Apache-2.0
// SiliQwen-3.0: Qwen2.5-1.5B-Instruct Bare-Metal .slqw v2 Static Arena,
// 0-bpw Linear-RoPE k_bias Separation, H_8 x Had.16.3 (3bK/3bV & 3bK/2bV) + V720-64B KV,
// Hamming(72,64) SECDED, Murmur3-fmix32 IRIS Watchdog, & Hardened 100 Hz NVML Telemetry.
// Pure C++17 header (compiles standalone under g++ -std=c++17 AND nvcc -arch=sm_86).

#ifndef SILIQWEN3_QWEN2_ARENA_HPP
#define SILIQWEN3_QWEN2_ARENA_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef __CUDACC__
#define SILIQWEN3_HD __host__ __device__ __forceinline__
#else
#define SILIQWEN3_HD inline
#endif

namespace siliqwen3 {

// ----------------------------------------------------------------------------
// 1. Pinned Qwen2.5-1.5B-Instruct & .slqw v2 / KV Compression Constants
// ----------------------------------------------------------------------------

static constexpr uint32_t SLQW_MAGIC                 = 0x534C5157u;  // "SLQW"
static constexpr uint32_t SLQW_VERSION_V2            = 2u;

static constexpr uint32_t QWEN2_BOS_TOKEN_ID         = 151643u;      // <|endoftext|>
static constexpr uint32_t QWEN2_PAD_TOKEN_ID         = 151643u;      // <|endoftext|>
static constexpr uint32_t QWEN2_EOS_TOKEN_ID_0       = 151645u;      // <|im_end|>
static constexpr uint32_t QWEN2_EOS_TOKEN_ID_1       = 151643u;      // <|endoftext|>

static constexpr uint32_t QWEN2_VOCAB_SIZE           = 151936u;
static constexpr uint32_t QWEN2_HIDDEN_SIZE          = 1536u;
static constexpr uint32_t QWEN2_INTERM_SIZE          = 8960u;
static constexpr uint32_t QWEN2_NUM_LAYERS           = 28u;
static constexpr uint32_t QWEN2_NUM_ATTN_HEADS       = 12u;
static constexpr uint32_t QWEN2_NUM_KV_HEADS         = 2u;
static constexpr uint32_t QWEN2_HEAD_DIM             = 128u;
static constexpr uint32_t QWEN2_Q_DIM                = 1536u;
static constexpr uint32_t QWEN2_KV_DIM               = 256u;
static constexpr float    QWEN2_RMS_NORM_EPS         = 1.0e-6f;
static constexpr float    QWEN2_ROPE_THETA           = 1000000.0f;
static constexpr uint32_t QWEN2_NATIVE_CTX           = 32768u;
static constexpr uint32_t QWEN2_EXT_CTX_128K         = 131072u;

static constexpr uint32_t QWEN2_LINEARS_PER_LAYER    = 7u;           // q, k, v, o, gate, up, down
static constexpr uint32_t QWEN2_LAYER_LINEARS        = 196u;         // 28 * 7
static constexpr uint32_t QWEN2_TOTAL_LINEARS        = 197u;         // + 1 tied lm_head_g32
static constexpr uint32_t QWEN2_NORM_BIAS_PER_LAYER  = 5120u;        // 1536 + 1536 + 1536 + 256 + 256
static constexpr uint32_t QWEN2_NORM_BIAS_F32_COUNT  = 144896u;      // 28 * 5120 + 1536

static constexpr uint64_t ACTIVATION_SCRATCH_BYTES   = 25165824ULL;  // 24 MiB P7 static workspace
static constexpr uint64_t CANARY_TELEMETRY_BYTES     = 65536ULL;
static constexpr int      BATCH_ENVELOPE_MAX         = 16;
static constexpr double   MAX_ARENA_VRAM_MIB         = 5939.2;       // 5.8 GiB RTX 3080 budget
static constexpr double   MAX_128K_3B3B_VRAM_MIB     = 2200.0;       // 128K 3b3b VRAM ceiling

static constexpr uint32_t IRIS_WEYL_MIX              = 0x9E3779B9u;

// KV compression constants (exact seeded H_8 x Had.16.3 match)
static constexpr uint64_t KV_D_SEED_BASE             = 219100ULL;
static constexpr uint64_t KV_S_SEED_BASE             = 223100ULL;
static constexpr uint32_t KV_BF16_HEAD_BYTES         = 256u;
static constexpr uint32_t KV_3B_HEAD_BYTES           = 49u;          // 48 B 3b codes + 1 B E4M3FN scale
static constexpr uint32_t KV_2B_HEAD_BYTES           = 33u;          // 32 B 2b codes + 1 B E5M2 scale
static constexpr uint32_t KV_V720_HEAD_BYTES         = 64u;          // 32 * uint16_t (10b V720 | 6b E3M3 << 10)
static constexpr int      V720_E3M3_K_BIAS           = 1;
static constexpr int      V720_E3M3_V_BIAS           = 3;

enum class KVMode : uint32_t {
    BF16 = 0u,
    HAD163_3B3B = 1u,
    HAD163_3B2B = 2u,
    V720_64B = 3u,
};

inline const char* kv_mode_name(KVMode m) noexcept {
    switch (m) {
        case KVMode::BF16: return "bf16";
        case KVMode::HAD163_3B3B: return "3b3b";
        case KVMode::HAD163_3B2B: return "3b2b";
        case KVMode::V720_64B: return "v720";
        default: return "unknown";
    }
}

constexpr uint32_t kv_k_head_bytes(KVMode m) noexcept {
    switch (m) {
        case KVMode::BF16: return KV_BF16_HEAD_BYTES;
        case KVMode::HAD163_3B3B: return KV_3B_HEAD_BYTES;
        case KVMode::HAD163_3B2B: return KV_3B_HEAD_BYTES;
        case KVMode::V720_64B: return KV_V720_HEAD_BYTES;
        default: return KV_BF16_HEAD_BYTES;
    }
}

constexpr uint32_t kv_v_head_bytes(KVMode m) noexcept {
    switch (m) {
        case KVMode::BF16: return KV_BF16_HEAD_BYTES;
        case KVMode::HAD163_3B3B: return KV_3B_HEAD_BYTES;
        case KVMode::HAD163_3B2B: return KV_2B_HEAD_BYTES;
        case KVMode::V720_64B: return KV_V720_HEAD_BYTES;
        default: return KV_BF16_HEAD_BYTES;
    }
}

// Sloane Had.16.3 row and column negative bitmasks (16x16 orthogonal Hadamard * 0.25)
static constexpr uint16_t kHad163RowNegMask[16] = {
    0x0000u, 0xaaaau, 0xccccu, 0x6666u, 0xf0f0u, 0x5a5au, 0x3c3cu, 0x9696u,
    0xff00u, 0x17e8u, 0x8b74u, 0x639cu, 0x2dd2u, 0xc53au, 0x59a6u, 0xb14eu
};
static constexpr uint16_t kHad163ColNegMask[16] = {
    0x0000u, 0xf0aau, 0xccccu, 0xaa66u, 0x3cf0u, 0x665au, 0x963cu, 0x5a96u,
    0xff00u, 0x0faau, 0x33ccu, 0x5566u, 0xc3f0u, 0x995au, 0x693cu, 0xa596u
};

// Optimal 3-bit and 2-bit N(0,1) Lloyd-Max centroids (Max 1960, zero calibration leakage)
static constexpr float kKvLloydMax3Bit[8] = {
    -2.1519927f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519927f
};
static constexpr float kKvLloydMax2Bit[4] = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f
};

// ----------------------------------------------------------------------------
// 2. IEEE CRC-32, Murmur3-fmix32 IRIS, & 64-bit Hamming(72,64) SECDED
// ----------------------------------------------------------------------------

inline uint32_t crc32_ieee_cpu(const void* data, size_t len, uint32_t seed = 0u) noexcept {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint32_t crc = ~seed;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint32_t>(p[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(crc & 1u));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

SILIQWEN3_HD uint32_t iris_fmix32(uint32_t h) noexcept {
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}

SILIQWEN3_HD void iris_accum_word(uint32_t global_idx, uint32_t word, uint32_t& acc_sum, uint32_t& acc_xor) noexcept {
    acc_sum += iris_fmix32(global_idx ^ word ^ IRIS_WEYL_MIX);
    acc_xor ^= iris_fmix32((global_idx * IRIS_WEYL_MIX) ^ ~word);
}

SILIQWEN3_HD uint32_t iris_finalize_fmix32(uint32_t acc_sum, uint32_t acc_xor) noexcept {
    return iris_fmix32(acc_sum ^ acc_xor ^ IRIS_WEYL_MIX);
}

struct IrisSegDesc {
    const uint32_t* ptr;
    uint32_t n_words;
    uint32_t base_offset;
};

inline uint8_t secded72_encode_cpu(uint64_t w64) noexcept {
    const uint32_t w0 = static_cast<uint32_t>(w64);
    const uint32_t w1 = static_cast<uint32_t>(w64 >> 32);
    static constexpr uint32_t kLo[7] = {
        0x56aaad5bu, 0x9b33366du, 0xe3c3c78eu, 0x03fc07f0u, 0x03fff800u, 0xfc000000u, 0x00000000u
    };
    static constexpr uint32_t kHi[7] = {
        0xab555555u, 0xcd999999u, 0xf1e1e1e1u, 0x01fe01feu, 0x01fffe00u, 0x01ffffffu, 0xfe000000u
    };
    uint32_t p7 = 0u;
    for (int k = 0; k < 7; ++k) {
        const uint32_t pk = static_cast<uint32_t>(__builtin_popcount(w0 & kLo[k]) + __builtin_popcount(w1 & kHi[k])) & 1u;
        p7 |= (pk << k);
    }
    const uint32_t pall = static_cast<uint32_t>(__builtin_popcount(w0) + __builtin_popcount(w1) + __builtin_popcount(p7)) & 1u;
    return static_cast<uint8_t>(p7 | (pall << 7));
}

inline int secded72_decode_heal_cpu(uint64_t& w64, uint8_t ecc8) noexcept {
    const uint32_t w0 = static_cast<uint32_t>(w64);
    const uint32_t w1 = static_cast<uint32_t>(w64 >> 32);
    static constexpr uint32_t kLo[7] = {
        0x56aaad5bu, 0x9b33366du, 0xe3c3c78eu, 0x03fc07f0u, 0x03fff800u, 0xfc000000u, 0x00000000u
    };
    static constexpr uint32_t kHi[7] = {
        0xab555555u, 0xcd999999u, 0xf1e1e1e1u, 0x01fe01feu, 0x01fffe00u, 0x01ffffffu, 0xfe000000u
    };
    uint32_t syn = static_cast<uint32_t>(ecc8 & 0x7Fu);
    for (int k = 0; k < 7; ++k) {
        const uint32_t pk = static_cast<uint32_t>(__builtin_popcount(w0 & kLo[k]) + __builtin_popcount(w1 & kHi[k])) & 1u;
        syn ^= (pk << k);
    }
    const uint32_t perr = static_cast<uint32_t>(__builtin_popcount(w0) + __builtin_popcount(w1) + __builtin_popcount(ecc8)) & 1u;
    if (syn == 0u && perr == 0u) return 0;
    if (perr == 1u) {
        if (syn == 0u || (syn & (syn - 1u)) == 0u) return 1;
        if (syn > 71u) return 2;
        const uint32_t p2_le = 32u - static_cast<uint32_t>(__builtin_clz(syn));
        const uint32_t bit = syn - 1u - p2_le;
        w64 ^= (1ULL << bit);
        return 1;
    }
    return 2;
}

// ----------------------------------------------------------------------------
// 3. IRIS Canary ABI & Runtime Descriptors
// ----------------------------------------------------------------------------

struct alignas(64) HoloSphereRazorCanary64 {
    uint64_t iris_state;
    uint64_t checksum;
    uint32_t sec_cnt;
    uint32_t ded_cnt;
    uint32_t poisoned;
    uint32_t step_ctr;
    uint32_t iris_runtime_digest_u32;
    uint32_t iris_mismatch_count_u32;
    uint32_t last_syndrome_u32;
    uint32_t rollback_cnt;
    uint32_t bos_violations;
    uint32_t iris_full_acc_sum;
    uint32_t iris_full_acc_xor;
    uint32_t last_mxfp8_scale_syndrome_u32;
};
static_assert(sizeof(HoloSphereRazorCanary64) == 64u, "HoloSphereRazorCanary64 must be 64 B");

SILIQWEN3_HD uint64_t compute_canary_checksum(const HoloSphereRazorCanary64& canary) noexcept {
    return canary.iris_state ^ static_cast<uint64_t>(canary.poisoned)
         ^ (static_cast<uint64_t>(canary.step_ctr) << 32)
         ^ static_cast<uint64_t>(canary.iris_runtime_digest_u32);
}

enum class WatchdogAction : uint32_t {
    CONTINUE = 0u,
    SAFE_HALT_DED_ROLLBACK = 2u,
    SAFE_HALT_BOS_CONTRACT = 4u,
};

inline WatchdogAction evaluate_canary_watchdog(
    const HoloSphereRazorCanary64& canary, uint32_t expected_iris_fmix32, bool check_iris
) noexcept {
    if (canary.bos_violations > 0u) return WatchdogAction::SAFE_HALT_BOS_CONTRACT;
    if (canary.ded_cnt > 0u || canary.poisoned != 0u) return WatchdogAction::SAFE_HALT_DED_ROLLBACK;
    if (check_iris && canary.iris_runtime_digest_u32 != expected_iris_fmix32) return WatchdogAction::SAFE_HALT_DED_ROLLBACK;
    if (canary.iris_mismatch_count_u32 > 0u) return WatchdogAction::SAFE_HALT_DED_ROLLBACK;
    if ((canary.step_ctr > 0u || check_iris) && canary.checksum != compute_canary_checksum(canary)) {
        return WatchdogAction::SAFE_HALT_DED_ROLLBACK;
    }
    return WatchdogAction::CONTINUE;
}

inline WatchdogAction record_iris_watchdog_result(
    HoloSphereRazorCanary64& canary, uint32_t expected_iris_fmix32, bool check_iris
) noexcept {
    if (check_iris && canary.iris_runtime_digest_u32 != expected_iris_fmix32) {
        ++canary.iris_mismatch_count_u32;
        canary.poisoned = 1u;
        canary.checksum = compute_canary_checksum(canary);
    }
    return evaluate_canary_watchdog(canary, expected_iris_fmix32, check_iris);
}

enum LinearId : uint32_t {
    LIN_Q = 0,
    LIN_K = 1,
    LIN_V = 2,
    LIN_O = 3,
    LIN_GATE = 4,
    LIN_UP = 5,
    LIN_DOWN = 6,
    LIN_LM_HEAD_G32 = 7
};

enum SlqwQuantFmt : uint32_t {
    SLQW_FMT_U1_G32 = 1u,
    SLQW_FMT_MXFP8_G32 = 2u
};

struct SlqwRuntimeLinearDesc {
    uint32_t layer_idx;
    uint32_t kind;
    uint32_t quant_fmt;
    uint32_t out_features;
    uint32_t in_features;
    uint32_t pad0;
    uint64_t group_offset;
};
static_assert(sizeof(SlqwRuntimeLinearDesc) == 32u, "SlqwRuntimeLinearDesc must be 32 B");

struct SlqwRuntimeLayerDesc {
    uint32_t layer_idx;
    uint32_t is_mxfp8;
    uint32_t lin_q;
    uint32_t lin_k;
    uint32_t lin_v;
    uint32_t lin_o;
    uint32_t lin_gate;
    uint32_t lin_up;
    uint32_t lin_down;
    uint32_t pad0;
    uint64_t off_in_nw;
    uint64_t off_pa_nw;
    uint64_t off_bq;
    uint64_t off_bk;
    uint64_t off_bv;
    uint64_t pad1;
};
static_assert(sizeof(SlqwRuntimeLayerDesc) == 88u, "SlqwRuntimeLayerDesc must be 88 B");

struct SlqwRuntimeHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t num_layers;
    uint32_t hidden_size;
    uint32_t interm_size;
    uint32_t vocab_size;
    uint32_t num_attn_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t num_linears;
    uint32_t rot_mode;
    uint32_t flags;
    uint64_t total_u4_groups;
    uint64_t total_mxfp8_groups;
    uint64_t total_norm_bias_f32;
    uint64_t total_payload_bytes;
    float    rms_norm_eps;
    float    rope_theta;
    uint32_t iris_step_device_fmix32;
    uint32_t iris_full_device_fmix32;
    uint32_t total_payload_crc32;
    uint32_t iris_golden_crc32;
    uint32_t reserved_u32[6];
};
static_assert(sizeof(SlqwRuntimeHeader) == 128u, "SlqwRuntimeHeader must be 128 B");

inline uint32_t compute_slqw_header_crc32(const SlqwRuntimeHeader& hdr) noexcept {
    uint8_t raw[128]{};
    std::memcpy(raw, &hdr, sizeof(raw));
    uint32_t crc = crc32_ieee_cpu(raw, 100u, 0u);
    crc = crc32_ieee_cpu(raw + 104u, 24u, crc);
    return crc;
}

constexpr uint64_t align_up_n(uint64_t n, uint64_t align) noexcept {
    return (n + (align - 1ULL)) & ~(align - 1ULL);
}

struct Qwen2V3ArenaLayout {
    uint32_t t_max;
    uint32_t batch_cap;
    KVMode   kv_mode;
    uint64_t sz_p1_u1_weights;
    uint64_t sz_p1_mxfp8_weights;
    uint64_t sz_p3_norms_biases;
    uint64_t one_k_bytes;
    uint64_t one_v_bytes;
    uint64_t sz_p5_kv_cache;
    uint64_t sz_p7_act_scratch;
    uint64_t sz_p8_canary;
    uint64_t total_arena_bytes;
};

constexpr bool range_fits_u64(uint64_t off, uint64_t len, uint64_t limit) noexcept {
    return len <= limit && off <= (limit - len);
}

constexpr Qwen2V3ArenaLayout compute_qwen2_v3_arena_layout(
    uint32_t t_max, uint32_t batch_cap, uint64_t u4_groups, uint64_t mxfp8_groups, KVMode kv_mode
) noexcept {
    Qwen2V3ArenaLayout lay{};
    lay.t_max = t_max;
    lay.batch_cap = batch_cap;
    lay.kv_mode = kv_mode;
    lay.sz_p1_u1_weights = align_up_n(u4_groups * 16ULL, 256ULL) + align_up_n(u4_groups * 4ULL, 256ULL);
    lay.sz_p1_mxfp8_weights = align_up_n(mxfp8_groups * 32ULL, 256ULL) + align_up_n(mxfp8_groups * 8ULL, 256ULL);
    lay.sz_p3_norms_biases = align_up_n(uint64_t(QWEN2_NORM_BIAS_F32_COUNT) * 4ULL, 256ULL)
                           + align_up_n(uint64_t(QWEN2_HEAD_DIM / 2u) * 4ULL, 256ULL);
    const uint64_t kv_slots_per_layer = uint64_t(batch_cap) * uint64_t(t_max);
    lay.one_k_bytes = align_up_n(kv_slots_per_layer * uint64_t(QWEN2_NUM_KV_HEADS) * uint64_t(kv_k_head_bytes(kv_mode)), 256ULL);
    lay.one_v_bytes = align_up_n(kv_slots_per_layer * uint64_t(QWEN2_NUM_KV_HEADS) * uint64_t(kv_v_head_bytes(kv_mode)), 256ULL);
    lay.sz_p5_kv_cache = uint64_t(QWEN2_NUM_LAYERS) * (lay.one_k_bytes + lay.one_v_bytes);
    lay.sz_p7_act_scratch = ACTIVATION_SCRATCH_BYTES;
    lay.sz_p8_canary = CANARY_TELEMETRY_BYTES;
    lay.total_arena_bytes = lay.sz_p1_u1_weights + lay.sz_p1_mxfp8_weights + lay.sz_p3_norms_biases
                          + lay.sz_p5_kv_cache + lay.sz_p7_act_scratch + lay.sz_p8_canary;
    return lay;
}

constexpr bool validate_qwen2_v3_arena_budget(
    const Qwen2V3ArenaLayout& lay, double max_mib = MAX_ARENA_VRAM_MIB
) noexcept {
    if (lay.t_max == 0u || lay.batch_cap == 0u) return false;
    if (lay.total_arena_bytes < lay.sz_p5_kv_cache) return false;
    const double mib = static_cast<double>(lay.total_arena_bytes) / (1024.0 * 1024.0);
    return mib <= max_mib;
}

inline std::vector<std::pair<uint32_t, uint32_t>> build_strided_step_windows(
    uint64_t arr_len_u32, uint32_t num_slices, uint32_t slice_len_u32
) {
    std::vector<std::pair<uint32_t, uint32_t>> out;
    if (arr_len_u32 == 0ULL || num_slices == 0u || slice_len_u32 == 0u) return out;
    if (arr_len_u32 <= uint64_t(num_slices) * uint64_t(slice_len_u32) || num_slices == 1u) {
        out.emplace_back(0u, static_cast<uint32_t>(arr_len_u32));
        return out;
    }
    const uint64_t max_off = arr_len_u32 - uint64_t(slice_len_u32);
    for (uint32_t k = 0u; k < num_slices; ++k) {
        const uint64_t off = (uint64_t(k) * max_off) / uint64_t(num_slices - 1u);
        out.emplace_back(static_cast<uint32_t>(off), slice_len_u32);
    }
    return out;
}

// ----------------------------------------------------------------------------
// 4. H_8 x Had.16.3, FP8 E4M3FN / E5M2, & Exact Q(sqrt(5)) V720 Codebook
// ----------------------------------------------------------------------------

inline uint64_t splitmix64_next_cpu(uint64_t& state) noexcept {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return z;
}

inline void generate_kv_sign_masks_128_cpu(uint64_t seed, uint32_t out_masks[4]) noexcept {
    for (int w = 0; w < 4; ++w) out_masks[w] = 0u;
    uint64_t st = seed;
    for (uint32_t d = 0u; d < 128u; ++d) {
        const uint64_t z = splitmix64_next_cpu(st);
        if ((z & 1ULL) != 0ULL) {  // -1 sign when z is odd (matches Python: 1 if z%2==0 else -1)
            out_masks[d >> 5] |= (1u << (d & 31u));
        }
    }
}

inline void had16_3_row_mul_cpu(const float* in16, float* out16) noexcept {
    for (int i = 0; i < 16; ++i) {
        const uint16_t m = kHad163RowNegMask[i];
        float acc = 0.0f;
        for (int j = 0; j < 16; ++j) acc += ((m >> j) & 1u) ? -in16[j] : in16[j];
        out16[i] = acc * 0.25f;
    }
}

inline void had16_3_col_mul_cpu(const float* in16, float* out16) noexcept {
    for (int i = 0; i < 16; ++i) {
        const uint16_t m = kHad163ColNegMask[i];
        float acc = 0.0f;
        for (int j = 0; j < 16; ++j) acc += ((m >> j) & 1u) ? -in16[j] : in16[j];
        out16[i] = acc * 0.25f;
    }
}

inline void h8_had163_fwd_cpu(const float in[128], float out[128], const uint32_t dm[4], const uint32_t sm[4]) noexcept {
    float tmp[128];
    for (uint32_t blk = 0u; blk < 8u; ++blk) {
        float x16[16], y16[16];
        for (uint32_t c = 0u; c < 16u; ++c) {
            const uint32_t d = blk * 16u + c;
            const float xv = in[d];
            x16[c] = (((dm[d >> 5] >> (d & 31u)) & 1u) != 0u) ? -xv : xv;
        }
        had16_3_row_mul_cpu(x16, y16);
        for (uint32_t r = 0u; r < 16u; ++r) {
            const uint32_t d = blk * 16u + r;
            const float yv = y16[r];
            tmp[d] = (((sm[d >> 5] >> (d & 31u)) & 1u) != 0u) ? -yv : yv;
        }
    }
    constexpr float INV_SQRT8 = 0.35355339059327373f;
    for (uint32_t blk = 0u; blk < 8u; ++blk) {
        for (uint32_t r = 0u; r < 16u; ++r) {
            float acc = 0.0f;
            for (uint32_t c = 0u; c < 8u; ++c) {
                const float v = tmp[c * 16u + r];
                acc += ((__builtin_popcount(blk & c) & 1) != 0) ? -v : v;
            }
            out[blk * 16u + r] = acc * INV_SQRT8;
        }
    }
}

inline void h8_had163_inv_cpu(const float in[128], float out[128], const uint32_t dm[4], const uint32_t sm[4]) noexcept {
    float tmp[128];
    constexpr float INV_SQRT8 = 0.35355339059327373f;
    for (uint32_t blk = 0u; blk < 8u; ++blk) {
        for (uint32_t r = 0u; r < 16u; ++r) {
            float acc = 0.0f;
            for (uint32_t c = 0u; c < 8u; ++c) {
                const float v = in[c * 16u + r];
                acc += ((__builtin_popcount(blk & c) & 1) != 0) ? -v : v;
            }
            const uint32_t d = blk * 16u + r;
            const float sv = acc * INV_SQRT8;
            tmp[d] = (((sm[d >> 5] >> (d & 31u)) & 1u) != 0u) ? -sv : sv;
        }
    }
    for (uint32_t blk = 0u; blk < 8u; ++blk) {
        float y16[16];
        had16_3_col_mul_cpu(tmp + blk * 16u, y16);
        for (uint32_t c = 0u; c < 16u; ++c) {
            const uint32_t d = blk * 16u + c;
            const float xv = y16[c];
            out[d] = (((dm[d >> 5] >> (d & 31u)) & 1u) != 0u) ? -xv : xv;
        }
    }
}

// Exact IEEE-style positive scale conversions matching torch.float8_e4m3fn / torch.float8_e5m2
SILIQWEN3_HD uint8_t f32_to_e4m3fn_pos_u8(float x) noexcept {
    if (!(x > 0.0f)) return 0u;
    if (x >= 448.0f) return 0x7Eu;  // (1 + 6/8) * 2^8 = 448.0
    if (x < 0.015625f) {            // < 2^-6: subnormal (step = 2^-9)
        const float scaled = x * 512.0f;
        const uint32_t fl = static_cast<uint32_t>(scaled);
        const float frac = scaled - static_cast<float>(fl);
        uint32_t man = fl;
        if (frac > 0.5f || (frac == 0.5f && (man & 1u) != 0u)) ++man;
        if (man >= 8u) return 0x08u;  // 1 * 2^-6
        return static_cast<uint8_t>(man);
    }
    uint32_t bits = 0u;
#ifdef __CUDA_ARCH__
    bits = __float_as_uint(x);
#else
    std::memcpy(&bits, &x, sizeof(bits));
#endif
    const int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    uint32_t e4 = static_cast<uint32_t>(exp_u + 7);
    const uint32_t mf = bits & 0x7FFFFFu;
    uint32_t man = mf >> 20;
    const uint32_t rem = mf & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (man & 1u) != 0u)) {
        ++man;
        if (man == 8u) { man = 0u; ++e4; }
    }
    if (e4 > 15u || (e4 == 15u && man > 6u)) { e4 = 15u; man = 6u; }
    return static_cast<uint8_t>((e4 << 3) | man);
}

SILIQWEN3_HD float e4m3fn_u8_to_f32_scalar(uint32_t b) noexcept {
    if ((b & 0x7Fu) == 0x7Fu) return 0.0f;
    const uint32_t sign = (b & 0x80u) << 24;
    const uint32_t exp = (b >> 3) & 0xFu;
    const uint32_t man = b & 0x7u;
    if (exp == 0u) {
        const float mag = static_cast<float>(man) * (1.0f / 512.0f);
        return (sign != 0u) ? -mag : mag;
    }
    const uint32_t bits = sign | ((exp + 120u) << 23) | (man << 20);
#ifdef __CUDA_ARCH__
    return __uint_as_float(bits);
#else
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

SILIQWEN3_HD uint8_t f32_to_e5m2_pos_u8(float x) noexcept {
    if (!(x > 0.0f)) return 0u;
    if (x >= 57344.0f) return 0x7Bu;  // (1 + 3/4) * 2^15 = 57344.0
    if (x < (1.0f / 16384.0f)) {      // < 2^-14: subnormal (step = 2^-16)
        const float scaled = x * 65536.0f;
        const uint32_t fl = static_cast<uint32_t>(scaled);
        const float frac = scaled - static_cast<float>(fl);
        uint32_t man = fl;
        if (frac > 0.5f || (frac == 0.5f && (man & 1u) != 0u)) ++man;
        if (man >= 4u) return 0x04u;  // 1 * 2^-14
        return static_cast<uint8_t>(man);
    }
    uint32_t bits = 0u;
#ifdef __CUDA_ARCH__
    bits = __float_as_uint(x);
#else
    std::memcpy(&bits, &x, sizeof(bits));
#endif
    const int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    uint32_t e5 = static_cast<uint32_t>(exp_u + 15);
    const uint32_t mf = bits & 0x7FFFFFu;
    uint32_t man = mf >> 21;
    const uint32_t rem = mf & 0x1FFFFFu;
    if (rem > 0x100000u || (rem == 0x100000u && (man & 1u) != 0u)) {
        ++man;
        if (man == 4u) { man = 0u; ++e5; }
    }
    if (e5 >= 31u) { e5 = 30u; man = 3u; }
    return static_cast<uint8_t>((e5 << 2) | man);
}

SILIQWEN3_HD float e5m2_u8_to_f32_scalar(uint32_t b) noexcept {
    const uint32_t exp = (b >> 2) & 0x1Fu;
    const uint32_t man = b & 0x3u;
    if (exp == 31u) return 0.0f;
    const uint32_t sign = (b & 0x80u) << 24;
    if (exp == 0u) {
        const float mag = static_cast<float>(man) * (1.0f / 65536.0f);
        return (sign != 0u) ? -mag : mag;
    }
    const uint32_t bits = sign | ((exp + 112u) << 23) | (man << 21);
#ifdef __CUDA_ARCH__
    return __uint_as_float(bits);
#else
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

inline float e3m3_unsigned_val(int code, int bias) noexcept {
    const int e = (code >> 3) & 7;
    const int m = code & 7;
    if (e == 0) return (static_cast<float>(m) / 8.0f) * std::ldexp(1.0f, 1 - bias);
    return (1.0f + static_cast<float>(m) / 8.0f) * std::ldexp(1.0f, e - bias);
}

// Exact Q(sqrt(5)) construction of V720 = V120 U V600 matching Python build_v120_v600_v720_f64
struct QSqrt5Cpu {
    int64_t a = 0;
    int64_t b = 0;
    int64_t d = 1;

    static int64_t gcd64(int64_t x, int64_t y) noexcept {
        x = (x < 0) ? -x : x;
        y = (y < 0) ? -y : y;
        while (y != 0) { const int64_t t = x % y; x = y; y = t; }
        return x;
    }

    static QSqrt5Cpu make(int64_t na, int64_t nb, int64_t nd) noexcept {
        if (nd < 0) { na = -na; nb = -nb; nd = -nd; }
        const int64_t g = gcd64(gcd64(na, nb), nd);
        return QSqrt5Cpu{na / g, nb / g, nd / g};
    }

    QSqrt5Cpu operator+(const QSqrt5Cpu& o) const noexcept {
        return make(a * o.d + o.a * d, b * o.d + o.b * d, d * o.d);
    }
    QSqrt5Cpu operator*(const QSqrt5Cpu& o) const noexcept {
        return make(a * o.a + 5 * b * o.b, a * o.b + b * o.a, d * o.d);
    }
    bool operator==(const QSqrt5Cpu& o) const noexcept {
        return a == o.a && b == o.b && d == o.d;
    }
    bool operator<(const QSqrt5Cpu& o) const noexcept {
        if (a != o.a) return a < o.a;
        if (b != o.b) return b < o.b;
        return d < o.d;
    }
    double to_double() const noexcept {
        return (static_cast<double>(a) + static_cast<double>(b) * std::sqrt(5.0)) / static_cast<double>(d);
    }
};

struct V720Vec4 {
    float x, y, z, w;
};

inline std::vector<V720Vec4> build_v720_codebook_cpu() {
    using Q4 = std::array<QSqrt5Cpu, 4>;
    std::set<Q4> v120_set;
    const QSqrt5Cpu zs = QSqrt5Cpu::make(0, 0, 1);
    for (int idx = 0; idx < 4; ++idx) {
        for (int s : {-1, 1}) {
            Q4 v{zs, zs, zs, zs};
            v[static_cast<size_t>(idx)] = QSqrt5Cpu::make(s, 0, 1);
            v120_set.insert(v);
        }
    }
    for (int m = 0; m < 16; ++m) {
        Q4 v;
        for (int i = 0; i < 4; ++i) {
            const int s = ((m >> i) & 1) ? 1 : -1;
            v[static_cast<size_t>(i)] = QSqrt5Cpu::make(s, 0, 2);
        }
        v120_set.insert(v);
    }
    const int pms[12][4] = {
        {0,1,2,3}, {0,2,3,1}, {0,3,1,2}, {1,0,3,2},
        {1,2,0,3}, {1,3,2,0}, {2,0,1,3}, {2,1,3,0},
        {2,3,0,1}, {3,0,2,1}, {3,1,0,2}, {3,2,1,0}
    };
    for (int pi = 0; pi < 12; ++pi) {
        for (int sm = 0; sm < 8; ++sm) {
            const int s1 = (sm & 1) ? 1 : -1;
            const int s2 = (sm & 2) ? 1 : -1;
            const int s3 = (sm & 4) ? 1 : -1;
            const Q4 base{
                zs,
                QSqrt5Cpu::make(s1, 0, 2),
                QSqrt5Cpu::make(s2, s2, 4),
                QSqrt5Cpu::make(-s3, s3, 4)
            };
            Q4 v{
                base[static_cast<size_t>(pms[pi][0])],
                base[static_cast<size_t>(pms[pi][1])],
                base[static_cast<size_t>(pms[pi][2])],
                base[static_cast<size_t>(pms[pi][3])]
            };
            v120_set.insert(v);
        }
    }
    std::vector<Q4> v120(v120_set.begin(), v120_set.end());
    std::vector<V720Vec4> out;
    out.reserve(720);
    for (const auto& q : v120) {
        out.push_back(V720Vec4{
            static_cast<float>(q[0].to_double()),
            static_cast<float>(q[1].to_double()),
            static_cast<float>(q[2].to_double()),
            static_cast<float>(q[3].to_double())
        });
    }
    const QSqrt5Cpu half_phi = QSqrt5Cpu::make(1, 1, 4);
    std::vector<std::set<int>> adj(v120.size());
    for (size_t i = 0; i < v120.size(); ++i) {
        for (size_t j = i + 1; j < v120.size(); ++j) {
            const QSqrt5Cpu dp = v120[i][0] * v120[j][0] + v120[i][1] * v120[j][1]
                               + v120[i][2] * v120[j][2] + v120[i][3] * v120[j][3];
            if (dp == half_phi) {
                adj[i].insert(static_cast<int>(j));
                adj[j].insert(static_cast<int>(i));
            }
        }
    }
    std::map<Q4, Q4> v600_map;
    for (size_t i = 0; i < v120.size(); ++i) {
        for (int j : adj[i]) {
            if (j <= static_cast<int>(i)) continue;
            for (int k : adj[i]) {
                if (k <= j || adj[static_cast<size_t>(j)].count(k) == 0u) continue;
                for (int l : adj[i]) {
                    if (l <= k || adj[static_cast<size_t>(j)].count(l) == 0u || adj[static_cast<size_t>(k)].count(l) == 0u) continue;
                    Q4 s4{
                        v120[i][0] + v120[static_cast<size_t>(j)][0] + v120[static_cast<size_t>(k)][0] + v120[static_cast<size_t>(l)][0],
                        v120[i][1] + v120[static_cast<size_t>(j)][1] + v120[static_cast<size_t>(k)][1] + v120[static_cast<size_t>(l)][1],
                        v120[i][2] + v120[static_cast<size_t>(j)][2] + v120[static_cast<size_t>(k)][2] + v120[static_cast<size_t>(l)][2],
                        v120[i][3] + v120[static_cast<size_t>(j)][3] + v120[static_cast<size_t>(k)][3] + v120[static_cast<size_t>(l)][3]
                    };
                    v600_map[s4] = s4;
                }
            }
        }
    }
    const double inv_norm = 1.0 / std::sqrt(7.0 + 3.0 * std::sqrt(5.0));
    for (const auto& kv : v600_map) {
        out.push_back(V720Vec4{
            static_cast<float>(kv.second[0].to_double() * inv_norm),
            static_cast<float>(kv.second[1].to_double() * inv_norm),
            static_cast<float>(kv.second[2].to_double() * inv_norm),
            static_cast<float>(kv.second[3].to_double() * inv_norm)
        });
    }
    return out;
}

// ----------------------------------------------------------------------------
// 5. Hardened 100 Hz Live NVML Power, Energy, Thermal & Throttle Monitor
// ----------------------------------------------------------------------------

struct NvmlSampleWindow {
    double avg_power_w = 0.0;
    double min_power_w = 0.0;
    double peak_power_w = 0.0;
    double energy_j = 0.0;
    double energy_wh = 0.0;
    double duration_s = 0.0;
    double effective_hz = 0.0;
    double temp_mean_c = 0.0;
    double temp_max_c = 0.0;
    uint32_t sample_count = 0u;
    uint64_t throttle_mask = 0ULL;
    uint64_t unknown_bits = 0ULL;
    bool telemetry_complete = false;
    bool valid = false;
};

class NvmlSampler100Hz {
public:
    static constexpr uint64_t KNOWN_THROTTLE_MASK = 0x1FFULL;  // bits 0..8

    NvmlSampler100Hz() = default;
    ~NvmlSampler100Hz() { shutdown(); }

    bool init(int gpu_index = 0) {
        std::lock_guard<std::mutex> lk(mu_);
        if (ready_) return true;
        handle_ = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
        if (!handle_) return false;
        using InitFn = int (*)();
        using ShutFn = int (*)();
        using DevFn = int (*)(unsigned int, void**);
        using PowFn = int (*)(void*, unsigned int*);
        using TmpFn = int (*)(void*, int, unsigned int*);
        using ThrFn = int (*)(void*, unsigned long long*);
        fn_init_ = reinterpret_cast<InitFn>(dlsym(handle_, "nvmlInit_v2"));
        fn_shut_ = reinterpret_cast<ShutFn>(dlsym(handle_, "nvmlShutdown"));
        fn_dev_ = reinterpret_cast<DevFn>(dlsym(handle_, "nvmlDeviceGetHandleByIndex_v2"));
        fn_pow_ = reinterpret_cast<PowFn>(dlsym(handle_, "nvmlDeviceGetPowerUsage"));
        fn_tmp_ = reinterpret_cast<TmpFn>(dlsym(handle_, "nvmlDeviceGetTemperature"));
        fn_thr_ = reinterpret_cast<ThrFn>(dlsym(handle_, "nvmlDeviceGetCurrentClocksThrottleReasons"));
        if (!fn_init_ || !fn_shut_ || !fn_dev_ || !fn_pow_ || !fn_tmp_ || !fn_thr_) {
            dlclose(handle_); handle_ = nullptr;
            return false;
        }
        if (fn_init_() != 0) {
            dlclose(handle_); handle_ = nullptr;
            return false;
        }
        inited_ = true;
        if (fn_dev_(static_cast<unsigned int>(gpu_index), &dev_) != 0 || !dev_) {
            (void)fn_shut_();
            inited_ = false;
            dev_ = nullptr;
            dlclose(handle_); handle_ = nullptr;
            return false;
        }
        ready_ = true;
        return true;
    }

    bool start() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!ready_ || worker_.joinable()) return false;
        stop_flag_.store(false, std::memory_order_release);
        samples_t_mw_.clear();
        temp_sum_c_ = 0.0;
        temp_cnt_ = 0u;
        peak_c_ = 0.0;
        throttle_or_ = 0ULL;
        thr_cnt_ = 0u;
        thr_fail_cnt_ = 0u;
        t0_ = std::chrono::steady_clock::now();
        worker_ = std::thread([this]() {
            auto next_tick = t0_;
            while (!stop_flag_.load(std::memory_order_acquire)) {
                unsigned int mw = 0, tc = 0;
                unsigned long long thr = 0ULL;
                const auto now = std::chrono::steady_clock::now();
                const double t_s = std::chrono::duration<double>(now - t0_).count();
                const bool p_ok = (fn_pow_(dev_, &mw) == 0 && mw > 0u);
                const bool t_ok = (fn_tmp_(dev_, 0, &tc) == 0);
                const bool r_ok = (fn_thr_ && fn_thr_(dev_, &thr) == 0);
                {
                    std::lock_guard<std::mutex> lk2(mu_);
                    if (p_ok) samples_t_mw_.emplace_back(t_s, mw);
                    if (t_ok) {
                        const double dc = static_cast<double>(tc);
                        temp_sum_c_ += dc;
                        ++temp_cnt_;
                        peak_c_ = std::max(peak_c_, dc);
                    }
                    if (r_ok) {
                        throttle_or_ |= static_cast<uint64_t>(thr);
                        ++thr_cnt_;
                    } else {
                        ++thr_fail_cnt_;
                    }
                }
                next_tick += std::chrono::milliseconds(10);
                const auto after = std::chrono::steady_clock::now();
                if (next_tick <= after) next_tick = after + std::chrono::milliseconds(10);
                std::this_thread::sleep_until(next_tick);
            }
        });
        return true;
    }

    NvmlSampleWindow stop() {
        NvmlSampleWindow out{};
        if (!ready_) return out;
        stop_flag_.store(true, std::memory_order_release);
        if (worker_.joinable()) worker_.join();
        const auto t1 = std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> lk(mu_);
        out.duration_s = std::chrono::duration<double>(t1 - t0_).count();
        if (samples_t_mw_.empty() || out.duration_s <= 0.0 || temp_cnt_ == 0u) return out;
        out.sample_count = static_cast<uint32_t>(samples_t_mw_.size());
        out.effective_hz = static_cast<double>(out.sample_count) / out.duration_s;
        out.temp_max_c = peak_c_;
        out.temp_mean_c = temp_sum_c_ / static_cast<double>(temp_cnt_);
        out.throttle_mask = throttle_or_;
        out.unknown_bits = throttle_or_ & ~KNOWN_THROTTLE_MASK;
        double pmin = 1.0e9, pmax = 0.0;
        for (const auto& s : samples_t_mw_) {
            const double w = static_cast<double>(s.second) * 1.0e-3;
            pmin = std::min(pmin, w);
            pmax = std::max(pmax, w);
        }
        out.min_power_w = pmin;
        out.peak_power_w = pmax;
        if (samples_t_mw_.size() >= 2u) {
            double e_j = 0.0;
            const double first_w = static_cast<double>(samples_t_mw_.front().second) * 1.0e-3;
            const double last_w = static_cast<double>(samples_t_mw_.back().second) * 1.0e-3;
            if (samples_t_mw_.front().first > 0.0) e_j += first_w * samples_t_mw_.front().first;
            for (size_t i = 1u; i < samples_t_mw_.size(); ++i) {
                const double dt = std::max(0.0, samples_t_mw_[i].first - samples_t_mw_[i - 1u].first);
                const double p0 = static_cast<double>(samples_t_mw_[i - 1u].second) * 1.0e-3;
                const double p1 = static_cast<double>(samples_t_mw_[i].second) * 1.0e-3;
                e_j += 0.5 * (p0 + p1) * dt;
            }
            if (out.duration_s > samples_t_mw_.back().first) e_j += last_w * (out.duration_s - samples_t_mw_.back().first);
            out.energy_j = e_j;
            out.avg_power_w = e_j / out.duration_s;
        } else {
            out.avg_power_w = static_cast<double>(samples_t_mw_[0].second) * 1.0e-3;
            out.energy_j = out.avg_power_w * out.duration_s;
        }
        out.energy_wh = out.energy_j / 3600.0;
        out.telemetry_complete = evaluate_telemetry_complete(
            out.sample_count, out.effective_hz, out.temp_mean_c, out.temp_max_c,
            out.avg_power_w, out.duration_s, out.unknown_bits,
            fn_thr_ != nullptr, thr_cnt_, thr_fail_cnt_);
        out.valid = out.telemetry_complete;
        return out;
    }

    static bool evaluate_telemetry_complete(
        uint32_t sample_count, double effective_hz, double temp_mean_c, double temp_max_c,
        double avg_power_w, double duration_s, uint64_t unknown_bits,
        bool has_fn_thr, uint32_t thr_cnt, uint32_t thr_fail_cnt
    ) noexcept {
        return (sample_count >= 10u)
            && (effective_hz >= 95.0 && effective_hz <= 500.0)
            && (temp_mean_c > 0.0 && temp_mean_c <= temp_max_c && temp_max_c <= 115.0)
            && (avg_power_w >= 1.0 && avg_power_w <= 600.0)
            && (duration_s > 0.0 && duration_s <= 86400.0)
            && (unknown_bits == 0ULL)
            && has_fn_thr
            && (thr_cnt > 0u)
            && (thr_fail_cnt == 0u);
    }

    void shutdown() {
        stop_flag_.store(true, std::memory_order_release);
        if (worker_.joinable()) worker_.join();
        std::lock_guard<std::mutex> lk(mu_);
        if (inited_ && fn_shut_) { (void)fn_shut_(); }
        inited_ = false;
        ready_ = false;
        dev_ = nullptr;
        if (handle_) { dlclose(handle_); handle_ = nullptr; }
    }

private:
    std::mutex mu_;
    void* handle_ = nullptr;
    void* dev_ = nullptr;
    int (*fn_init_)() = nullptr;
    int (*fn_shut_)() = nullptr;
    int (*fn_dev_)(unsigned int, void**) = nullptr;
    int (*fn_pow_)(void*, unsigned int*) = nullptr;
    int (*fn_tmp_)(void*, int, unsigned int*) = nullptr;
    int (*fn_thr_)(void*, unsigned long long*) = nullptr;
    bool inited_ = false;
    bool ready_ = false;
    std::atomic<bool> stop_flag_{false};
    std::thread worker_;
    std::vector<std::pair<double, unsigned int>> samples_t_mw_;
    double temp_sum_c_ = 0.0;
    uint32_t temp_cnt_ = 0u;
    double peak_c_ = 0.0;
    uint64_t throttle_or_ = 0ULL;
    uint32_t thr_cnt_ = 0u;
    uint32_t thr_fail_cnt_ = 0u;
    std::chrono::steady_clock::time_point t0_{};
};

// ----------------------------------------------------------------------------
// 6. Pure-CPU Self-Test (Compiled & Executed Under ASan + UBSan)
// ----------------------------------------------------------------------------

inline int run_arena_cpu_selftest() {
    // 1. IEEE CRC-32 test vector
    const char vec[9] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    if (crc32_ieee_cpu(vec, 9u, 0u) != 0xCBF43926u) return 1;

    // 2. Full 64-bit Hamming(72,64) SECDED across 64 data + 8 ECC + DED pairs
    const uint64_t seeds[4] = {
        0x0123456789ABCDEFull, 0xFEDCBA9876543210ull, 0xA5A55A5AF0F00F0Full, 0x00000000FFFFFFFFull
    };
    for (int s = 0; s < 4; ++s) {
        const uint8_t ecc = secded72_encode_cpu(seeds[s]);
        uint64_t clean = seeds[s];
        if (secded72_decode_heal_cpu(clean, ecc) != 0 || clean != seeds[s]) return 1;
        for (int b = 0; b < 64; ++b) {
            uint64_t cor = seeds[s] ^ (1ULL << b);
            if (secded72_decode_heal_cpu(cor, ecc) != 1 || cor != seeds[s]) return 1;
        }
        for (int eb = 0; eb < 8; ++eb) {
            uint64_t cw = seeds[s];
            if (secded72_decode_heal_cpu(cw, static_cast<uint8_t>(ecc ^ (1u << eb))) != 1 || cw != seeds[s]) return 1;
        }
        for (int p = 0; p < 32; ++p) {
            uint64_t ded = seeds[s] ^ (1ULL << p) ^ (1ULL << (63 - p));
            if (secded72_decode_heal_cpu(ded, ecc) != 2) return 1;
        }
    }

    // 3. Sloane Had.16.3 + full H_8 x Had.16.3 (128D) exact orthogonality
    for (int c = 0; c < 16; ++c) {
        float x[16]{}, r[16]{}, y[16]{};
        x[c] = 1.0f;
        had16_3_row_mul_cpu(x, r);
        had16_3_col_mul_cpu(r, y);
        for (int i = 0; i < 16; ++i) {
            if (std::fabs(y[i] - (i == c ? 1.0f : 0.0f)) > 1e-6f) return 1;
        }
    }
    uint32_t dm[4]{}, sm[4]{};
    generate_kv_sign_masks_128_cpu(KV_D_SEED_BASE, dm);
    generate_kv_sign_masks_128_cpu(KV_S_SEED_BASE, sm);
    float xin[128], yrot[128], xrec[128];
    for (int i = 0; i < 128; ++i) xin[i] = std::cos(0.17f * float(i + 1)) * 3.0f;
    h8_had163_fwd_cpu(xin, yrot, dm, sm);
    h8_had163_inv_cpu(yrot, xrec, dm, sm);
    for (int i = 0; i < 128; ++i) {
        if (std::fabs(xin[i] - xrec[i]) > 1e-5f) return 1;
    }

    // 4. FP8 E4M3FN / E5M2 exact scale roundtrips + V720 720-entry unit-norm construction
    if (f32_to_e4m3fn_pos_u8(1.0f) != 0x38u || std::fabs(e4m3fn_u8_to_f32_scalar(0x38u) - 1.0f) > 1e-7f) return 1;
    if (f32_to_e4m3fn_pos_u8(448.0f) != 0x7Eu || std::fabs(e4m3fn_u8_to_f32_scalar(0x7Eu) - 448.0f) > 1e-5f) return 1;
    if (f32_to_e5m2_pos_u8(1.0f) != 0x3Cu || std::fabs(e5m2_u8_to_f32_scalar(0x3Cu) - 1.0f) > 1e-7f) return 1;
    const std::vector<V720Vec4> v720 = build_v720_codebook_cpu();
    if (v720.size() != 720u) return 1;
    for (const auto& q : v720) {
        const double n2 = double(q.x) * q.x + double(q.y) * q.y + double(q.z) * q.z + double(q.w) * q.w;
        if (std::fabs(n2 - 1.0) > 1e-5) return 1;
    }

    // 5. IRIS state + Watchdog checks
    uint32_t s0 = 0u, x0 = 0u;
    iris_accum_word(0u, 0x12345678u, s0, x0);
    const uint32_t d0 = iris_finalize_fmix32(s0, x0);
    if (d0 == 0u || d0 != iris_finalize_fmix32(s0, x0)) return 1;
    HoloSphereRazorCanary64 can{};
    can.iris_runtime_digest_u32 = d0;
    can.checksum = compute_canary_checksum(can);
    if (evaluate_canary_watchdog(can, d0, true) != WatchdogAction::CONTINUE) return 1;
    if (record_iris_watchdog_result(can, d0 ^ 1u, true) != WatchdogAction::SAFE_HALT_DED_ROLLBACK) return 1;

    // 6. Static Arena checks across BF16, 3b3b, 3b2b, V720 + NVML guard checks
    constexpr uint64_t u4_grps = 45312000ULL;
    constexpr uint64_t mx_grps = 2924544ULL;
    const auto lay_bf16_128k = compute_qwen2_v3_arena_layout(QWEN2_EXT_CTX_128K, 1u, u4_grps, mx_grps, KVMode::BF16);
    const auto lay_3b3b_128k = compute_qwen2_v3_arena_layout(QWEN2_EXT_CTX_128K, 1u, u4_grps, mx_grps, KVMode::HAD163_3B3B);
    const auto lay_3b2b_128k = compute_qwen2_v3_arena_layout(QWEN2_EXT_CTX_128K, 1u, u4_grps, mx_grps, KVMode::HAD163_3B2B);
    const auto lay_v720_128k = compute_qwen2_v3_arena_layout(QWEN2_EXT_CTX_128K, 1u, u4_grps, mx_grps, KVMode::V720_64B);
    const auto lay_3b3b_b16_32k = compute_qwen2_v3_arena_layout(QWEN2_NATIVE_CTX, 16u, u4_grps, mx_grps, KVMode::HAD163_3B3B);
    const auto lay_3b3b_b16_128k = compute_qwen2_v3_arena_layout(QWEN2_EXT_CTX_128K, 16u, u4_grps, mx_grps, KVMode::HAD163_3B3B);
    if (!validate_qwen2_v3_arena_budget(lay_bf16_128k, MAX_ARENA_VRAM_MIB)) return 1;
    if (!validate_qwen2_v3_arena_budget(lay_3b3b_128k, MAX_128K_3B3B_VRAM_MIB)) return 1;
    if (!validate_qwen2_v3_arena_budget(lay_3b2b_128k, MAX_128K_3B3B_VRAM_MIB)) return 1;
    if (!validate_qwen2_v3_arena_budget(lay_v720_128k, MAX_128K_3B3B_VRAM_MIB)) return 1;
    if (!validate_qwen2_v3_arena_budget(lay_3b3b_b16_32k, MAX_ARENA_VRAM_MIB)) return 1;
    if (validate_qwen2_v3_arena_budget(lay_3b3b_b16_128k, MAX_ARENA_VRAM_MIB)) return 1;
    if ((NvmlSampler100Hz::KNOWN_THROTTLE_MASK & (1ULL << 8)) == 0ULL) return 1;
    if ((NvmlSampler100Hz::KNOWN_THROTTLE_MASK & (1ULL << 9)) != 0ULL) return 1;
    if (!NvmlSampler100Hz::evaluate_telemetry_complete(150u, 100.0, 65.0, 68.0, 75.0, 1.5, 0ULL, true, 150u, 0u)) return 1;
    if (NvmlSampler100Hz::evaluate_telemetry_complete(150u, 100.0, 65.0, 68.0, 75.0, 1.5, 0ULL, false, 150u, 0u)) return 1;
    if (NvmlSampler100Hz::evaluate_telemetry_complete(150u, 100.0, 65.0, 68.0, 75.0, 1.5, 0ULL, true, 0u, 0u)) return 1;
    if (NvmlSampler100Hz::evaluate_telemetry_complete(150u, 100.0, 65.0, 68.0, 75.0, 1.5, 0ULL, true, 149u, 1u)) return 1;
    if (NvmlSampler100Hz::evaluate_telemetry_complete(150u, 100.0, 65.0, 68.0, 75.0, 1.5, 512ULL, true, 150u, 0u)) return 1;
    {
        NvmlSampler100Hz nvml;
        if (nvml.start()) return 1;
        const NvmlSampleWindow w_empty = nvml.stop();
        if (w_empty.valid || w_empty.telemetry_complete) return 1;
        nvml.shutdown();
    }

    std::printf(
        "CPU_SELFTEST_PASS crc32=0x%08x v720=720 bf16_128k_mib=%.2f kv3b3b_128k_mib=%.2f kv3b2b_128k_mib=%.2f v720_128k_mib=%.2f b16_32k_3b3b_mib=%.2f\n",
        crc32_ieee_cpu(vec, 9u, 0u),
        double(lay_bf16_128k.total_arena_bytes) / (1024.0 * 1024.0),
        double(lay_3b3b_128k.total_arena_bytes) / (1024.0 * 1024.0),
        double(lay_3b2b_128k.total_arena_bytes) / (1024.0 * 1024.0),
        double(lay_v720_128k.total_arena_bytes) / (1024.0 * 1024.0),
        double(lay_3b3b_b16_32k.total_arena_bytes) / (1024.0 * 1024.0));
    return 0;
}

}  // namespace siliqwen3

#endif  // SILIQWEN3_QWEN2_ARENA_HPP
