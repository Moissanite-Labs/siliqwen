// SPDX-License-Identifier: Apache-2.0
// SiliQwen 2.0 (Qwen2.5-1.5B-Instruct) Bare-Metal Static Arena,
// Sloane Had.16.3 Sign Masks, L0/L27 MXFP8 + Hamming(72,64) SECDED,
// On-Device Murmur3-fmix32 IRIS Watchdog, Pre-Commit DED Rollback, & 100 Hz NVML Sampler.
// Pure C++20 header (compiles standalone under g++ -std=c++20 AND nvcc -arch=sm_86).

#ifndef SILIQWEN2_ARENA_HPP
#define SILIQWEN2_ARENA_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <thread>
#include <utility>
#include <vector>

#ifdef __CUDACC__
#define SQ2_HD __host__ __device__ __forceinline__
#else
#define SQ2_HD inline
#endif

namespace siliqwen2 {

// ----------------------------------------------------------------------------
// 1. Pinned Qwen2.5-1.5B-Instruct Architectural & .slqw Wire Constants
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
static constexpr double   MAX_128K_VRAM_MIB          = 5939.2;       // 5.8 GiB ceiling

static constexpr uint32_t IRIS_WEYL_MIX              = 0x9E3779B9u;

// Sloane Had.16.3 row & column negative sign bitmasks (16x16 orthogonal Hadamard * 0.25)
static constexpr uint16_t kHad163RowNegMask[16] = {
    0x0000u, 0xaaaau, 0xccccu, 0x6666u, 0xf0f0u, 0x5a5au, 0x3c3cu, 0x9696u,
    0xff00u, 0x17e8u, 0x8b74u, 0x639cu, 0x2dd2u, 0xc53au, 0x59a6u, 0xb14eu
};
static constexpr uint16_t kHad163ColNegMask[16] = {
    0x0000u, 0xf0aau, 0xccccu, 0xaa66u, 0x3cf0u, 0x665au, 0x963cu, 0x5a96u,
    0xff00u, 0x0faau, 0x33ccu, 0x5566u, 0xc3f0u, 0x995au, 0x693cu, 0xa596u
};

// ----------------------------------------------------------------------------
// 2. Murmur3-fmix32 Device/Host IRIS + IEEE CRC-32 + Hamming(72,64) SECDED
// ----------------------------------------------------------------------------

SQ2_HD uint32_t iris_fmix32(uint32_t h) noexcept {
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

SQ2_HD void iris_accum_word(uint32_t global_idx, uint32_t word, uint32_t& acc_sum, uint32_t& acc_xor) noexcept {
    acc_sum += iris_fmix32(global_idx ^ word ^ IRIS_WEYL_MIX);
    acc_xor ^= iris_fmix32((global_idx * IRIS_WEYL_MIX) ^ ~word);
}

SQ2_HD uint32_t iris_finalize_fmix32(uint32_t acc_sum, uint32_t acc_xor) noexcept {
    return iris_fmix32(acc_sum ^ acc_xor ^ IRIS_WEYL_MIX);
}

struct IrisSegDesc {
    const uint32_t* ptr;
    uint32_t n_words;
    uint32_t base_offset;
};

inline uint32_t crc32_ieee_cpu(const void* data, size_t len, uint32_t seed = 0u) noexcept {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint32_t crc = seed ^ 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint32_t>(p[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(crc & 1u));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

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

SQ2_HD uint64_t compute_canary_checksum(const HoloSphereRazorCanary64& canary) noexcept {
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
    uint32_t rot_mode;                   // 0=Block-H4, 1=Sloane Had.16.3
    uint32_t flags;                      // bit0: L0/L27 MXFP8 protected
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

struct Qwen2ArenaLayout {
    uint32_t t_max;
    uint32_t batch_cap;
    uint64_t sz_p1_u1_weights;
    uint64_t sz_p1_mxfp8_weights;
    uint64_t sz_p3_norms_biases;
    uint64_t sz_p5_kv_cache;
    uint64_t sz_p7_act_scratch;
    uint64_t sz_p8_canary;
    uint64_t total_arena_bytes;
};

constexpr bool range_fits_u64(uint64_t off, uint64_t len, uint64_t limit) noexcept {
    return len <= limit && off <= (limit - len);
}

constexpr Qwen2ArenaLayout compute_qwen2_arena_layout(
    uint32_t t_max, uint32_t batch_cap, uint64_t u4_groups, uint64_t mxfp8_groups
) noexcept {
    Qwen2ArenaLayout lay{};
    lay.t_max = t_max;
    lay.batch_cap = batch_cap;
    lay.sz_p1_u1_weights = align_up_n(u4_groups * 16ULL, 256ULL) + align_up_n(u4_groups * 4ULL, 256ULL);
    lay.sz_p1_mxfp8_weights = align_up_n(mxfp8_groups * 32ULL, 256ULL) + align_up_n(mxfp8_groups * 8ULL, 256ULL);
    lay.sz_p3_norms_biases = align_up_n(uint64_t(QWEN2_NORM_BIAS_F32_COUNT) * 4ULL, 256ULL)
                           + align_up_n(uint64_t(QWEN2_HEAD_DIM / 2u) * 4ULL, 256ULL);
    const uint64_t kv_slots_per_layer = uint64_t(batch_cap) * uint64_t(t_max);
    const uint64_t one_layer_kv = align_up_n(
        kv_slots_per_layer * uint64_t(QWEN2_NUM_KV_HEADS) * uint64_t(QWEN2_HEAD_DIM) * 2ULL, 256ULL);
    lay.sz_p5_kv_cache = uint64_t(QWEN2_NUM_LAYERS) * 2ULL * one_layer_kv;
    lay.sz_p7_act_scratch = ACTIVATION_SCRATCH_BYTES;
    lay.sz_p8_canary = CANARY_TELEMETRY_BYTES;
    lay.total_arena_bytes = lay.sz_p1_u1_weights + lay.sz_p1_mxfp8_weights + lay.sz_p3_norms_biases
                          + lay.sz_p5_kv_cache + lay.sz_p7_act_scratch + lay.sz_p8_canary;
    return lay;
}

constexpr bool validate_qwen2_arena_budget(
    const Qwen2ArenaLayout& lay, double max_mib = MAX_128K_VRAM_MIB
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

// ----------------------------------------------------------------------------
// 4. 100 Hz Live NVML Power, Energy & Thermal Monitor
// ----------------------------------------------------------------------------

struct NvmlSampleWindow {
    double avg_power_w = 0.0;
    double energy_j = 0.0;
    double energy_wh = 0.0;
    double duration_s = 0.0;
    double effective_hz = 0.0;
    double peak_temp_c = 0.0;
    uint32_t sample_count = 0u;
    bool valid = false;
};

class NvmlSampler100Hz {
public:
    NvmlSampler100Hz() = default;
    ~NvmlSampler100Hz() { shutdown(); }

    bool init(int gpu_index = 0) {
        if (ready_) return true;
        handle_ = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
        if (!handle_) return false;
        using InitFn = int (*)();
        using ShutFn = int (*)();
        using DevFn = int (*)(unsigned int, void**);
        using PowFn = int (*)(void*, unsigned int*);
        using TmpFn = int (*)(void*, int, unsigned int*);
        fn_init_ = reinterpret_cast<InitFn>(dlsym(handle_, "nvmlInit_v2"));
        fn_shut_ = reinterpret_cast<ShutFn>(dlsym(handle_, "nvmlShutdown"));
        fn_dev_ = reinterpret_cast<DevFn>(dlsym(handle_, "nvmlDeviceGetHandleByIndex_v2"));
        fn_pow_ = reinterpret_cast<PowFn>(dlsym(handle_, "nvmlDeviceGetPowerUsage"));
        fn_tmp_ = reinterpret_cast<TmpFn>(dlsym(handle_, "nvmlDeviceGetTemperature"));
        if (!fn_init_ || !fn_dev_ || !fn_pow_ || !fn_tmp_) return false;
        if (fn_init_() != 0) return false;
        if (fn_dev_(static_cast<unsigned int>(gpu_index), &dev_) != 0 || !dev_) return false;
        ready_ = true;
        return true;
    }

    bool start() {
        if (!ready_ || worker_.joinable()) return false;
        stop_flag_.store(false, std::memory_order_release);
        samples_t_mw_.clear();
        peak_c_ = 0.0;
        t0_ = std::chrono::steady_clock::now();
        worker_ = std::thread([this]() {
            auto next_tick = t0_;
            while (!stop_flag_.load(std::memory_order_acquire)) {
                unsigned int mw = 0, tc = 0;
                const auto now = std::chrono::steady_clock::now();
                const double t_s = std::chrono::duration<double>(now - t0_).count();
                if (fn_pow_(dev_, &mw) == 0 && mw > 0) samples_t_mw_.emplace_back(t_s, mw);
                if (fn_tmp_(dev_, 0, &tc) == 0) peak_c_ = std::max(peak_c_, static_cast<double>(tc));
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
        out.duration_s = std::chrono::duration<double>(t1 - t0_).count();
        if (samples_t_mw_.empty() || out.duration_s <= 0.0) return out;
        out.sample_count = static_cast<uint32_t>(samples_t_mw_.size());
        out.effective_hz = static_cast<double>(out.sample_count) / out.duration_s;
        out.peak_temp_c = peak_c_;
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
        out.valid = (out.sample_count >= 10u);
        return out;
    }

    void shutdown() {
        if (worker_.joinable()) {
            stop_flag_.store(true, std::memory_order_release);
            worker_.join();
        }
        if (ready_ && fn_shut_) fn_shut_();
        if (handle_) { dlclose(handle_); handle_ = nullptr; }
        ready_ = false;
    }

private:
    void* handle_ = nullptr;
    void* dev_ = nullptr;
    int (*fn_init_)() = nullptr;
    int (*fn_shut_)() = nullptr;
    int (*fn_dev_)(unsigned int, void**) = nullptr;
    int (*fn_pow_)(void*, unsigned int*) = nullptr;
    int (*fn_tmp_)(void*, int, unsigned int*) = nullptr;
    bool ready_ = false;
    std::atomic<bool> stop_flag_{false};
    std::thread worker_;
    std::vector<std::pair<double, unsigned int>> samples_t_mw_;
    double peak_c_ = 0.0;
    std::chrono::steady_clock::time_point t0_{};
};

}  // namespace siliqwen2

#endif  // SILIQWEN2_ARENA_HPP
