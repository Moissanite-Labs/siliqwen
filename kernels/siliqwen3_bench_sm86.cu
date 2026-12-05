// SPDX-License-Identifier: Apache-2.0
// SiliQwen-3.0: Bare-Metal sm_86 Benchmark, Logit Parity, 64-bit SECDED(72,64),
// Pre-Commit DED Rollback, On-Device Murmur3-fmix32 IRIS, 0-bpw k_bias + H_8 x Had.16.3 KV,
// 32K B=16 & 128K B=1 Static Arena, & Matched 100 Hz NVML Telemetry.

#include "siliqwen3_kernels_sm86.cu"

#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <limits.h>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace siliqwen3 {

static bool g_v3_tables_inited = false;
static void init_v3_kv_constant_tables() {
    if (g_v3_tables_inited) return;
    uint32_t kd[28][4]{}, ks[28][4]{}, vd[28][4]{}, vs[28][4]{};
    for (uint64_t l = 0; l < 28ULL; ++l) {
        generate_kv_sign_masks_128_cpu(KV_D_SEED_BASE + l * 2ULL, kd[l]);
        generate_kv_sign_masks_128_cpu(KV_S_SEED_BASE + l * 2ULL, ks[l]);
        generate_kv_sign_masks_128_cpu(KV_D_SEED_BASE + l * 2ULL + 1ULL, vd[l]);
        generate_kv_sign_masks_128_cpu(KV_S_SEED_BASE + l * 2ULL + 1ULL, vs[l]);
    }
    cudaMemcpyToSymbol(c_kv_k_dmask, kd, sizeof(kd));
    cudaMemcpyToSymbol(c_kv_k_smask, ks, sizeof(ks));
    cudaMemcpyToSymbol(c_kv_v_dmask, vd, sizeof(vd));
    cudaMemcpyToSymbol(c_kv_v_smask, vs, sizeof(vs));

    float e4[256]{}, e5[256]{};
    for (uint32_t i = 0u; i < 256u; ++i) {
        e4[i] = e4m3fn_u8_to_f32_scalar(i);
        e5[i] = e5m2_u8_to_f32_scalar(i);
    }
    cudaMemcpyToSymbol(c_e4m3_lut, e4, sizeof(e4));
    cudaMemcpyToSymbol(c_e5m2_lut, e5, sizeof(e5));

    float e3k[64]{}, e3v[64]{};
    for (int i = 0; i < 64; ++i) {
        e3k[i] = e3m3_unsigned_val(i, V720_E3M3_K_BIAS);
        e3v[i] = e3m3_unsigned_val(i, V720_E3M3_V_BIAS);
    }
    cudaMemcpyToSymbol(c_e3m3_k_lut, e3k, sizeof(e3k));
    cudaMemcpyToSymbol(c_e3m3_v_lut, e3v, sizeof(e3v));

    const std::vector<V720Vec4> v720 = build_v720_codebook_cpu();
    float4 cb[720]{};
    for (size_t i = 0; i < 720; ++i) {
        cb[i] = make_float4(v720[i].x, v720[i].y, v720[i].z, v720[i].w);
    }
    cudaMemcpyToSymbol(c_v720_cb, cb, sizeof(cb));
    g_v3_tables_inited = true;
}

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,           \
                         cudaGetErrorString(err__));                                     \
            std::exit(2);                                                                \
        }                                                                                \
    } while (0)

static bool read_exact_fd(int fd, void* dst, size_t n_bytes) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < n_bytes) {
        ssize_t r = ::read(fd, p + got, n_bytes - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

static bool open_regular_nofollow_strict(const std::string& path, int& out_fd, struct stat& out_st, off_t min_bytes = 128) {
    out_fd = -1;
    if (path.empty()) return false;
    std::string abs_path = path;
    if (abs_path[0] != '/') {
        char cwd_buf[PATH_MAX]{};
        if (!::getcwd(cwd_buf, sizeof(cwd_buf))) return false;
        abs_path = std::string(cwd_buf) + "/" + abs_path;
    }
    // Walk every ancestor prefix with lstat to reject any symlink directory or leaf component.
    for (size_t pos = 1; pos <= abs_path.size(); ++pos) {
        if (pos == abs_path.size() || abs_path[pos] == '/') {
            const std::string prefix = abs_path.substr(0, pos);
            if (!prefix.empty() && prefix != "/") {
                struct stat lst{};
                if (::lstat(prefix.c_str(), &lst) != 0) {
                    std::fprintf(stderr, "FAIL: lstat failed on %s\n", prefix.c_str());
                    return false;
                }
                if (S_ISLNK(lst.st_mode)) {
                    std::fprintf(stderr, "FAIL: symlink ancestor/target refused: %s\n", prefix.c_str());
                    return false;
                }
            }
        }
    }
    int o_flags = O_RDONLY | O_NOFOLLOW | O_NONBLOCK;
#ifdef O_CLOEXEC
    o_flags |= O_CLOEXEC;
#endif
    int fd = ::open(path.c_str(), o_flags);
    if (fd < 0) {
        std::fprintf(stderr, "Failed to open .slqw (O_NOFOLLOW): %s\n", path.c_str());
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < min_bytes) {
        std::fprintf(stderr, "File is not a valid regular file: %s\n", path.c_str());
        ::close(fd);
        return false;
    }
    out_fd = fd;
    out_st = st;
    return true;
}

static bool verify_post_read_stat(int fd, const struct stat& pre_st) {
    struct stat post_st{};
    if (::fstat(fd, &post_st) != 0 || !S_ISREG(post_st.st_mode)) return false;
    return post_st.st_size == pre_st.st_size && post_st.st_ino == pre_st.st_ino && post_st.st_dev == pre_st.st_dev;
}

static bool expected_linear_shape(uint32_t kind, uint32_t& out_f, uint32_t& in_f) {
    switch (kind) {
        case LIN_Q: out_f = QWEN2_Q_DIM; in_f = QWEN2_HIDDEN_SIZE; return true;
        case LIN_K: out_f = QWEN2_KV_DIM; in_f = QWEN2_HIDDEN_SIZE; return true;
        case LIN_V: out_f = QWEN2_KV_DIM; in_f = QWEN2_HIDDEN_SIZE; return true;
        case LIN_O: out_f = QWEN2_HIDDEN_SIZE; in_f = QWEN2_Q_DIM; return true;
        case LIN_GATE: out_f = QWEN2_INTERM_SIZE; in_f = QWEN2_HIDDEN_SIZE; return true;
        case LIN_UP: out_f = QWEN2_INTERM_SIZE; in_f = QWEN2_HIDDEN_SIZE; return true;
        case LIN_DOWN: out_f = QWEN2_HIDDEN_SIZE; in_f = QWEN2_INTERM_SIZE; return true;
        case LIN_LM_HEAD_G32: out_f = QWEN2_VOCAB_SIZE; in_f = QWEN2_HIDDEN_SIZE; return true;
        default: return false;
    }
}

static bool validate_slqw_header_and_sizes(const SlqwRuntimeHeader& hdr, uint64_t file_size) {
    if (hdr.magic != SLQW_MAGIC || hdr.version != SLQW_VERSION_V2 ||
        hdr.num_layers != QWEN2_NUM_LAYERS || hdr.num_linears != QWEN2_TOTAL_LINEARS ||
        hdr.hidden_size != QWEN2_HIDDEN_SIZE || hdr.interm_size != QWEN2_INTERM_SIZE ||
        hdr.vocab_size != QWEN2_VOCAB_SIZE || hdr.num_attn_heads != QWEN2_NUM_ATTN_HEADS ||
        hdr.num_kv_heads != QWEN2_NUM_KV_HEADS || hdr.head_dim != QWEN2_HEAD_DIM ||
        hdr.total_norm_bias_f32 != QWEN2_NORM_BIAS_F32_COUNT || hdr.rot_mode > 1u ||
        hdr.flags != 1u) {
        std::fprintf(stderr, "Invalid .slqw header magic/version/dims/flags\n");
        return false;
    }
    if (!std::isfinite(hdr.rms_norm_eps) || std::fabs(hdr.rms_norm_eps - QWEN2_RMS_NORM_EPS) > 1.0e-12f ||
        !std::isfinite(hdr.rope_theta) || std::fabs(hdr.rope_theta - QWEN2_ROPE_THETA) > 1.0e-3f) {
        std::fprintf(stderr, "Invalid .slqw header rms_norm_eps/rope_theta\n");
        return false;
    }
    const uint32_t calc_hcrc = compute_slqw_header_crc32(hdr);
    if (calc_hcrc != hdr.iris_golden_crc32) {
        std::fprintf(stderr, "FAIL: .slqw header CRC-32 mismatch calc=0x%08x hdr=0x%08x\n", calc_hcrc, hdr.iris_golden_crc32);
        return false;
    }
    // Overflow-safe exact section-byte accounting using checked uint64 arithmetic.
    constexpr uint64_t kMaxSlqwBytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    if (hdr.total_u4_groups > (1ULL << 29) || hdr.total_mxfp8_groups > (1ULL << 28)) {
        std::fprintf(stderr, "FAIL: .slqw group count cap exceeded\n");
        return false;
    }
    uint64_t meta_bytes = 0ULL, u1_bytes = 0ULL, mx_bytes = 0ULL, expected_payload = 0ULL, total_file_expected = 0ULL;
    meta_bytes = uint64_t(hdr.num_linears) * sizeof(SlqwRuntimeLinearDesc)
               + uint64_t(hdr.num_layers) * sizeof(SlqwRuntimeLayerDesc)
               + uint64_t(QWEN2_HEAD_DIM / 2u) * sizeof(float)
               + uint64_t(hdr.total_norm_bias_f32) * sizeof(float);
    if (__builtin_mul_overflow(hdr.total_u4_groups, 18ULL, &u1_bytes) ||
        __builtin_mul_overflow(hdr.total_mxfp8_groups, 33ULL, &mx_bytes) ||
        __builtin_add_overflow(meta_bytes, u1_bytes, &expected_payload) ||
        __builtin_add_overflow(expected_payload, mx_bytes, &expected_payload) ||
        __builtin_add_overflow(128ULL, expected_payload, &total_file_expected)) {
        std::fprintf(stderr, "FAIL: .slqw size arithmetic overflow\n");
        return false;
    }
    if (total_file_expected > kMaxSlqwBytes || hdr.total_payload_bytes != expected_payload || file_size != total_file_expected) {
        std::fprintf(stderr, "FAIL: .slqw size mismatch file=%llu payload=%llu expected_payload=%llu\n",
                     static_cast<unsigned long long>(file_size),
                     static_cast<unsigned long long>(hdr.total_payload_bytes),
                     static_cast<unsigned long long>(expected_payload));
        return false;
    }
    return true;
}

static bool validate_slqw_metadata_descriptors(
    const SlqwRuntimeHeader& hdr,
    const std::vector<SlqwRuntimeLinearDesc>& linears,
    const std::vector<SlqwRuntimeLayerDesc>& layers,
    const std::vector<float>& inv_freq
) {
    if (linears.size() != QWEN2_TOTAL_LINEARS || layers.size() != QWEN2_NUM_LAYERS || inv_freq.size() != (QWEN2_HEAD_DIM / 2u)) {
        return false;
    }
    for (uint32_t i = 0u; i < (QWEN2_HEAD_DIM / 2u); ++i) {
        const float exp_f = 1.0f / std::pow(hdr.rope_theta, float(2u * i) / float(QWEN2_HEAD_DIM));
        if (!std::isfinite(inv_freq[i]) || std::fabs(inv_freq[i] - exp_f) > 1.0e-5f * std::max(1.0f, exp_f)) {
            std::fprintf(stderr, "FAIL: inv_freq[%u]=%.8g != expected %.8g\n", i, inv_freq[i], exp_f);
            return false;
        }
    }
    uint64_t accounted_u4 = 0ULL;
    uint64_t accounted_mx = 0ULL;
    for (size_t i = 0; i < linears.size(); ++i) {
        const auto& ld = linears[i];
        uint32_t exp_out = 0u, exp_in = 0u;
        if (!expected_linear_shape(ld.kind, exp_out, exp_in) ||
            ld.out_features != exp_out || ld.in_features != exp_in || (ld.in_features % 32u) != 0u) {
            std::fprintf(stderr, "Invalid linear kind/shape at %zu (kind=%u out=%u in=%u)\n",
                         i, ld.kind, ld.out_features, ld.in_features);
            return false;
        }
        const uint64_t n_grp = (uint64_t(ld.out_features) * uint64_t(ld.in_features)) / 32ULL;
        if (ld.quant_fmt == SLQW_FMT_U1_G32) {
            if (!range_fits_u64(ld.group_offset, n_grp, hdr.total_u4_groups)) {
                std::fprintf(stderr, "Linear %zu U1 group_offset out of bounds\n", i);
                return false;
            }
            if (__builtin_add_overflow(accounted_u4, n_grp, &accounted_u4)) return false;
        } else if (ld.quant_fmt == SLQW_FMT_MXFP8_G32) {
            if (!range_fits_u64(ld.group_offset, n_grp, hdr.total_mxfp8_groups)) {
                std::fprintf(stderr, "Linear %zu MXFP8 group_offset out of bounds\n", i);
                return false;
            }
            if (__builtin_add_overflow(accounted_mx, n_grp, &accounted_mx)) return false;
        } else {
            std::fprintf(stderr, "Unknown linear quant_fmt at %zu\n", i);
            return false;
        }
    }
    if (accounted_u4 != hdr.total_u4_groups || accounted_mx != hdr.total_mxfp8_groups) {
        std::fprintf(stderr, "FAIL: group accounting mismatch u4=%llu/%llu mx=%llu/%llu\n",
                     static_cast<unsigned long long>(accounted_u4), static_cast<unsigned long long>(hdr.total_u4_groups),
                     static_cast<unsigned long long>(accounted_mx), static_cast<unsigned long long>(hdr.total_mxfp8_groups));
        return false;
    }
    const auto& lm = linears[QWEN2_LAYER_LINEARS];
    if (lm.kind != LIN_LM_HEAD_G32 || lm.quant_fmt != SLQW_FMT_U1_G32 ||
        lm.out_features != QWEN2_VOCAB_SIZE || lm.in_features != QWEN2_HIDDEN_SIZE) {
        std::fprintf(stderr, "Invalid tied lm_head_g32 descriptor\n");
        return false;
    }
    std::vector<uint8_t> seen_lin(QWEN2_LAYER_LINEARS, 0u);
    for (size_t l = 0; l < layers.size(); ++l) {
        const auto& ly = layers[l];
        const uint32_t exp_mxfp8 = (l == 0u || l == (QWEN2_NUM_LAYERS - 1u)) ? 1u : 0u;
        if (ly.layer_idx != l || ly.is_mxfp8 != exp_mxfp8) {
            std::fprintf(stderr, "Layer %zu metadata mismatch idx=%u is_mxfp8=%u\n", l, ly.layer_idx, ly.is_mxfp8);
            return false;
        }
        const uint32_t exp_fmt = (ly.is_mxfp8 != 0u) ? SLQW_FMT_MXFP8_G32 : SLQW_FMT_U1_G32;
        const uint32_t l_idxs[7] = {ly.lin_q, ly.lin_k, ly.lin_v, ly.lin_o, ly.lin_gate, ly.lin_up, ly.lin_down};
        const uint32_t l_kinds[7] = {LIN_Q, LIN_K, LIN_V, LIN_O, LIN_GATE, LIN_UP, LIN_DOWN};
        for (int k = 0; k < 7; ++k) {
            const uint32_t li = l_idxs[k];
            if (li >= QWEN2_LAYER_LINEARS || seen_lin[li] != 0u) {
                std::fprintf(stderr, "Layer %zu invalid/duplicate linear index %u\n", l, li);
                return false;
            }
            seen_lin[li] = 1u;
            const auto& ld = linears[li];
            if (ld.layer_idx != l || ld.kind != l_kinds[k] || ld.quant_fmt != exp_fmt) {
                std::fprintf(stderr, "Layer %zu linear %u fmt/kind/layer mismatch\n", l, li);
                return false;
            }
        }
        if (!range_fits_u64(ly.off_in_nw, QWEN2_HIDDEN_SIZE, hdr.total_norm_bias_f32) ||
            !range_fits_u64(ly.off_pa_nw, QWEN2_HIDDEN_SIZE, hdr.total_norm_bias_f32) ||
            !range_fits_u64(ly.off_bq, QWEN2_Q_DIM, hdr.total_norm_bias_f32) ||
            !range_fits_u64(ly.off_bk, QWEN2_KV_DIM, hdr.total_norm_bias_f32) ||
            !range_fits_u64(ly.off_bv, QWEN2_KV_DIM, hdr.total_norm_bias_f32)) {
            std::fprintf(stderr, "Layer %zu norm/bias offset out of bounds\n", l);
            return false;
        }
    }
    return true;
}

static int run_cpu_selftest() {
    return run_arena_cpu_selftest();
}

struct GpuSelftestStats {
    int sec_b1 = 0;
    int sec_b16 = 0;
    int ecc_sec = 0;
    int ded_b1 = 0;
    int iris_trap = 0;
    int iris_full_trap = 0;
    int mxfp8_data_sec = 0;
    int mxfp8_scale_sec = 0;
    int bos_trap = 0;
    int pos_oob_trap = 0;
    int kv_3b3b_rt = 0;
    int kv_3b2b_rt = 0;
    int kv_v720_rt = 0;
    int kv_oob_trap = 0;
    double rw_effective_gbps = 0.0;
    double copy_gbps = 0.0;
};

static int run_gpu_selftest(GpuSelftestStats& stats) {
    init_v3_kv_constant_tables();
    // 1. Sloane Had.16.3 GPU parity
    std::vector<float> hw_in(32), hwr_cpu(32), hwc_cpu(32);
    for (int i = 0; i < 32; ++i) hw_in[i] = 0.23f * float(i - 15) + 0.07f * std::sin(float(i));
    had16_3_row_mul_cpu(hw_in.data(), hwr_cpu.data());
    had16_3_row_mul_cpu(hw_in.data() + 16, hwr_cpu.data() + 16);
    had16_3_col_mul_cpu(hw_in.data(), hwc_cpu.data());
    had16_3_col_mul_cpu(hw_in.data() + 16, hwc_cpu.data() + 16);
    float *dw = nullptr, *dor = nullptr, *doc = nullptr;
    CUDA_CHECK(cudaMalloc(&dw, 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dor, 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&doc, 32 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dw, hw_in.data(), 32 * sizeof(float), cudaMemcpyHostToDevice));
    had163_probe_sm86<<<1, 32>>>(dw, dor, doc);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> gor(32), goc(32);
    CUDA_CHECK(cudaMemcpy(gor.data(), dor, 32 * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(goc.data(), doc, 32 * sizeof(float), cudaMemcpyDeviceToHost));
    double had_gpu_err = 0.0;
    for (int i = 0; i < 32; ++i) {
        had_gpu_err = std::max(had_gpu_err, std::fabs(double(gor[i]) - double(hwr_cpu[i])));
        had_gpu_err = std::max(had_gpu_err, std::fabs(double(goc[i]) - double(hwc_cpu[i])));
    }
    CUDA_CHECK(cudaFree(dw)); CUDA_CHECK(cudaFree(dor)); CUDA_CHECK(cudaFree(doc));

    // 2. U-1 B=1 dp4a22 + B=16 HMMA SECDED(72,64) across all (bt, b0) tiles + ECC-bit SEC + DED + zero-logits + IRIS fmix32
    constexpr int M = 128, K = 128, B16 = 16, N_GRP = K / 32;
    std::vector<int4> hx_hm(N_GRP * 4);
    std::vector<int2> hx_lo(N_GRP * 4);
    std::vector<float> hx_sc(N_GRP, 1.0f / 2064384.0f);
    std::vector<int32_t> hx_sq(N_GRP, 0);
    std::vector<float> hx_b16_f32(B16 * K);
    std::vector<__half> hx_hi_T(K * 16), hx_lo_T(K * 16);
    for (int g = 0; g < N_GRP; ++g) {
        int8_t b_hm[4][4]{};
        for (int j = 0; j < 4; ++j) {
            for (int k = 0; k < 4; ++k) b_hm[j][k] = int8_t(((g + j + k) & 3) + 1);
            int32_t p0 = 0;
            std::memcpy(&p0, b_hm[j], 4);
            hx_hm[g * 4 + j] = make_int4(p0, 0, 0, 0);
            hx_lo[g * 4 + j] = make_int2(0, 0);
        }
    }
    for (int k = 0; k < K; ++k) {
        for (int b = 0; b < B16; ++b) {
            const float xv = 0.05f * std::sin(float(b * 37 + k * 11));
            hx_b16_f32[b * K + k] = xv;
            const __half h0 = __float2half(xv);
            const __half h1 = __float2half(xv - __half2float(h0));
            hx_hi_T[k * 16 + b] = h0;
            hx_lo_T[k * 16 + b] = h1;
        }
    }
    std::vector<uint4> hw_u4(size_t(M) * N_GRP);
    std::vector<uint32_t> hw_sc(size_t(M) * N_GRP);
    for (size_t i = 0; i < hw_u4.size(); ++i) {
        hw_u4[i] = make_uint4(0x98A7B6C5u ^ uint32_t(i), 0x897A6B5Cu, 0x9A8B7C6Du, 0x8C9DAEB0u);
        const uint64_t c0 = uint64_t(hw_u4[i].x) | (uint64_t(hw_u4[i].y) << 32);
        const uint64_t c1 = uint64_t(hw_u4[i].z) | (uint64_t(hw_u4[i].w) << 32);
        hw_sc[i] = 0x3C00u | (uint32_t(secded72_encode_cpu(c0)) << 16) | (uint32_t(secded72_encode_cpu(c1)) << 24);
    }

    int4* dx_hm = nullptr; int2* dx_lo = nullptr; float* dx_sc = nullptr; int32_t* dx_sq = nullptr;
    __half *dx_hi = nullptr, *dx_loT = nullptr;
    uint4* dw_u4 = nullptr; uint32_t* dw_sc = nullptr;
    float *dy1 = nullptr, *dy16 = nullptr, *dhid = nullptr;
    IrisSegDesc* d_segs = nullptr;
    HoloSphereRazorCanary64* d_can = nullptr;
    CUDA_CHECK(cudaMalloc(&dx_hm, hx_hm.size() * sizeof(int4)));
    CUDA_CHECK(cudaMalloc(&dx_lo, hx_lo.size() * sizeof(int2)));
    CUDA_CHECK(cudaMalloc(&dx_sc, hx_sc.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dx_sq, hx_sq.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dx_hi, hx_hi_T.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dx_loT, hx_lo_T.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dw_u4, hw_u4.size() * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&dw_sc, hw_sc.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&dy1, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dy16, B16 * M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dhid, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_segs, sizeof(IrisSegDesc)));
    CUDA_CHECK(cudaMalloc(&d_can, sizeof(HoloSphereRazorCanary64)));

    CUDA_CHECK(cudaMemcpy(dx_hm, hx_hm.data(), hx_hm.size() * sizeof(int4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dx_lo, hx_lo.data(), hx_lo.size() * sizeof(int2), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dx_sc, hx_sc.data(), hx_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dx_sq, hx_sq.data(), hx_sq.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dx_hi, hx_hi_T.data(), hx_hi_T.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dx_loT, hx_lo_T.data(), hx_lo_T.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dw_u4, hw_u4.data(), hw_u4.size() * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dw_sc, hw_sc.data(), hw_sc.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    std::vector<float> hhid_vec(M, 0.125f);
    CUDA_CHECK(cudaMemcpy(dhid, hhid_vec.data(), M * sizeof(float), cudaMemcpyHostToDevice));
    IrisSegDesc hseg{reinterpret_cast<const uint32_t*>(dw_u4), uint32_t(hw_u4.size() * 4), 0u};
    CUDA_CHECK(cudaMemcpy(d_segs, &hseg, sizeof(IrisSegDesc), cudaMemcpyHostToDevice));

    // Host reference Murmur3-fmix32 digest over weights only (excluding mutable d_hid, step_ctr, and sec_cnt!)
    uint32_t h_isum = 0u, h_ixor = 0u;
    const uint32_t* w32_ptr = reinterpret_cast<const uint32_t*>(hw_u4.data());
    for (uint32_t i = 0; i < hseg.n_words; ++i) iris_accum_word(i, w32_ptr[i], h_isum, h_ixor);
    iris_accum_word(0x80000001u, 0u, h_isum, h_ixor);
    const uint32_t exp_fmix32 = iris_finalize_fmix32(h_isum, h_ixor);

    CUDA_CHECK(cudaMemset(d_can, 0, sizeof(HoloSphereRazorCanary64)));
    gemv_b1_dp4a22_sm86<8, 1><<<M / 16, 128>>>(dx_hm, dx_lo, dx_sc, dx_sq, dw_u4, dw_sc, dy1, d_can, M, K);
    gemm_b16_hmma_64x16_k64_sk_sm86<1><<<M / 64, 128>>>(dx_hi, dx_loT, dw_u4, dw_sc, dy16, d_can, B16, M, K);
    iris_canary_finalize_fmix32_sm86<<<1, 256>>>(d_segs, 1, dhid, 1, M, exp_fmix32, 1, d_can);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> hy1_clean(M), hy16_clean(B16 * M);
    HoloSphereRazorCanary64 hcan{};
    CUDA_CHECK(cudaMemcpy(hy1_clean.data(), dy1, M * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hy16_clean.data(), dy16, B16 * M * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&hcan, d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
    if (hcan.iris_runtime_digest_u32 != exp_fmix32 || hcan.step_ctr != 1u ||
        evaluate_canary_watchdog(hcan, exp_fmix32, true) != WatchdogAction::CONTINUE) {
        std::fprintf(stderr, "FAIL: clean IRIS fmix32 mismatch gpu=0x%08x exp=0x%08x step=%u\n",
                     hcan.iris_runtime_digest_u32, exp_fmix32, hcan.step_ctr);
        return 1;
    }

    // B=1 3/3 non-LSB SEC
    int sec_b1 = 0, sec_b16 = 0, ecc_sec = 0, ded_b1 = 0, iris_trap = 0, iris_full_trap = 0;
    const int sec_bits[3] = {5, 21, 55};
    for (int t = 0; t < 3; ++t) {
        auto wb = hw_u4;
        if (sec_bits[t] < 32) wb[t * N_GRP].x ^= (1u << sec_bits[t]);
        else wb[t * N_GRP].y ^= (1u << (sec_bits[t] - 32));
        CUDA_CHECK(cudaMemcpy(dw_u4, wb.data(), wb.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_can, 0, sizeof(HoloSphereRazorCanary64)));
        gemv_b1_dp4a22_sm86<8, 1><<<M / 16, 128>>>(dx_hm, dx_lo, dx_sc, dx_sq, dw_u4, dw_sc, dy1, d_can, M, K);
        iris_canary_finalize_fmix32_sm86<<<1, 256>>>(nullptr, 0, dhid, 1, M, 0u, 0, d_can);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hy(M);
        CUDA_CHECK(cudaMemcpy(hy.data(), dy1, M * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&hcan, d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
        float md = 0.0f;
        for (int i = 0; i < M; ++i) md = std::max(md, std::fabs(hy[i] - hy1_clean[i]));
        if (hcan.sec_cnt >= 1u && hcan.ded_cnt == 0u && hcan.poisoned == 0u && md == 0.0f) ++sec_b1;
    }

    // B=16 4/4 all-tiles (bt, b0) SEC across row blocks & g0 tiles
    const std::pair<int, int> b16_tiles[4] = {{0, 0}, {16, 1}, {64, 2}, {96, 3}};
    for (int t = 0; t < 4; ++t) {
        auto wb = hw_u4;
        const size_t idx = size_t(b16_tiles[t].first) * N_GRP + size_t(b16_tiles[t].second);
        wb[idx].z ^= (1u << 17);
        CUDA_CHECK(cudaMemcpy(dw_u4, wb.data(), wb.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_can, 0, sizeof(HoloSphereRazorCanary64)));
        gemm_b16_hmma_64x16_k64_sk_sm86<1><<<M / 64, 128>>>(dx_hi, dx_loT, dw_u4, dw_sc, dy16, d_can, B16, M, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hy(B16 * M);
        CUDA_CHECK(cudaMemcpy(hy.data(), dy16, B16 * M * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&hcan, d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
        double md = 0.0;
        for (size_t i = 0; i < hy.size(); ++i) md = std::max(md, std::fabs(double(hy[i]) - double(hy16_clean[i])));
        if (hcan.sec_cnt >= 1u && hcan.ded_cnt == 0u && hcan.poisoned == 0u && md == 0.0) ++sec_b16;
    }

    // 1/1 ECC-bit SEC (also proves sec_cnt is excluded from IRIS digest!)
    {
        auto scb = hw_sc;
        scb[0] ^= (1u << 19);
        CUDA_CHECK(cudaMemcpy(dw_u4, hw_u4.data(), hw_u4.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dw_sc, scb.data(), scb.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_can, 0, sizeof(HoloSphereRazorCanary64)));
        gemv_b1_dp4a22_sm86<8, 1><<<M / 16, 128>>>(dx_hm, dx_lo, dx_sc, dx_sq, dw_u4, dw_sc, dy1, d_can, M, K);
        iris_canary_finalize_fmix32_sm86<<<1, 256>>>(d_segs, 1, dhid, 1, M, exp_fmix32, 1, d_can);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&hcan, d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
        if (hcan.sec_cnt >= 1u && hcan.ded_cnt == 0u && hcan.poisoned == 0u &&
            hcan.iris_runtime_digest_u32 == exp_fmix32 &&
            evaluate_canary_watchdog(hcan, exp_fmix32, true) == WatchdogAction::CONTINUE) ++ecc_sec;
    }

    // 3/3 DED + pre-commit zero-logits trap
    CUDA_CHECK(cudaMemcpy(dw_sc, hw_sc.data(), hw_sc.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    for (int t = 0; t < 3; ++t) {
        auto wb = hw_u4;
        wb[t * N_GRP].x ^= 0x00100004u;
        CUDA_CHECK(cudaMemcpy(dw_u4, wb.data(), wb.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_can, 0, sizeof(HoloSphereRazorCanary64)));
        gemv_b1_dp4a22_sm86<8, 1><<<M / 16, 128>>>(dx_hm, dx_lo, dx_sc, dx_sq, dw_u4, dw_sc, dy1, d_can, M, K);
        iris_canary_finalize_fmix32_sm86<<<1, 256>>>(d_segs, 1, dhid, 1, M, exp_fmix32, 1, d_can);
        zero_logits_on_poison_sm86<<<1, 256>>>(dy1, d_can, M);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hy(M, -1.0f);
        CUDA_CHECK(cudaMemcpy(hy.data(), dy1, M * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&hcan, d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
        float mz = 0.0f;
        for (float v : hy) mz = std::max(mz, std::fabs(v));
        if (hcan.ded_cnt >= 1u && hcan.poisoned == 1u && mz == 0.0f &&
            evaluate_canary_watchdog(hcan, exp_fmix32, true) == WatchdogAction::SAFE_HALT_DED_ROLLBACK) ++ded_b1;
    }

    // 1/1 On-Device Murmur3-fmix32 IRIS mismatch trap (corrupt weight word without ECC change -> caught by on-device IRIS!)
    {
        auto wb = hw_u4;
        wb[0].w ^= 0xFFFFFFFFu;
        CUDA_CHECK(cudaMemcpy(dw_u4, wb.data(), wb.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_can, 0, sizeof(HoloSphereRazorCanary64)));
        iris_canary_finalize_fmix32_sm86<<<1, 256>>>(d_segs, 1, dhid, 1, M, exp_fmix32, 1, d_can);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&hcan, d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
        if (hcan.iris_runtime_digest_u32 != exp_fmix32 && hcan.iris_mismatch_count_u32 == 1u &&
            hcan.poisoned == 1u &&
            evaluate_canary_watchdog(hcan, exp_fmix32, true) == WatchdogAction::SAFE_HALT_DED_ROLLBACK) ++iris_trap;

        // Multi-CTA full-accum kernel catches the same corruption cleanly!
        CUDA_CHECK(cudaMemset(d_can, 0, sizeof(HoloSphereRazorCanary64)));
        iris_full_reset_sm86<<<1, 1>>>(d_can);
        iris_full_accum_sm86<<<8, 256>>>(d_segs, 1, d_can);
        iris_full_finalize_sm86<<<1, 128>>>(exp_fmix32, 1, d_can);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&hcan, d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
        if (hcan.iris_runtime_digest_u32 != exp_fmix32 && hcan.iris_mismatch_count_u32 == 1u && hcan.poisoned == 1u) {
            ++iris_full_trap;
        }
    }

    // 3. MXFP8 GPU SECDED (data + ue8m0 scale syndrome) + BOS + pos<0 / pos>=T_cap bounds traps
    int mxfp8_ok = 0, mxfp8_scale_ok = 0, bos_trap = 0, pos_oob_trap = 0;
    {
        std::vector<float> hx_mx(K, 0.25f);
        for (int k = 0; k < K; ++k) hx_mx[k] = 0.1f * std::cos(float(k * 7));
        std::vector<uint4> w_mx(size_t(M) * N_GRP * 2);
        std::vector<uint2> s_mx(size_t(M) * N_GRP);
        for (size_t i = 0; i < size_t(M) * N_GRP; ++i) {
            // 0x38 = 1.0 in e4m3fn (s=0, e=7, m=0); 0xB8 = -1.0
            const uint32_t pat = (i & 1) ? 0x38B83838u : 0x3838B838u;
            w_mx[i * 2 + 0] = make_uint4(pat, pat, pat, pat);
            w_mx[i * 2 + 1] = make_uint4(pat, pat, pat, pat);
            const uint32_t u_sc = 127u; // scale = 1.0
            const uint8_t e0 = secded72_encode_cpu(uint64_t(w_mx[i * 2 + 0].x) | (uint64_t(w_mx[i * 2 + 0].y) << 32));
            const uint8_t e1 = secded72_encode_cpu(uint64_t(w_mx[i * 2 + 0].z) | (uint64_t(w_mx[i * 2 + 0].w) << 32));
            const uint8_t e2 = secded72_encode_cpu(uint64_t(w_mx[i * 2 + 1].x) | (uint64_t(w_mx[i * 2 + 1].y) << 32));
            const uint8_t e3 = secded72_encode_cpu(uint64_t(w_mx[i * 2 + 1].z) | (uint64_t(w_mx[i * 2 + 1].w) << 32));
            const uint8_t e4 = secded72_encode_cpu(uint64_t(u_sc));
            s_mx[i] = make_uint2(uint32_t(e0) | (uint32_t(e1) << 8) | (uint32_t(e2) << 16) | (uint32_t(e3) << 24),
                                 u_sc | (uint32_t(e4) << 8));
        }
        float* dx_f = nullptr; uint4* dw_m = nullptr; uint2* ds_m = nullptr;
        CUDA_CHECK(cudaMalloc(&dx_f, K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dw_m, w_mx.size() * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&ds_m, s_mx.size() * sizeof(uint2)));
        CUDA_CHECK(cudaMemcpy(dx_f, hx_mx.data(), K * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dw_m, w_mx.data(), w_mx.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ds_m, s_mx.data(), s_mx.size() * sizeof(uint2), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_can, 0, sizeof(HoloSphereRazorCanary64)));
        gemv_b1_mxfp8_sk_sm86<8, 1><<<M / 16, 128>>>(dx_f, dw_m, ds_m, dy1, d_can, M, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hy_clean_mx(M);
        CUDA_CHECK(cudaMemcpy(hy_clean_mx.data(), dy1, M * sizeof(float), cudaMemcpyDeviceToHost));
        // Inject 1-bit flip in MXFP8 data word and verify healing!
        w_mx[0].x ^= (1u << 11);
        CUDA_CHECK(cudaMemcpy(dw_m, w_mx.data(), sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_can, 0, sizeof(HoloSphereRazorCanary64)));
        gemv_b1_mxfp8_sk_sm86<8, 1><<<M / 16, 128>>>(dx_f, dw_m, ds_m, dy1, d_can, M, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hy_sec_mx(M);
        CUDA_CHECK(cudaMemcpy(hy_sec_mx.data(), dy1, M * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&hcan, d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
        float mx_d = 0.0f;
        for (int i = 0; i < M; ++i) mx_d = std::max(mx_d, std::fabs(hy_sec_mx[i] - hy_clean_mx[i]));
        if (hcan.sec_cnt == 1u && hcan.ded_cnt == 0u && mx_d == 0.0f) mxfp8_ok = 1;

        // Also inject 1-bit flip in MXFP8 ue8m0 scale byte and verify healing + scale syndrome tracking!
        w_mx[0].x ^= (1u << 11);  // restore data
        s_mx[0].y ^= (1u << 2);   // flip bit in u_sc
        CUDA_CHECK(cudaMemcpy(dw_m, w_mx.data(), sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ds_m, s_mx.data(), sizeof(uint2), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_can, 0, sizeof(HoloSphereRazorCanary64)));
        gemv_b1_mxfp8_sk_sm86<8, 1><<<M / 16, 128>>>(dx_f, dw_m, ds_m, dy1, d_can, M, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hy_sc_sec_mx(M);
        CUDA_CHECK(cudaMemcpy(hy_sc_sec_mx.data(), dy1, M * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&hcan, d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
        float mx_sd = 0.0f;
        for (int i = 0; i < M; ++i) mx_sd = std::max(mx_sd, std::fabs(hy_sc_sec_mx[i] - hy_clean_mx[i]));
        if (hcan.sec_cnt == 1u && hcan.ded_cnt == 0u && mx_sd == 0.0f && hcan.last_mxfp8_scale_syndrome_u32 != 0u) {
            mxfp8_scale_ok = 1;
        }
        CUDA_CHECK(cudaFree(dx_f)); CUDA_CHECK(cudaFree(dw_m)); CUDA_CHECK(cudaFree(ds_m));

        // BOS / OOB check on row b=15 (b > 0) + pos < 0 + pos >= T_cap bounds traps!
        std::vector<int32_t> bad_toks(16, int32_t(QWEN2_BOS_TOKEN_ID)), bad_pos(16, 0);
        bad_toks[15] = 42; // wrong BOS on last batch row!
        int32_t *dt = nullptr, *dp = nullptr;
        CUDA_CHECK(cudaMalloc(&dt, 16 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dp, 16 * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(dt, bad_toks.data(), 16 * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dp, bad_pos.data(), 16 * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_can, 0, sizeof(HoloSphereRazorCanary64)));
        validate_tokens_bos_sm86<<<1, 128>>>(dt, dp, d_can, 16, int(QWEN2_VOCAB_SIZE), int(QWEN2_BOS_TOKEN_ID), 128);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&hcan, d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
        if (hcan.bos_violations == 1u && evaluate_canary_watchdog(hcan, 0u, false) == WatchdogAction::SAFE_HALT_BOS_CONTRACT) {
            bos_trap = 1;
        }

        // pos = -1 and pos = T_cap bounds checks
        bad_toks[15] = int32_t(QWEN2_BOS_TOKEN_ID);
        bad_pos[3] = -1;
        bad_pos[11] = 128;
        CUDA_CHECK(cudaMemcpy(dt, bad_toks.data(), 16 * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dp, bad_pos.data(), 16 * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_can, 0, sizeof(HoloSphereRazorCanary64)));
        validate_tokens_bos_sm86<<<1, 128>>>(dt, dp, d_can, 16, int(QWEN2_VOCAB_SIZE), int(QWEN2_BOS_TOKEN_ID), 128);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&hcan, d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
        if (hcan.bos_violations == 2u && evaluate_canary_watchdog(hcan, 0u, false) == WatchdogAction::SAFE_HALT_BOS_CONTRACT) {
            pos_oob_trap = 1;
        }
        CUDA_CHECK(cudaFree(dt)); CUDA_CHECK(cudaFree(dp));
    }

    CUDA_CHECK(cudaFree(dx_hm)); CUDA_CHECK(cudaFree(dx_lo)); CUDA_CHECK(cudaFree(dx_sc)); CUDA_CHECK(cudaFree(dx_sq));
    CUDA_CHECK(cudaFree(dx_hi)); CUDA_CHECK(cudaFree(dx_loT));
    CUDA_CHECK(cudaFree(dw_u4)); CUDA_CHECK(cudaFree(dw_sc));
    CUDA_CHECK(cudaFree(dy1)); CUDA_CHECK(cudaFree(dy16)); CUDA_CHECK(cudaFree(dhid));
    CUDA_CHECK(cudaFree(d_segs)); CUDA_CHECK(cudaFree(d_can));

    // 4. V3 0-bpw k_bias + H_8 x Had.16.3 (3b3b, 3b2b) + V720-64B GPU KV roundtrip & OOB trap
    int kv_3b3b_rt = 0, kv_3b2b_rt = 0, kv_v720_rt = 0, kv_oob_trap = 0;
    {
        constexpr int BKV = 1, NH = 12, NKVH = 2, HD = 128, TCAP = 8;
        std::vector<float> hq(NH * HD), hk(NKVH * HD), hv(NKVH * HD), hbq(NH * HD, 0.0f), hbk(NKVH * HD), hbv(NKVH * HD, 0.0f), hinv(64);
        for (int i = 0; i < 64; ++i) hinv[i] = 1.0f / std::pow(QWEN2_ROPE_THETA, float(2 * i) / float(HD));
        for (int i = 0; i < NH * HD; ++i) hq[i] = 0.25f * std::sin(0.11f * float(i + 1));
        for (int i = 0; i < NKVH * HD; ++i) {
            hk[i] = 0.30f * std::cos(0.07f * float(i + 1));
            hv[i] = 0.40f * std::sin(0.13f * float(i + 1));
            hbk[i] = (i < HD) ? 10.0f : -5.0f;  // large k_bias to prove 0-bpw k_bias preservation!
        }
        float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dbq = nullptr, *dbk = nullptr, *dbv = nullptr, *dinv = nullptr, *dout = nullptr;
        uint8_t *dkc = nullptr, *dvc = nullptr;
        int32_t *dpos = nullptr;
        HoloSphereRazorCanary64 *dcan_kv = nullptr;
        CUDA_CHECK(cudaMalloc(&dq, hq.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dk, hk.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dv, hv.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dbq, hbq.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dbk, hbk.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dbv, hbv.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dinv, hinv.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dout, hq.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dkc, TCAP * NKVH * 64));
        CUDA_CHECK(cudaMalloc(&dvc, TCAP * NKVH * 64));
        CUDA_CHECK(cudaMalloc(&dpos, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dcan_kv, sizeof(HoloSphereRazorCanary64)));

        CUDA_CHECK(cudaMemcpy(dk, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dv, hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dbq, hbq.data(), hbq.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dbk, hbk.data(), hbk.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dbv, hbv.data(), hbv.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dinv, hinv.data(), hinv.size() * sizeof(float), cudaMemcpyHostToDevice));

        // Multi-step (T=3, pos=0..2) KV roundtrip against exact float CPU reference (cosine + relative L2),
        // exercising RoPE(k), 0-bpw RoPE(b_k), softmax weighting over t=0..2, and V dequantization.
        constexpr int T_MULTI = 3;
        std::vector<std::vector<float>> hq_steps(T_MULTI, std::vector<float>(NH * HD));
        std::vector<std::vector<float>> hk_steps(T_MULTI, std::vector<float>(NKVH * HD));
        std::vector<std::vector<float>> hv_steps(T_MULTI, std::vector<float>(NKVH * HD));
        for (int t = 0; t < T_MULTI; ++t) {
            for (int i = 0; i < NH * HD; ++i) hq_steps[t][i] = 0.25f * std::sin(0.11f * float(i + 1) + 0.37f * float(t));
            for (int i = 0; i < NKVH * HD; ++i) {
                hk_steps[t][i] = 0.30f * std::cos(0.07f * float(i + 1) + 0.41f * float(t));
                hv_steps[t][i] = 0.40f * std::sin(0.13f * float(i + 1) - 0.29f * float(t));
            }
        }
        std::vector<float> ref_out(NH * HD, 0.0f);
        {
            const float attn_scale = 0.08838834764831845f;
            const int q_pos = T_MULTI - 1;
            for (int h = 0; h < NH; ++h) {
                const int kvh = h / (NH / NKVH);
                std::vector<float> q_rot(HD);
                for (int d = 0; d < 64; ++d) {
                    const float x0 = hq_steps[q_pos][h * HD + d] + hbq[h * HD + d];
                    const float x1 = hq_steps[q_pos][h * HD + d + 64] + hbq[h * HD + d + 64];
                    const float ang = float(q_pos) * hinv[d];
                    const float cs = std::cos(ang), sn = std::sin(ang);
                    q_rot[d]      = (x0 * cs - x1 * sn) * attn_scale;
                    q_rot[d + 64] = (x1 * cs + x0 * sn) * attn_scale;
                }
                double scores[T_MULTI];
                double max_s = -1e30;
                for (int t = 0; t < T_MULTI; ++t) {
                    double dot = 0.0;
                    for (int d = 0; d < 64; ++d) {
                        const float kx0 = hk_steps[t][kvh * HD + d] + hbk[kvh * HD + d];
                        const float kx1 = hk_steps[t][kvh * HD + d + 64] + hbk[kvh * HD + d + 64];
                        const float ang = float(t) * hinv[d];
                        const float cs = std::cos(ang), sn = std::sin(ang);
                        const float kr0 = kx0 * cs - kx1 * sn;
                        const float kr1 = kx1 * cs + kx0 * sn;
                        dot += double(q_rot[d]) * double(kr0) + double(q_rot[d + 64]) * double(kr1);
                    }
                    scores[t] = dot;
                    if (dot > max_s) max_s = dot;
                }
                double sum_w = 0.0;
                double w[T_MULTI];
                for (int t = 0; t < T_MULTI; ++t) {
                    w[t] = std::exp(scores[t] - max_s);
                    sum_w += w[t];
                }
                for (int d = 0; d < HD; ++d) {
                    double acc = 0.0;
                    for (int t = 0; t < T_MULTI; ++t) {
                        acc += (w[t] / sum_w) * double(hv_steps[t][kvh * HD + d] + hbv[kvh * HD + d]);
                    }
                    ref_out[h * HD + d] = float(acc);
                }
            }
        }

        auto check_kv_codec = [&](int codec, double max_cos_err, double max_rel_l2) -> int {
            CUDA_CHECK(cudaMemset(dkc, 0, TCAP * NKVH * 64));
            CUDA_CHECK(cudaMemset(dvc, 0, TCAP * NKVH * 64));
            CUDA_CHECK(cudaMemset(dcan_kv, 0, sizeof(HoloSphereRazorCanary64)));
            for (int t = 0; t < T_MULTI; ++t) {
                int32_t pt = t;
                CUDA_CHECK(cudaMemcpy(dq, hq_steps[t].data(), hq_steps[t].size() * sizeof(float), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dk, hk_steps[t].data(), hk_steps[t].size() * sizeof(float), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dv, hv_steps[t].data(), hv_steps[t].size() * sizeof(float), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dpos, &pt, sizeof(int32_t), cudaMemcpyHostToDevice));
                if (codec == 1) {
                    qkv_bias_rope_kv_write_v3_sm86<1><<<dim3(NH + 2 * NKVH, BKV), 128>>>(dq, dk, dv, dbq, dbv, dinv, dkc, dvc, dpos, dcan_kv, BKV, NH, NKVH, 0, TCAP);
                } else if (codec == 2) {
                    qkv_bias_rope_kv_write_v3_sm86<2><<<dim3(NH + 2 * NKVH, BKV), 128>>>(dq, dk, dv, dbq, dbv, dinv, dkc, dvc, dpos, dcan_kv, BKV, NH, NKVH, 0, TCAP);
                } else {
                    qkv_bias_rope_kv_write_v3_sm86<3><<<dim3(NH + 2 * NKVH, BKV), 128>>>(dq, dk, dv, dbq, dbv, dinv, dkc, dvc, dpos, dcan_kv, BKV, NH, NKVH, 0, TCAP);
                }
            }
            if (codec == 1) {
                attention_kv_v3_split_sm86<1, 1><<<dim3(NH, BKV), 128>>>(dq, dkc, dvc, dbk, dinv, dout, nullptr, nullptr, dpos, dcan_kv, BKV, NH, NKVH, 0, TCAP);
            } else if (codec == 2) {
                attention_kv_v3_split_sm86<1, 2><<<dim3(NH, BKV), 128>>>(dq, dkc, dvc, dbk, dinv, dout, nullptr, nullptr, dpos, dcan_kv, BKV, NH, NKVH, 0, TCAP);
            } else {
                attention_kv_v3_split_sm86<1, 3><<<dim3(NH, BKV), 128>>>(dq, dkc, dvc, dbk, dinv, dout, nullptr, nullptr, dpos, dcan_kv, BKV, NH, NKVH, 0, TCAP);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> hout(NH * HD);
            HoloSphereRazorCanary64 hcan_kv{};
            CUDA_CHECK(cudaMemcpy(hout.data(), dout, hout.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&hcan_kv, dcan_kv, sizeof(hcan_kv), cudaMemcpyDeviceToHost));
            double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0;
            for (int i = 0; i < NH * HD; ++i) {
                const double a = hout[i];
                const double b = ref_out[i];
                const double d = a - b;
                dot += a * b; na += a * a; nb += b * b; diff2 += d * d;
            }
            const double cos = dot / (std::sqrt(na) * std::sqrt(nb));
            const double rel_l2 = std::sqrt(diff2 / nb);
            return (hcan_kv.poisoned == 0u && cos >= (1.0 - max_cos_err) && rel_l2 <= max_rel_l2) ? 1 : 0;
        };
        kv_3b3b_rt = check_kv_codec(1, 0.025, 0.25);
        kv_3b2b_rt = check_kv_codec(2, 0.065, 0.40);
        kv_v720_rt = check_kv_codec(3, 0.015, 0.20);

        // V720 corrupted index (>= 720) must trap & poison canary without OOB read
        bool v720_oob_idx_trapped = false;
        {
            const uint16_t bad_w16 = 800u;
            const uint8_t bad_bytes[2] = {uint8_t(bad_w16 & 0xFFu), uint8_t((bad_w16 >> 8) & 0xFFu)};
            int32_t p0 = 0;
            CUDA_CHECK(cudaMemcpy(dpos, &p0, sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dkc, bad_bytes, 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(dcan_kv, 0, sizeof(HoloSphereRazorCanary64)));
            attention_kv_v3_split_sm86<1, 3><<<dim3(NH, BKV), 128>>>(dq, dkc, dvc, dbk, dinv, dout, nullptr, nullptr, dpos, dcan_kv, BKV, NH, NKVH, 0, TCAP);
            CUDA_CHECK(cudaDeviceSynchronize());
            HoloSphereRazorCanary64 hcan_v720{};
            CUDA_CHECK(cudaMemcpy(&hcan_v720, dcan_kv, sizeof(hcan_v720), cudaMemcpyDeviceToHost));
            v720_oob_idx_trapped = (hcan_v720.ded_cnt > 0u && hcan_v720.poisoned == 1u);
        }

        int32_t bad_p = TCAP;
        CUDA_CHECK(cudaMemcpy(dpos, &bad_p, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(dcan_kv, 0, sizeof(HoloSphereRazorCanary64)));
        qkv_bias_rope_kv_write_v3_sm86<1><<<dim3(NH + 2 * NKVH, BKV), 128>>>(dq, dk, dv, dbq, dbv, dinv, dkc, dvc, dpos, dcan_kv, BKV, NH, NKVH, 0, TCAP);
        CUDA_CHECK(cudaDeviceSynchronize());
        HoloSphereRazorCanary64 hcan_oob{};
        CUDA_CHECK(cudaMemcpy(&hcan_oob, dcan_kv, sizeof(hcan_oob), cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemset(dcan_kv, 0, sizeof(HoloSphereRazorCanary64)));
        qkv_bias_rope_kv_write_sm86<<<dim3(NH + NKVH, BKV), 128>>>(dq, dk, dv, dbq, dbk, dbv, dinv, dkc, dvc, dpos, dcan_kv, BKV, NH, NKVH, HD, TCAP);
        CUDA_CHECK(cudaDeviceSynchronize());
        HoloSphereRazorCanary64 hcan_bf16_oob{};
        CUDA_CHECK(cudaMemcpy(&hcan_bf16_oob, dcan_kv, sizeof(hcan_bf16_oob), cudaMemcpyDeviceToHost));
        if (hcan_oob.bos_violations > 0u && hcan_oob.poisoned == 1u &&
            hcan_bf16_oob.bos_violations > 0u && hcan_bf16_oob.poisoned == 1u &&
            v720_oob_idx_trapped) {
            kv_oob_trap = 1;
        }

        CUDA_CHECK(cudaFree(dq)); CUDA_CHECK(cudaFree(dk)); CUDA_CHECK(cudaFree(dv));
        CUDA_CHECK(cudaFree(dbq)); CUDA_CHECK(cudaFree(dbk)); CUDA_CHECK(cudaFree(dbv));
        CUDA_CHECK(cudaFree(dinv)); CUDA_CHECK(cudaFree(dout));
        CUDA_CHECK(cudaFree(dkc)); CUDA_CHECK(cudaFree(dvc));
        CUDA_CHECK(cudaFree(dpos)); CUDA_CHECK(cudaFree(dcan_kv));
    }

    // 5. D2D stream bandwidth
    constexpr size_t BW_BYTES = 128ULL * 1024ULL * 1024ULL;
    uint8_t *d_s1 = nullptr, *d_s2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_s1, BW_BYTES));
    CUDA_CHECK(cudaMalloc(&d_s2, BW_BYTES));
    CUDA_CHECK(cudaMemset(d_s1, 0x5A, BW_BYTES));
    cudaEvent_t ev0, ev1; CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));
    for (int w = 0; w < 3; ++w) CUDA_CHECK(cudaMemcpy(d_s2, d_s1, BW_BYTES, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int r = 0; r < 10; ++r) CUDA_CHECK(cudaMemcpy(d_s2, d_s1, BW_BYTES, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_bw = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms_bw, ev0, ev1));
    stats.copy_gbps = (double(BW_BYTES) * 10.0) / (double(ms_bw) * 1.0e6);
    // Effective read + write DRAM bus traffic of unidirectional cudaMemcpyDeviceToDevice (2 * BW_BYTES per copy).
    stats.rw_effective_gbps = stats.copy_gbps * 2.0;
    CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_s1)); CUDA_CHECK(cudaFree(d_s2));

    stats.sec_b1 = sec_b1;
    stats.sec_b16 = sec_b16;
    stats.ecc_sec = ecc_sec;
    stats.ded_b1 = ded_b1;
    stats.iris_trap = iris_trap;
    stats.iris_full_trap = iris_full_trap;
    stats.mxfp8_data_sec = mxfp8_ok;
    stats.mxfp8_scale_sec = mxfp8_scale_ok;
    stats.bos_trap = bos_trap;
    stats.pos_oob_trap = pos_oob_trap;
    stats.kv_3b3b_rt = kv_3b3b_rt;
    stats.kv_3b2b_rt = kv_3b2b_rt;
    stats.kv_v720_rt = kv_v720_rt;
    stats.kv_oob_trap = kv_oob_trap;

    if (had_gpu_err > 1e-6 || sec_b1 != 3 || sec_b16 != 4 || ecc_sec != 1 || ded_b1 != 3 ||
        iris_trap != 1 || iris_full_trap != 1 || mxfp8_ok != 1 || mxfp8_scale_ok != 1 ||
        bos_trap != 1 || pos_oob_trap != 1 ||
        kv_3b3b_rt != 1 || kv_3b2b_rt != 1 || kv_v720_rt != 1 || kv_oob_trap != 1) {
        std::fprintf(stderr, "FAIL: gpu_selftest had=%.3e b1_sec=%d/3 b16_sec=%d/4 ecc=%d/1 ded=%d/3 iris=%d/1 iris_full=%d/1 mx=%d/1 mx_sc=%d/1 bos=%d/1 pos_oob=%d/1 kv=%d/%d/%d/%d\n",
                     had_gpu_err, sec_b1, sec_b16, ecc_sec, ded_b1, iris_trap, iris_full_trap, mxfp8_ok, mxfp8_scale_ok, bos_trap, pos_oob_trap,
                     kv_3b3b_rt, kv_3b2b_rt, kv_v720_rt, kv_oob_trap);
        return 1;
    }
    std::printf("GPU_SELFTEST_PASS had163_err=%.3e b1_sec=3/3 b16_sec=4/4 ecc_sec=1/1 ded=3/3 iris_fmix32=1/1 iris_full=1/1 mxfp8_sec=1/1 mxfp8_sc_sec=1/1 bos=1/1 pos_oob=1/1 kv_rt=3b3b/3b2b/v720/oob d2d_rw_effective_gbps=%.2f d2d_copy_gbps=%.2f\n",
                had_gpu_err, stats.rw_effective_gbps, stats.copy_gbps);
    return 0;
}

struct Qwen2SlqwModel {
    SlqwRuntimeHeader hdr{};
    std::vector<SlqwRuntimeLinearDesc> linears;
    std::vector<SlqwRuntimeLayerDesc> layers;
    std::vector<float> inv_freq;
    std::vector<float> norms_biases_f32;
    size_t final_norm_off = 0;

    uint4* d_u1_u4 = nullptr;
    uint32_t* d_u1_sc_ecc = nullptr;
    uint4* d_mx_u4 = nullptr;
    uint2* d_mx_sc_ecc = nullptr;
    float* d_norms_biases = nullptr;
    float* d_inv_freq = nullptr;

    uint8_t* d_p5 = nullptr;
    size_t p5_bytes = 0;
    uint64_t one_k_bytes = 0;
    uint64_t one_v_bytes = 0;
    KVMode kv_mode = KVMode::HAD163_3B3B;
    uint8_t* d_p7 = nullptr;
    size_t p7_bytes = 0;
    void* d_k_slots[QWEN2_NUM_LAYERS]{};
    void* d_v_slots[QWEN2_NUM_LAYERS]{};
    int slot_t_cap = 0;
    uint32_t slot_batch_cap = 0u;

    float *d_hid = nullptr, *d_scr = nullptr, *d_tmp1 = nullptr, *d_tmp2 = nullptr, *d_tmp3 = nullptr, *d_logits = nullptr;
    float *d_op = nullptr, *d_m = nullptr, *d_l = nullptr;
    int4 *d_xhm = nullptr, *d_xhm2 = nullptr;
    int2 *d_xlo = nullptr, *d_xlo2 = nullptr;
    float *d_xsc = nullptr, *d_xsc2 = nullptr;
    int32_t *d_xsq = nullptr, *d_xsq2 = nullptr;
    __half *d_xhi_T = nullptr, *d_xlo_T = nullptr;
    int32_t *d_pos = nullptr, *d_tok_ids = nullptr;
    HoloSphereRazorCanary64* d_can = nullptr;

    // Pre-allocated arbitrary-(B, t) rollback snapshot buffers (512 B max per K/V slot)
    float* d_hid_snap = nullptr;
    int32_t* d_pos_snap = nullptr;
    uint8_t* d_kv_slot_snap = nullptr;  // [28 * 16 * 2 * 512] = 448 KiB
    HoloSphereRazorCanary64* d_can_snap = nullptr;

    IrisSegDesc* d_iris_segs = nullptr;
    int n_iris_segs = 0;
    IrisSegDesc* d_iris_full_segs = nullptr;
    int n_iris_full_segs = 0;
    uint32_t expected_step_iris_fmix32 = 0u;
    uint32_t expected_full_iris_fmix32 = 0u;
    uint32_t h_iris_sum_base = 0u;
    uint32_t h_iris_xor_base = 0u;

    bool load(const std::string& path, int kv_t_cap, uint32_t batch_cap = 16u, KVMode req_kv_mode = KVMode::HAD163_3B3B) {
        init_v3_kv_constant_tables();
        kv_mode = req_kv_mode;
        int fd = -1;
        struct stat st{};
        if (!open_regular_nofollow_strict(path, fd, st)) return false;
        if (!read_exact_fd(fd, &hdr, sizeof(hdr))) { ::close(fd); return false; }
        if (!validate_slqw_header_and_sizes(hdr, static_cast<uint64_t>(st.st_size))) {
            ::close(fd);
            return false;
        }
        // Fail-closed arena budget check before loading weights or touching GPU!
        const Qwen2V3ArenaLayout req_lay = compute_qwen2_v3_arena_layout(
            static_cast<uint32_t>(kv_t_cap), batch_cap, hdr.total_u4_groups, hdr.total_mxfp8_groups, kv_mode);
        if (!validate_qwen2_v3_arena_budget(req_lay)) {
            std::fprintf(stderr, "FAIL: requested arena B=%u T=%d kv=%s (%.2f MiB) exceeds budget %.2f MiB\n",
                         batch_cap, kv_t_cap, kv_mode_name(kv_mode),
                         double(req_lay.total_arena_bytes) / (1024.0 * 1024.0), MAX_ARENA_VRAM_MIB);
            ::close(fd);
            return false;
        }

        // Stream-verify FULL payload IEEE CRC-32 BEFORE allocating weight/norm vectors!
        {
            std::vector<uint8_t> crc_buf(1 << 20);
            uint32_t stream_crc = 0u;
            uint64_t rem = hdr.total_payload_bytes;
            while (rem > 0ULL) {
                const size_t want = static_cast<size_t>(std::min<uint64_t>(rem, crc_buf.size()));
                if (!read_exact_fd(fd, crc_buf.data(), want)) { ::close(fd); return false; }
                stream_crc = crc32_ieee_cpu(crc_buf.data(), want, stream_crc);
                rem -= want;
            }
            if (stream_crc != hdr.total_payload_crc32) {
                std::fprintf(stderr, "FAIL: pre-alloc .slqw payload CRC-32 mismatch calc=0x%08x hdr=0x%08x\n",
                             stream_crc, hdr.total_payload_crc32);
                ::close(fd);
                return false;
            }
            if (::lseek(fd, 128, SEEK_SET) != 128) {
                std::fprintf(stderr, "FAIL: lseek back to .slqw payload start\n");
                ::close(fd);
                return false;
            }
        }

        linears.resize(hdr.num_linears);
        layers.resize(hdr.num_layers);
        inv_freq.resize(QWEN2_HEAD_DIM / 2u);
        norms_biases_f32.resize(hdr.total_norm_bias_f32);
        if (!read_exact_fd(fd, linears.data(), linears.size() * sizeof(SlqwRuntimeLinearDesc)) ||
            !read_exact_fd(fd, layers.data(), layers.size() * sizeof(SlqwRuntimeLayerDesc)) ||
            !read_exact_fd(fd, inv_freq.data(), inv_freq.size() * sizeof(float)) ||
            !read_exact_fd(fd, norms_biases_f32.data(), norms_biases_f32.size() * sizeof(float))) {
            ::close(fd);
            return false;
        }
        final_norm_off = norms_biases_f32.size() - QWEN2_HIDDEN_SIZE;

        if (!validate_slqw_metadata_descriptors(hdr, linears, layers, inv_freq)) {
            ::close(fd);
            return false;
        }

        std::vector<uint4> h_u1_u4(hdr.total_u4_groups);
        std::vector<uint16_t> h_u1_sc16(hdr.total_u4_groups);
        std::vector<uint8_t> h_mx_e4m3(hdr.total_mxfp8_groups * 32ULL);
        std::vector<uint8_t> h_mx_ue8m0(hdr.total_mxfp8_groups);
        if (hdr.total_u4_groups > 0ULL) {
            if (!read_exact_fd(fd, h_u1_u4.data(), h_u1_u4.size() * sizeof(uint4)) ||
                !read_exact_fd(fd, h_u1_sc16.data(), h_u1_sc16.size() * sizeof(uint16_t))) {
                ::close(fd);
                return false;
            }
        }
        if (hdr.total_mxfp8_groups > 0ULL) {
            if (!read_exact_fd(fd, h_mx_e4m3.data(), h_mx_e4m3.size()) ||
                !read_exact_fd(fd, h_mx_ue8m0.data(), h_mx_ue8m0.size())) {
                ::close(fd);
                return false;
            }
        }
        if (!verify_post_read_stat(fd, st)) {
            std::fprintf(stderr, "FAIL: .slqw file changed during read (fstat mismatch)\n");
            ::close(fd);
            return false;
        }
        ::close(fd);

        // Re-verify CRC over in-memory buffers against TOCTOU before touching GPU!
        uint32_t pcrc = 0u;
        pcrc = crc32_ieee_cpu(linears.data(), linears.size() * sizeof(SlqwRuntimeLinearDesc), pcrc);
        pcrc = crc32_ieee_cpu(layers.data(), layers.size() * sizeof(SlqwRuntimeLayerDesc), pcrc);
        pcrc = crc32_ieee_cpu(inv_freq.data(), inv_freq.size() * sizeof(float), pcrc);
        pcrc = crc32_ieee_cpu(norms_biases_f32.data(), norms_biases_f32.size() * sizeof(float), pcrc);
        if (hdr.total_u4_groups > 0ULL) {
            pcrc = crc32_ieee_cpu(h_u1_u4.data(), h_u1_u4.size() * sizeof(uint4), pcrc);
            pcrc = crc32_ieee_cpu(h_u1_sc16.data(), h_u1_sc16.size() * sizeof(uint16_t), pcrc);
        }
        if (hdr.total_mxfp8_groups > 0ULL) {
            pcrc = crc32_ieee_cpu(h_mx_e4m3.data(), h_mx_e4m3.size(), pcrc);
            pcrc = crc32_ieee_cpu(h_mx_ue8m0.data(), h_mx_ue8m0.size(), pcrc);
        }
        if (pcrc != hdr.total_payload_crc32) {
            std::fprintf(stderr, "FAIL: post-read .slqw payload CRC-32 mismatch calc=0x%08x hdr=0x%08x\n", pcrc, hdr.total_payload_crc32);
            return false;
        }

        // Encode 64-bit Hamming(72,64) SECDED bytes for ALL U-1 weight words and MXFP8 data+scale words!
        std::vector<uint32_t> h_u1_sc_ecc(hdr.total_u4_groups);
        for (size_t i = 0; i < h_u1_u4.size(); ++i) {
            const uint64_t c0 = uint64_t(h_u1_u4[i].x) | (uint64_t(h_u1_u4[i].y) << 32);
            const uint64_t c1 = uint64_t(h_u1_u4[i].z) | (uint64_t(h_u1_u4[i].w) << 32);
            h_u1_sc_ecc[i] = uint32_t(h_u1_sc16[i]) |
                             (uint32_t(secded72_encode_cpu(c0)) << 16) |
                             (uint32_t(secded72_encode_cpu(c1)) << 24);
        }
        std::vector<uint4> h_mx_u4(hdr.total_mxfp8_groups * 2ULL);
        std::vector<uint2> h_mx_sc_ecc(hdr.total_mxfp8_groups);
        if (hdr.total_mxfp8_groups > 0ULL) {
            std::memcpy(h_mx_u4.data(), h_mx_e4m3.data(), h_mx_e4m3.size());
            for (size_t i = 0; i < hdr.total_mxfp8_groups; ++i) {
                const uint4& a = h_mx_u4[i * 2 + 0];
                const uint4& b = h_mx_u4[i * 2 + 1];
                const uint8_t e0 = secded72_encode_cpu(uint64_t(a.x) | (uint64_t(a.y) << 32));
                const uint8_t e1 = secded72_encode_cpu(uint64_t(a.z) | (uint64_t(a.w) << 32));
                const uint8_t e2 = secded72_encode_cpu(uint64_t(b.x) | (uint64_t(b.y) << 32));
                const uint8_t e3 = secded72_encode_cpu(uint64_t(b.z) | (uint64_t(b.w) << 32));
                const uint32_t u_sc = uint32_t(h_mx_ue8m0[i]);
                const uint8_t e4 = secded72_encode_cpu(uint64_t(u_sc));
                h_mx_sc_ecc[i] = make_uint2(
                    uint32_t(e0) | (uint32_t(e1) << 8) | (uint32_t(e2) << 16) | (uint32_t(e3) << 24),
                    u_sc | (uint32_t(e4) << 8));
            }
        }

        if (hdr.total_u4_groups > 0ULL) {
            CUDA_CHECK(cudaMalloc(&d_u1_u4, h_u1_u4.size() * sizeof(uint4)));
            CUDA_CHECK(cudaMalloc(&d_u1_sc_ecc, h_u1_sc_ecc.size() * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemcpy(d_u1_u4, h_u1_u4.data(), h_u1_u4.size() * sizeof(uint4), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_u1_sc_ecc, h_u1_sc_ecc.data(), h_u1_sc_ecc.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        }
        if (hdr.total_mxfp8_groups > 0ULL) {
            CUDA_CHECK(cudaMalloc(&d_mx_u4, h_mx_u4.size() * sizeof(uint4)));
            CUDA_CHECK(cudaMalloc(&d_mx_sc_ecc, h_mx_sc_ecc.size() * sizeof(uint2)));
            CUDA_CHECK(cudaMemcpy(d_mx_u4, h_mx_u4.data(), h_mx_u4.size() * sizeof(uint4), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_mx_sc_ecc, h_mx_sc_ecc.data(), h_mx_sc_ecc.size() * sizeof(uint2), cudaMemcpyHostToDevice));
        }

        CUDA_CHECK(cudaMalloc(&d_norms_biases, norms_biases_f32.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_inv_freq, inv_freq.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_norms_biases, norms_biases_f32.data(), norms_biases_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inv_freq, inv_freq.data(), inv_freq.size() * sizeof(float), cudaMemcpyHostToDevice));

        // 1) Build FULL 100%-coverage GPU IRIS segments across ALL shipped weights, scales, ECC, norms, and inv_freq!
        std::vector<IrisSegDesc> full_segs;
        std::vector<std::pair<const uint32_t*, uint32_t>> full_host_ptrs;
        auto add_full_seg = [&](const uint32_t* d_ptr, const uint32_t* h_ptr, uint32_t n_w) {
            if (d_ptr && n_w > 0u) {
                const uint32_t base = full_segs.empty() ? 0u : (full_segs.back().base_offset + full_segs.back().n_words);
                full_segs.push_back(IrisSegDesc{d_ptr, n_w, base});
                full_host_ptrs.emplace_back(h_ptr, n_w);
            }
        };
        add_full_seg(reinterpret_cast<const uint32_t*>(d_norms_biases), reinterpret_cast<const uint32_t*>(norms_biases_f32.data()),
                     uint32_t(norms_biases_f32.size()));
        add_full_seg(reinterpret_cast<const uint32_t*>(d_inv_freq), reinterpret_cast<const uint32_t*>(inv_freq.data()),
                     uint32_t(inv_freq.size()));
        add_full_seg(reinterpret_cast<const uint32_t*>(d_u1_u4), reinterpret_cast<const uint32_t*>(h_u1_u4.data()),
                     uint32_t(h_u1_u4.size() * 4ULL));
        add_full_seg(d_u1_sc_ecc, h_u1_sc_ecc.data(), uint32_t(h_u1_sc_ecc.size()));
        add_full_seg(reinterpret_cast<const uint32_t*>(d_mx_u4), reinterpret_cast<const uint32_t*>(h_mx_u4.data()),
                     uint32_t(h_mx_u4.size() * 4ULL));
        add_full_seg(reinterpret_cast<const uint32_t*>(d_mx_sc_ecc), reinterpret_cast<const uint32_t*>(h_mx_sc_ecc.data()),
                     uint32_t(h_mx_sc_ecc.size() * 2ULL));

        n_iris_full_segs = static_cast<int>(full_segs.size());
        CUDA_CHECK(cudaMalloc(&d_iris_full_segs, full_segs.size() * sizeof(IrisSegDesc)));
        CUDA_CHECK(cudaMemcpy(d_iris_full_segs, full_segs.data(), full_segs.size() * sizeof(IrisSegDesc), cudaMemcpyHostToDevice));
        uint32_t full_sum = 0u, full_xor = 0u;
        for (size_t si = 0; si < full_segs.size(); ++si) {
            const uint32_t* hp = full_host_ptrs[si].first;
            const uint32_t nw = full_host_ptrs[si].second;
            const uint32_t bo = full_segs[si].base_offset;
            for (uint32_t i = 0u; i < nw; ++i) iris_accum_word(bo + i, hp[i], full_sum, full_xor);
        }
        iris_accum_word(0x80000001u, 0u, full_sum, full_xor);
        expected_full_iris_fmix32 = iris_finalize_fmix32(full_sum, full_xor);
        if (expected_full_iris_fmix32 != hdr.iris_full_device_fmix32) {
            std::fprintf(stderr, "FAIL: full IRIS digest mismatch calc=0x%08x != hdr=0x%08x\n",
                         expected_full_iris_fmix32, hdr.iris_full_device_fmix32);
            return false;
        }

        // 2) Build per-step runtime watchdog segments across norms + inv_freq + strided slices of all 4 weight/scale+ECC tables!
        std::vector<IrisSegDesc> segs;
        std::vector<std::pair<const uint32_t*, uint32_t>> host_ptrs;
        auto add_seg = [&](const uint32_t* d_ptr, const uint32_t* h_ptr, uint32_t n_w) {
            if (d_ptr && n_w > 0u) {
                const uint32_t base = segs.empty() ? 0u : (segs.back().base_offset + segs.back().n_words);
                segs.push_back(IrisSegDesc{d_ptr, n_w, base});
                host_ptrs.emplace_back(h_ptr, n_w);
            }
        };
        add_seg(reinterpret_cast<const uint32_t*>(d_norms_biases), reinterpret_cast<const uint32_t*>(norms_biases_f32.data()),
                uint32_t(norms_biases_f32.size()));
        add_seg(reinterpret_cast<const uint32_t*>(d_inv_freq), reinterpret_cast<const uint32_t*>(inv_freq.data()),
                uint32_t(inv_freq.size()));
        auto add_strided = [&](const uint32_t* d_ptr, const uint32_t* h_ptr, uint64_t arr_len_u32, uint32_t n_sl, uint32_t sl_len) {
            if (!d_ptr || arr_len_u32 == 0ULL) return;
            for (const auto& wn : build_strided_step_windows(arr_len_u32, n_sl, sl_len)) {
                add_seg(d_ptr + wn.first, h_ptr + wn.first, wn.second);
            }
        };
        add_strided(reinterpret_cast<const uint32_t*>(d_u1_u4), reinterpret_cast<const uint32_t*>(h_u1_u4.data()),
                    uint64_t(h_u1_u4.size()) * 4ULL, 16u, 4096u);
        add_strided(d_u1_sc_ecc, h_u1_sc_ecc.data(), uint64_t(h_u1_sc_ecc.size()), 8u, 2048u);
        add_strided(reinterpret_cast<const uint32_t*>(d_mx_u4), reinterpret_cast<const uint32_t*>(h_mx_u4.data()),
                    uint64_t(h_mx_u4.size()) * 4ULL, 8u, 2048u);
        add_strided(reinterpret_cast<const uint32_t*>(d_mx_sc_ecc), reinterpret_cast<const uint32_t*>(h_mx_sc_ecc.data()),
                    uint64_t(h_mx_sc_ecc.size()) * 2ULL, 4u, 2048u);

        n_iris_segs = static_cast<int>(segs.size());
        CUDA_CHECK(cudaMalloc(&d_iris_segs, segs.size() * sizeof(IrisSegDesc)));
        CUDA_CHECK(cudaMemcpy(d_iris_segs, segs.data(), segs.size() * sizeof(IrisSegDesc), cudaMemcpyHostToDevice));
        h_iris_sum_base = 0u;
        h_iris_xor_base = 0u;
        for (size_t si = 0; si < segs.size(); ++si) {
            const uint32_t* hp = host_ptrs[si].first;
            const uint32_t nw = host_ptrs[si].second;
            const uint32_t bo = segs[si].base_offset;
            for (uint32_t i = 0u; i < nw; ++i) iris_accum_word(bo + i, hp[i], h_iris_sum_base, h_iris_xor_base);
        }
        uint32_t step_sum = h_iris_sum_base, step_xor = h_iris_xor_base;
        iris_accum_word(0x80000001u, 0u, step_sum, step_xor);
        expected_step_iris_fmix32 = iris_finalize_fmix32(step_sum, step_xor);
        if (expected_step_iris_fmix32 != hdr.iris_step_device_fmix32) {
            std::fprintf(stderr, "FAIL: step IRIS digest mismatch calc=0x%08x != hdr=0x%08x\n",
                         expected_step_iris_fmix32, hdr.iris_step_device_fmix32);
            return false;
        }

        // Allocate P5 KV cache for exact (batch_cap, kv_t_cap, kv_mode) + P7 scratch + P8 canary + rollback buffers
        reconfigure_kv_arena(kv_mode, kv_t_cap, batch_cap);

        p7_bytes = size_t(ACTIVATION_SCRATCH_BYTES);
        CUDA_CHECK(cudaMalloc(&d_p7, p7_bytes));
        CUDA_CHECK(cudaMemset(d_p7, 0, p7_bytes));
        size_t off = 0;
        auto alloc_p7 = [&](size_t bytes) -> void* {
            off = (off + 255ULL) & ~255ULL;
            void* p = static_cast<void*>(d_p7 + off);
            off += bytes;
            if (off > p7_bytes) {
                std::fprintf(stderr, "FATAL: P7 scratch overflow %zu > %zu\n", off, p7_bytes);
                std::exit(2);
            }
            return p;
        };
        d_hid    = static_cast<float*>(alloc_p7(16ULL * QWEN2_HIDDEN_SIZE * sizeof(float)));
        d_scr    = static_cast<float*>(alloc_p7(16ULL * QWEN2_HIDDEN_SIZE * sizeof(float)));
        d_tmp1   = static_cast<float*>(alloc_p7(16ULL * QWEN2_INTERM_SIZE * sizeof(float)));
        d_tmp2   = static_cast<float*>(alloc_p7(16ULL * QWEN2_INTERM_SIZE * sizeof(float)));
        d_tmp3   = static_cast<float*>(alloc_p7(16ULL * QWEN2_INTERM_SIZE * sizeof(float)));
        d_logits = static_cast<float*>(alloc_p7(16ULL * QWEN2_VOCAB_SIZE * sizeof(float)));
        d_op     = static_cast<float*>(alloc_p7(16ULL * 16ULL * QWEN2_Q_DIM * sizeof(float)));
        d_m      = static_cast<float*>(alloc_p7(16ULL * 16ULL * QWEN2_NUM_ATTN_HEADS * sizeof(float)));
        d_l      = static_cast<float*>(alloc_p7(16ULL * 16ULL * QWEN2_NUM_ATTN_HEADS * sizeof(float)));
        d_xhm    = static_cast<int4*>(alloc_p7(16ULL * (QWEN2_INTERM_SIZE / 8u) * sizeof(int4)));
        d_xlo    = static_cast<int2*>(alloc_p7(16ULL * (QWEN2_INTERM_SIZE / 8u) * sizeof(int2)));
        d_xsc    = static_cast<float*>(alloc_p7(16ULL * (QWEN2_INTERM_SIZE / 32u) * sizeof(float)));
        d_xsq    = static_cast<int32_t*>(alloc_p7(16ULL * (QWEN2_INTERM_SIZE / 32u) * sizeof(int32_t)));
        d_xhm2   = static_cast<int4*>(alloc_p7((QWEN2_INTERM_SIZE / 8u) * sizeof(int4)));
        d_xlo2   = static_cast<int2*>(alloc_p7((QWEN2_INTERM_SIZE / 8u) * sizeof(int2)));
        d_xsc2   = static_cast<float*>(alloc_p7((QWEN2_INTERM_SIZE / 32u) * sizeof(float)));
        d_xsq2   = static_cast<int32_t*>(alloc_p7((QWEN2_INTERM_SIZE / 32u) * sizeof(int32_t)));
        d_xhi_T  = static_cast<__half*>(alloc_p7(QWEN2_INTERM_SIZE * 16ULL * sizeof(__half)));
        d_xlo_T  = static_cast<__half*>(alloc_p7(QWEN2_INTERM_SIZE * 16ULL * sizeof(__half)));
        d_pos    = static_cast<int32_t*>(alloc_p7(16ULL * sizeof(int32_t)));
        d_tok_ids= static_cast<int32_t*>(alloc_p7(16ULL * sizeof(int32_t)));

        CUDA_CHECK(cudaMalloc(&d_can, sizeof(HoloSphereRazorCanary64)));
        CUDA_CHECK(cudaMemset(d_can, 0, sizeof(HoloSphereRazorCanary64)));

        // Rollback pre-allocated snapshot buffers supporting arbitrary B in 1..16, any KV mode, and t in 0..T_cap-1
        CUDA_CHECK(cudaMalloc(&d_hid_snap, 16ULL * QWEN2_HIDDEN_SIZE * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pos_snap, 16ULL * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_kv_slot_snap, size_t(QWEN2_NUM_LAYERS) * 16ULL * 1024ULL));
        CUDA_CHECK(cudaMalloc(&d_can_snap, sizeof(HoloSphereRazorCanary64)));

        // Verify BOTH step IRIS AND 100% full-payload IRIS on GPU immediately on load!
        CUDA_CHECK(cudaMemset(d_can, 0, sizeof(HoloSphereRazorCanary64)));
        iris_canary_finalize_fmix32_sm86<<<1, 256>>>(
            d_iris_segs, n_iris_segs, nullptr, 1, int(QWEN2_HIDDEN_SIZE), expected_step_iris_fmix32, 1, d_can);
        HoloSphereRazorCanary64 h_load_step{};
        CUDA_CHECK(cudaMemcpy(&h_load_step, d_can, sizeof(h_load_step), cudaMemcpyDeviceToHost));
        if (evaluate_canary_watchdog(h_load_step, expected_step_iris_fmix32, true) != WatchdogAction::CONTINUE) {
            std::fprintf(stderr, "FAIL: load GPU step IRIS mismatch gpu=0x%08x exp=0x%08x\n",
                         h_load_step.iris_runtime_digest_u32, expected_step_iris_fmix32);
            return false;
        }
        CUDA_CHECK(cudaMemset(d_can, 0, sizeof(HoloSphereRazorCanary64)));
        iris_full_reset_sm86<<<1, 1>>>(d_can);
        iris_full_accum_sm86<<<136, 256>>>(d_iris_full_segs, n_iris_full_segs, d_can);
        iris_full_finalize_sm86<<<1, 128>>>(expected_full_iris_fmix32, 1, d_can);
        CUDA_CHECK(cudaDeviceSynchronize());
        HoloSphereRazorCanary64 h_load_full{};
        CUDA_CHECK(cudaMemcpy(&h_load_full, d_can, sizeof(h_load_full), cudaMemcpyDeviceToHost));
        if (evaluate_canary_watchdog(h_load_full, expected_full_iris_fmix32, true) != WatchdogAction::CONTINUE) {
            std::fprintf(stderr, "FAIL: load GPU full IRIS mismatch gpu=0x%08x exp=0x%08x\n",
                         h_load_full.iris_runtime_digest_u32, expected_full_iris_fmix32);
            return false;
        }
        CUDA_CHECK(cudaMemset(d_can, 0, sizeof(HoloSphereRazorCanary64)));
        return true;
    }

    void reconfigure_kv_arena(KVMode new_mode, int kv_t_cap, uint32_t batch_cap) {
        if (d_p5 != nullptr) {
            CUDA_CHECK(cudaFree(d_p5));
            d_p5 = nullptr;
        }
        kv_mode = new_mode;
        slot_t_cap = kv_t_cap;
        slot_batch_cap = batch_cap;
        const Qwen2V3ArenaLayout lay = compute_qwen2_v3_arena_layout(
            static_cast<uint32_t>(kv_t_cap), batch_cap, hdr.total_u4_groups, hdr.total_mxfp8_groups, new_mode);
        if (!validate_qwen2_v3_arena_budget(lay)) {
            std::fprintf(stderr, "FAIL: arena reconfigure B=%u T=%d kv=%s (%.2f MiB) exceeds %.2f MiB\n",
                         batch_cap, kv_t_cap, kv_mode_name(new_mode),
                         double(lay.total_arena_bytes) / (1024.0 * 1024.0), MAX_ARENA_VRAM_MIB);
            std::exit(2);
        }
        one_k_bytes = lay.one_k_bytes;
        one_v_bytes = lay.one_v_bytes;
        p5_bytes = size_t(lay.sz_p5_kv_cache);
        CUDA_CHECK(cudaMalloc(&d_p5, p5_bytes));
        CUDA_CHECK(cudaMemset(d_p5, 0, p5_bytes));
        for (uint32_t l = 0; l < QWEN2_NUM_LAYERS; ++l) {
            const uint64_t l_off = static_cast<uint64_t>(l) * (one_k_bytes + one_v_bytes);
            d_k_slots[l] = static_cast<void*>(d_p5 + l_off);
            d_v_slots[l] = static_cast<void*>(d_p5 + l_off + one_k_bytes);
        }
    }

    void snapshot_state(cudaStream_t st, int B) {
        CUDA_CHECK(cudaMemcpyAsync(d_hid_snap, d_hid, size_t(B) * QWEN2_HIDDEN_SIZE * sizeof(float), cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_pos_snap, d_pos, size_t(B) * sizeof(int32_t), cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_can_snap, d_can, sizeof(HoloSphereRazorCanary64), cudaMemcpyDeviceToDevice, st));
        const int k_sb = int(QWEN2_NUM_KV_HEADS * kv_k_head_bytes(kv_mode));
        const int v_sb = int(QWEN2_NUM_KV_HEADS * kv_v_head_bytes(kv_mode));
        kv_slot_snap_or_restore_v3_sm86<<<dim3(QWEN2_NUM_LAYERS, B), 256, 0, st>>>(
            d_p5, one_k_bytes, one_v_bytes, d_kv_slot_snap,
            d_pos, B, slot_t_cap, k_sb, v_sb, 0);
    }

    void rollback_state(cudaStream_t st, int B) {
        CUDA_CHECK(cudaMemcpyAsync(d_hid, d_hid_snap, size_t(B) * QWEN2_HIDDEN_SIZE * sizeof(float), cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, d_pos_snap, size_t(B) * sizeof(int32_t), cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_can, d_can_snap, sizeof(HoloSphereRazorCanary64), cudaMemcpyDeviceToDevice, st));
        const int k_sb = int(QWEN2_NUM_KV_HEADS * kv_k_head_bytes(kv_mode));
        const int v_sb = int(QWEN2_NUM_KV_HEADS * kv_v_head_bytes(kv_mode));
        kv_slot_snap_or_restore_v3_sm86<<<dim3(QWEN2_NUM_LAYERS, B), 256, 0, st>>>(
            d_p5, one_k_bytes, one_v_bytes, d_kv_slot_snap,
            d_pos_snap, B, slot_t_cap, k_sb, v_sb, 1);
    }

    void free_all() {
        if (d_u1_u4) cudaFree(d_u1_u4); if (d_u1_sc_ecc) cudaFree(d_u1_sc_ecc);
        if (d_mx_u4) cudaFree(d_mx_u4); if (d_mx_sc_ecc) cudaFree(d_mx_sc_ecc);
        if (d_norms_biases) cudaFree(d_norms_biases); if (d_inv_freq) cudaFree(d_inv_freq);
        if (d_p5) cudaFree(d_p5); if (d_p7) cudaFree(d_p7); if (d_can) cudaFree(d_can);
        if (d_hid_snap) cudaFree(d_hid_snap); if (d_pos_snap) cudaFree(d_pos_snap);
        if (d_kv_slot_snap) cudaFree(d_kv_slot_snap); if (d_can_snap) cudaFree(d_can_snap);
        if (d_iris_segs) cudaFree(d_iris_segs); if (d_iris_full_segs) cudaFree(d_iris_full_segs);
        d_u1_u4 = nullptr; d_u1_sc_ecc = nullptr; d_mx_u4 = nullptr; d_mx_sc_ecc = nullptr;
        d_norms_biases = nullptr; d_inv_freq = nullptr; d_p5 = nullptr; d_p7 = nullptr; d_can = nullptr;
        d_hid_snap = nullptr; d_pos_snap = nullptr; d_kv_slot_snap = nullptr; d_can_snap = nullptr;
        d_iris_segs = nullptr; d_iris_full_segs = nullptr;
    }

    template<int ROT_MODE, int KV_CODEC>
    void emit_step(cudaStream_t st, int B, int use_split_t, int compute_logits, uint32_t exp_iris, int check_iris) {
        const auto& lm = linears[QWEN2_LAYER_LINEARS];
        validate_tokens_bos_sm86<<<1, 128, 0, st>>>(
            d_tok_ids, d_pos, d_can, B, int(QWEN2_VOCAB_SIZE), int(QWEN2_BOS_TOKEN_ID), slot_t_cap);
        embed_lookup_g32_sm86<ROT_MODE><<<dim3(QWEN2_HIDDEN_SIZE / 128, B), 128, 0, st>>>(
            d_u1_u4 + lm.group_offset, d_u1_sc_ecc + lm.group_offset, d_tok_ids, d_hid, d_can, B, int(QWEN2_HIDDEN_SIZE), int(QWEN2_VOCAB_SIZE));

        int prev_active = 0, prev_n_sp = 1;
        for (int l = 0; l < int(QWEN2_NUM_LAYERS); ++l) {
            const SlqwRuntimeLayerDesc& L = layers[l];
            const auto& lq = linears[L.lin_q]; const auto& lk = linears[L.lin_k]; const auto& lv = linears[L.lin_v];
            const auto& lo = linears[L.lin_o]; const auto& lg = linears[L.lin_gate]; const auto& lu = linears[L.lin_up]; const auto& ld = linears[L.lin_down];
            const float* bq = d_norms_biases + L.off_bq;
            const float* bk = d_norms_biases + L.off_bk;
            const float* bv = d_norms_biases + L.off_bv;

            if (B <= 1) {
                stageA_norm_res_v2_sm86<<<1, 256, 0, st>>>(
                    prev_active ? d_tmp1 : d_hid, prev_active ? prev_n_sp : 1,
                    prev_active ? d_hid : nullptr, d_norms_biases + L.off_in_nw,
                    prev_active ? d_hid : nullptr, d_scr, int(QWEN2_HIDDEN_SIZE), hdr.rms_norm_eps);

                if (L.is_mxfp8 != 0u) {
                    const int n_ctas = (QWEN2_Q_DIM + 15) / 16 + 2 * ((QWEN2_KV_DIM + 15) / 16);
                    gemv_b1_mxfp8_qkv_sm86<<<n_ctas, 128, 0, st>>>(
                        d_scr,
                        d_mx_u4 + lq.group_offset * 2ULL, d_mx_sc_ecc + lq.group_offset, int(QWEN2_Q_DIM), d_tmp1,
                        d_mx_u4 + lk.group_offset * 2ULL, d_mx_sc_ecc + lk.group_offset, int(QWEN2_KV_DIM), d_tmp2,
                        d_mx_u4 + lv.group_offset * 2ULL, d_mx_sc_ecc + lv.group_offset, int(QWEN2_KV_DIM), d_tmp3,
                        d_can, int(QWEN2_HIDDEN_SIZE));
                } else {
                    stageB_parallel_rot_q22_sm86<ROT_MODE><<<(QWEN2_HIDDEN_SIZE >> 5) / 4, 128, 0, st>>>(
                        d_scr, d_xhm, d_xlo, d_xsc, d_xsq, 1, int(QWEN2_HIDDEN_SIZE));
                    const int n_ctas = (QWEN2_Q_DIM + 31) / 32 + 2 * ((QWEN2_KV_DIM + 31) / 32);
                    gemv_b1_qkv_fused_2row_smem_sm86<<<n_ctas, 128, 0, st>>>(
                        d_xhm, d_xlo, d_xsc, d_xsq,
                        d_u1_u4 + lq.group_offset, d_u1_sc_ecc + lq.group_offset, int(QWEN2_Q_DIM), d_tmp1,
                        d_u1_u4 + lk.group_offset, d_u1_sc_ecc + lk.group_offset, int(QWEN2_KV_DIM), d_tmp2,
                        d_u1_u4 + lv.group_offset, d_u1_sc_ecc + lv.group_offset, int(QWEN2_KV_DIM), d_tmp3,
                        d_can, int(QWEN2_HIDDEN_SIZE));
                }

                if constexpr (KV_CODEC == 0) {
                    qkv_bias_rope_kv_write_sm86<<<dim3(QWEN2_NUM_ATTN_HEADS + QWEN2_NUM_KV_HEADS, 1), 128, 0, st>>>(
                        d_tmp1, d_tmp2, d_tmp3, bq, bk, bv, d_inv_freq, d_k_slots[l], d_v_slots[l],
                        d_pos, d_can, 1, int(QWEN2_NUM_ATTN_HEADS), int(QWEN2_NUM_KV_HEADS), int(QWEN2_HEAD_DIM), slot_t_cap);

                    if (use_split_t) {
                        attention_kv_split_qwen2_sm86<16><<<dim3(QWEN2_NUM_ATTN_HEADS, 16), 128, 0, st>>>(
                            d_tmp1, d_k_slots[l], d_v_slots[l], d_op, d_m, d_l, d_pos, d_can, 1,
                            int(QWEN2_NUM_ATTN_HEADS), int(QWEN2_NUM_KV_HEADS), int(QWEN2_HEAD_DIM), slot_t_cap);
                        attention_merge_rot_q22_qwen2_sm86<16, ROT_MODE><<<(QWEN2_Q_DIM >> 5) / 4, 128, 0, st>>>(
                            d_op, d_m, d_l, d_xhm, d_xlo, d_xsc, d_xsq, d_scr, (L.is_mxfp8 != 0u), 1,
                            int(QWEN2_NUM_ATTN_HEADS), int(QWEN2_HEAD_DIM));
                    } else {
                        attention_kv_split_qwen2_sm86<1><<<dim3(QWEN2_NUM_ATTN_HEADS, 1), 128, 0, st>>>(
                            d_tmp1, d_k_slots[l], d_v_slots[l], d_tmp2, nullptr, nullptr, d_pos, d_can, 1,
                            int(QWEN2_NUM_ATTN_HEADS), int(QWEN2_NUM_KV_HEADS), int(QWEN2_HEAD_DIM), slot_t_cap);
                        if (L.is_mxfp8 == 0u) {
                            stageB_parallel_rot_q22_sm86<ROT_MODE><<<(QWEN2_Q_DIM >> 5) / 4, 128, 0, st>>>(
                                d_tmp2, d_xhm, d_xlo, d_xsc, d_xsq, 1, int(QWEN2_Q_DIM));
                        }
                    }
                } else {
                    qkv_bias_rope_kv_write_v3_sm86<KV_CODEC><<<dim3(QWEN2_NUM_ATTN_HEADS + 2 * QWEN2_NUM_KV_HEADS, 1), 128, 0, st>>>(
                        d_tmp1, d_tmp2, d_tmp3, bq, bv, d_inv_freq,
                        static_cast<uint8_t*>(d_k_slots[l]), static_cast<uint8_t*>(d_v_slots[l]),
                        d_pos, d_can, 1, int(QWEN2_NUM_ATTN_HEADS), int(QWEN2_NUM_KV_HEADS), l, slot_t_cap);

                    if (use_split_t) {
                        attention_kv_v3_split_sm86<16, KV_CODEC><<<dim3(QWEN2_NUM_ATTN_HEADS, 16), 128, 0, st>>>(
                            d_tmp1, static_cast<const uint8_t*>(d_k_slots[l]), static_cast<const uint8_t*>(d_v_slots[l]),
                            bk, d_inv_freq, d_op, d_m, d_l, d_pos, d_can, 1,
                            int(QWEN2_NUM_ATTN_HEADS), int(QWEN2_NUM_KV_HEADS), l, slot_t_cap);
                        attention_merge_v3_rot_q22_qwen2_sm86<16, ROT_MODE, KV_CODEC><<<dim3(QWEN2_NUM_ATTN_HEADS, 1), 128, 0, st>>>(
                            d_op, d_m, d_l, d_xhm, d_xlo, d_xsc, d_xsq, d_scr, (L.is_mxfp8 != 0u), 1,
                            int(QWEN2_NUM_ATTN_HEADS), l);
                    } else {
                        attention_kv_v3_split_sm86<1, KV_CODEC><<<dim3(QWEN2_NUM_ATTN_HEADS, 1), 128, 0, st>>>(
                            d_tmp1, static_cast<const uint8_t*>(d_k_slots[l]), static_cast<const uint8_t*>(d_v_slots[l]),
                            bk, d_inv_freq, d_tmp2, nullptr, nullptr, d_pos, d_can, 1,
                            int(QWEN2_NUM_ATTN_HEADS), int(QWEN2_NUM_KV_HEADS), l, slot_t_cap);
                        if (L.is_mxfp8 == 0u) {
                            stageB_parallel_rot_q22_sm86<ROT_MODE><<<(QWEN2_Q_DIM >> 5) / 4, 128, 0, st>>>(
                                d_tmp2, d_xhm, d_xlo, d_xsc, d_xsq, 1, int(QWEN2_Q_DIM));
                        }
                    }
                }

                if (L.is_mxfp8 != 0u) {
                    const float* o_in = use_split_t ? d_scr : d_tmp2;
                    gemv_b1_mxfp8_sk_sm86<8, 4><<<dim3(QWEN2_HIDDEN_SIZE / 16, 4), 128, 0, st>>>(
                        o_in, d_mx_u4 + lo.group_offset * 2ULL, d_mx_sc_ecc + lo.group_offset, d_tmp1, d_can,
                        int(QWEN2_HIDDEN_SIZE), int(QWEN2_Q_DIM));
                    stageA_norm_res_v2_sm86<<<1, 256, 0, st>>>(
                        d_tmp1, 4, d_hid, d_norms_biases + L.off_pa_nw, d_hid, d_scr, int(QWEN2_HIDDEN_SIZE), hdr.rms_norm_eps);
                    gemv_b1_mxfp8_swiglu_sm86<<<QWEN2_INTERM_SIZE / 32, 256, 0, st>>>(
                        d_scr, d_mx_u4 + lg.group_offset * 2ULL, d_mx_sc_ecc + lg.group_offset,
                        d_mx_u4 + lu.group_offset * 2ULL, d_mx_sc_ecc + lu.group_offset,
                        d_tmp2, d_can, int(QWEN2_INTERM_SIZE), int(QWEN2_HIDDEN_SIZE));
                    gemv_b1_mxfp8_sk_sm86<8, 8><<<dim3(QWEN2_HIDDEN_SIZE / 16, 8), 128, 0, st>>>(
                        d_tmp2, d_mx_u4 + ld.group_offset * 2ULL, d_mx_sc_ecc + ld.group_offset, d_tmp1, d_can,
                        int(QWEN2_HIDDEN_SIZE), int(QWEN2_INTERM_SIZE));
                    prev_n_sp = 8;
                } else {
                    gemv_b1_dp4a22_2row_smem_sk_sm86<8, 4, 48><<<dim3(QWEN2_HIDDEN_SIZE / 32, 4), 128, 0, st>>>(
                        d_xhm, d_xlo, d_xsc, d_xsq, d_u1_u4 + lo.group_offset, d_u1_sc_ecc + lo.group_offset,
                        d_tmp1, d_can, int(QWEN2_HIDDEN_SIZE), int(QWEN2_Q_DIM));
                    stageA_norm_res_v2_sm86<<<1, 256, 0, st>>>(
                        d_tmp1, 4, d_hid, d_norms_biases + L.off_pa_nw, d_hid, d_scr, int(QWEN2_HIDDEN_SIZE), hdr.rms_norm_eps);
                    stageB_parallel_rot_q22_sm86<ROT_MODE><<<(QWEN2_HIDDEN_SIZE >> 5) / 4, 128, 0, st>>>(
                        d_scr, d_xhm, d_xlo, d_xsc, d_xsq, 1, int(QWEN2_HIDDEN_SIZE));
                    gemv_b1_swiglu_rot_q22_smem_sm86<ROT_MODE><<<QWEN2_INTERM_SIZE / 64, 256, 0, st>>>(
                        d_xhm, d_xlo, d_xsc, d_xsq,
                        d_u1_u4 + lg.group_offset, d_u1_sc_ecc + lg.group_offset,
                        d_u1_u4 + lu.group_offset, d_u1_sc_ecc + lu.group_offset,
                        d_xhm2, d_xlo2, d_xsc2, d_xsq2, d_can, int(QWEN2_INTERM_SIZE), int(QWEN2_HIDDEN_SIZE));
                    gemv_b1_dp4a22_2row_smem_sk_sm86<8, 8, 48><<<dim3(QWEN2_HIDDEN_SIZE / 32, 8), 128, 0, st>>>(
                        d_xhm2, d_xlo2, d_xsc2, d_xsq2, d_u1_u4 + ld.group_offset, d_u1_sc_ecc + ld.group_offset,
                        d_tmp1, d_can, int(QWEN2_HIDDEN_SIZE), int(QWEN2_INTERM_SIZE));
                    prev_n_sp = 8;
                }
                prev_active = 1;
            } else {
                // B=16 path
                norm_b16_smem_stageA_sm86<<<B, 128, 0, st>>>(
                    prev_active ? d_tmp1 : d_hid, prev_active ? prev_n_sp : 1,
                    prev_active ? d_hid : nullptr, d_norms_biases + L.off_in_nw,
                    prev_active ? d_hid : nullptr, d_scr, B, int(QWEN2_HIDDEN_SIZE), hdr.rms_norm_eps);

                if (L.is_mxfp8 != 0u) {
                    fp16split_b16_coalesced_sm86<false, ROT_MODE><<<QWEN2_HIDDEN_SIZE >> 5, 128, 0, st>>>(
                        d_scr, d_xhi_T, d_xlo_T, B, int(QWEN2_HIDDEN_SIZE));
                    const int nblks = (QWEN2_Q_DIM + 63) / 64 + 2 * ((QWEN2_KV_DIM + 63) / 64);
                    gemm_b16_hmma_64x16_k64_mxfp8_qkv_sm86<<<nblks, 128, 0, st>>>(
                        d_xhi_T, d_xlo_T,
                        d_mx_u4 + lq.group_offset * 2ULL, d_mx_sc_ecc + lq.group_offset, int(QWEN2_Q_DIM), d_tmp1,
                        d_mx_u4 + lk.group_offset * 2ULL, d_mx_sc_ecc + lk.group_offset, int(QWEN2_KV_DIM), d_tmp2,
                        d_mx_u4 + lv.group_offset * 2ULL, d_mx_sc_ecc + lv.group_offset, int(QWEN2_KV_DIM), d_tmp3,
                        d_can, B, int(QWEN2_HIDDEN_SIZE));
                } else {
                    fp16split_b16_coalesced_sm86<true, ROT_MODE><<<QWEN2_HIDDEN_SIZE >> 5, 128, 0, st>>>(
                        d_scr, d_xhi_T, d_xlo_T, B, int(QWEN2_HIDDEN_SIZE));
                    const int nblks = (QWEN2_Q_DIM + 63) / 64 + 2 * ((QWEN2_KV_DIM + 63) / 64);
                    gemm_b16_hmma_64x16_k64_qkv_sm86<<<nblks, 128, 0, st>>>(
                        d_xhi_T, d_xlo_T,
                        d_u1_u4 + lq.group_offset, d_u1_sc_ecc + lq.group_offset, int(QWEN2_Q_DIM), d_tmp1,
                        d_u1_u4 + lk.group_offset, d_u1_sc_ecc + lk.group_offset, int(QWEN2_KV_DIM), d_tmp2,
                        d_u1_u4 + lv.group_offset, d_u1_sc_ecc + lv.group_offset, int(QWEN2_KV_DIM), d_tmp3,
                        d_can, B, int(QWEN2_HIDDEN_SIZE));
                }

                if constexpr (KV_CODEC == 0) {
                    qkv_bias_rope_kv_write_sm86<<<dim3(QWEN2_NUM_ATTN_HEADS + QWEN2_NUM_KV_HEADS, B), 128, 0, st>>>(
                        d_tmp1, d_tmp2, d_tmp3, bq, bk, bv, d_inv_freq, d_k_slots[l], d_v_slots[l],
                        d_pos, d_can, B, int(QWEN2_NUM_ATTN_HEADS), int(QWEN2_NUM_KV_HEADS), int(QWEN2_HEAD_DIM), slot_t_cap);
                    attention_kv_split_qwen2_sm86<1><<<dim3(QWEN2_NUM_ATTN_HEADS, B), 128, 0, st>>>(
                        d_tmp1, d_k_slots[l], d_v_slots[l], d_tmp2, nullptr, nullptr, d_pos, d_can, B,
                        int(QWEN2_NUM_ATTN_HEADS), int(QWEN2_NUM_KV_HEADS), int(QWEN2_HEAD_DIM), slot_t_cap);
                } else {
                    qkv_bias_rope_kv_write_v3_sm86<KV_CODEC><<<dim3(QWEN2_NUM_ATTN_HEADS + 2 * QWEN2_NUM_KV_HEADS, B), 128, 0, st>>>(
                        d_tmp1, d_tmp2, d_tmp3, bq, bv, d_inv_freq,
                        static_cast<uint8_t*>(d_k_slots[l]), static_cast<uint8_t*>(d_v_slots[l]),
                        d_pos, d_can, B, int(QWEN2_NUM_ATTN_HEADS), int(QWEN2_NUM_KV_HEADS), l, slot_t_cap);
                    attention_kv_v3_split_sm86<1, KV_CODEC><<<dim3(QWEN2_NUM_ATTN_HEADS, B), 128, 0, st>>>(
                        d_tmp1, static_cast<const uint8_t*>(d_k_slots[l]), static_cast<const uint8_t*>(d_v_slots[l]),
                        bk, d_inv_freq, d_tmp2, nullptr, nullptr, d_pos, d_can, B,
                        int(QWEN2_NUM_ATTN_HEADS), int(QWEN2_NUM_KV_HEADS), l, slot_t_cap);
                }

                if (L.is_mxfp8 != 0u) {
                    fp16split_b16_coalesced_sm86<false, ROT_MODE><<<QWEN2_Q_DIM >> 5, 128, 0, st>>>(
                        d_tmp2, d_xhi_T, d_xlo_T, B, int(QWEN2_Q_DIM));
                    gemm_b16_hmma_64x16_k64_mxfp8_sk_sm86<4><<<dim3(QWEN2_HIDDEN_SIZE / 64, 4), 128, 0, st>>>(
                        d_xhi_T, d_xlo_T, d_mx_u4 + lo.group_offset * 2ULL, d_mx_sc_ecc + lo.group_offset,
                        d_tmp1, d_can, B, int(QWEN2_HIDDEN_SIZE), int(QWEN2_Q_DIM));
                    norm_b16_smem_stageA_sm86<<<B, 128, 0, st>>>(
                        d_tmp1, 4, d_hid, d_norms_biases + L.off_pa_nw, d_hid, d_scr, B, int(QWEN2_HIDDEN_SIZE), hdr.rms_norm_eps);
                    fp16split_b16_coalesced_sm86<false, ROT_MODE><<<QWEN2_HIDDEN_SIZE >> 5, 128, 0, st>>>(
                        d_scr, d_xhi_T, d_xlo_T, B, int(QWEN2_HIDDEN_SIZE));
                    gemm_b16_hmma_64x16_k64_mxfp8_pair_sm86<<<(QWEN2_INTERM_SIZE / 64) * 2, 128, 0, st>>>(
                        d_xhi_T, d_xlo_T,
                        d_mx_u4 + lg.group_offset * 2ULL, d_mx_sc_ecc + lg.group_offset, d_tmp2,
                        d_mx_u4 + lu.group_offset * 2ULL, d_mx_sc_ecc + lu.group_offset, d_tmp3,
                        d_can, B, int(QWEN2_INTERM_SIZE), int(QWEN2_HIDDEN_SIZE));
                    fused_swiglu_b16_rot_fp16split_sm86<false, ROT_MODE><<<QWEN2_INTERM_SIZE >> 5, 128, 0, st>>>(
                        d_tmp2, d_tmp3, d_xhi_T, d_xlo_T, B, int(QWEN2_INTERM_SIZE));
                    gemm_b16_hmma_64x16_k64_mxfp8_sk_sm86<4><<<dim3(QWEN2_HIDDEN_SIZE / 64, 4), 128, 0, st>>>(
                        d_xhi_T, d_xlo_T, d_mx_u4 + ld.group_offset * 2ULL, d_mx_sc_ecc + ld.group_offset,
                        d_tmp1, d_can, B, int(QWEN2_HIDDEN_SIZE), int(QWEN2_INTERM_SIZE));
                } else {
                    fp16split_b16_coalesced_sm86<true, ROT_MODE><<<QWEN2_Q_DIM >> 5, 128, 0, st>>>(
                        d_tmp2, d_xhi_T, d_xlo_T, B, int(QWEN2_Q_DIM));
                    gemm_b16_hmma_64x16_k64_sk_sm86<4><<<dim3(QWEN2_HIDDEN_SIZE / 64, 4), 128, 0, st>>>(
                        d_xhi_T, d_xlo_T, d_u1_u4 + lo.group_offset, d_u1_sc_ecc + lo.group_offset,
                        d_tmp1, d_can, B, int(QWEN2_HIDDEN_SIZE), int(QWEN2_Q_DIM));
                    norm_b16_smem_stageA_sm86<<<B, 128, 0, st>>>(
                        d_tmp1, 4, d_hid, d_norms_biases + L.off_pa_nw, d_hid, d_scr, B, int(QWEN2_HIDDEN_SIZE), hdr.rms_norm_eps);
                    fp16split_b16_coalesced_sm86<true, ROT_MODE><<<QWEN2_HIDDEN_SIZE >> 5, 128, 0, st>>>(
                        d_scr, d_xhi_T, d_xlo_T, B, int(QWEN2_HIDDEN_SIZE));
                    gemm_b16_hmma_64x16_k64_pair_sm86<<<(QWEN2_INTERM_SIZE / 64) * 2, 128, 0, st>>>(
                        d_xhi_T, d_xlo_T,
                        d_u1_u4 + lg.group_offset, d_u1_sc_ecc + lg.group_offset, d_tmp2,
                        d_u1_u4 + lu.group_offset, d_u1_sc_ecc + lu.group_offset, d_tmp3,
                        d_can, B, int(QWEN2_INTERM_SIZE), int(QWEN2_HIDDEN_SIZE));
                    fused_swiglu_b16_rot_fp16split_sm86<true, ROT_MODE><<<QWEN2_INTERM_SIZE >> 5, 128, 0, st>>>(
                        d_tmp2, d_tmp3, d_xhi_T, d_xlo_T, B, int(QWEN2_INTERM_SIZE));
                    gemm_b16_hmma_64x16_k64_sk_sm86<4><<<dim3(QWEN2_HIDDEN_SIZE / 64, 4), 128, 0, st>>>(
                        d_xhi_T, d_xlo_T, d_u1_u4 + ld.group_offset, d_u1_sc_ecc + ld.group_offset,
                        d_tmp1, d_can, B, int(QWEN2_HIDDEN_SIZE), int(QWEN2_INTERM_SIZE));
                }
                prev_n_sp = 4;
                prev_active = 1;
            }
        }

        // Final RMSNorm + tied U-1 lm_head + on-device Murmur3-fmix32 IRIS + pre-commit poison zero-logits
        if (B <= 1) {
            stageA_norm_res_v2_sm86<<<1, 256, 0, st>>>(
                d_tmp1, prev_n_sp, d_hid, d_norms_biases + final_norm_off,
                d_hid, d_scr, int(QWEN2_HIDDEN_SIZE), hdr.rms_norm_eps);
            if (compute_logits) {
                stageB_parallel_rot_q22_sm86<ROT_MODE><<<(QWEN2_HIDDEN_SIZE >> 5) / 4, 128, 0, st>>>(
                    d_scr, d_xhm, d_xlo, d_xsc, d_xsq, 1, int(QWEN2_HIDDEN_SIZE));
                gemv_b1_dp4a22_2row_smem_sk_sm86<8, 1, 48><<<(QWEN2_VOCAB_SIZE + 31) / 32, 128, 0, st>>>(
                    d_xhm, d_xlo, d_xsc, d_xsq, d_u1_u4 + lm.group_offset, d_u1_sc_ecc + lm.group_offset,
                    d_logits, d_can, int(QWEN2_VOCAB_SIZE), int(QWEN2_HIDDEN_SIZE));
            }
        } else {
            norm_b16_smem_stageA_sm86<<<B, 128, 0, st>>>(
                d_tmp1, prev_n_sp, d_hid, d_norms_biases + final_norm_off,
                d_hid, d_scr, B, int(QWEN2_HIDDEN_SIZE), hdr.rms_norm_eps);
            if (compute_logits) {
                fp16split_b16_coalesced_sm86<true, ROT_MODE><<<QWEN2_HIDDEN_SIZE >> 5, 128, 0, st>>>(
                    d_scr, d_xhi_T, d_xlo_T, B, int(QWEN2_HIDDEN_SIZE));
                gemm_b16_hmma_64x16_k64_sk_sm86<1><<<(QWEN2_VOCAB_SIZE + 63) / 64, 128, 0, st>>>(
                    d_xhi_T, d_xlo_T, d_u1_u4 + lm.group_offset, d_u1_sc_ecc + lm.group_offset,
                    d_logits, d_can, B, int(QWEN2_VOCAB_SIZE), int(QWEN2_HIDDEN_SIZE));
            }
        }

        iris_canary_finalize_fmix32_sm86<<<1, 256, 0, st>>>(
            d_iris_segs, n_iris_segs, d_hid, B, int(QWEN2_HIDDEN_SIZE), exp_iris, check_iris, d_can);
        if (compute_logits) {
            zero_logits_on_poison_sm86<<<64, 256, 0, st>>>(d_logits, d_can, B * int(QWEN2_VOCAB_SIZE));
        }
    }

    void emit_step_dyn(
        cudaStream_t st, int rot_mode, KVMode mode, int B, int use_split_t, int compute_logits, uint32_t exp_iris, int check_iris
    ) {
        if (rot_mode == 0) {
            emit_step<0, 0>(st, B, use_split_t, compute_logits, exp_iris, check_iris);
            return;
        }
        switch (mode) {
            case KVMode::BF16: emit_step<1, 0>(st, B, use_split_t, compute_logits, exp_iris, check_iris); break;
            case KVMode::HAD163_3B3B: emit_step<1, 1>(st, B, use_split_t, compute_logits, exp_iris, check_iris); break;
            case KVMode::HAD163_3B2B: emit_step<1, 2>(st, B, use_split_t, compute_logits, exp_iris, check_iris); break;
            case KVMode::V720_64B: emit_step<1, 3>(st, B, use_split_t, compute_logits, exp_iris, check_iris); break;
        }
    }
};

static KVMode parse_kv_mode_str(const std::string& s) {
    if (s == "bf16") return KVMode::BF16;
    if (s == "3b3b" || s == "h8_had163_k3v3") return KVMode::HAD163_3B3B;
    if (s == "3b2b" || s == "h8_had163_k3v2") return KVMode::HAD163_3B2B;
    if (s == "v720" || s == "v720_64b") return KVMode::V720_64B;
    std::fprintf(stderr, "Unknown --kv-mode: %s (expected bf16|3b3b|3b2b|v720)\n", s.c_str());
    std::exit(2);
}

struct BenchConfig {
    bool cpu_selftest = false;
    bool gpu_selftest = false;
    bool verify_only = false;
    std::string run_slqw;
    std::string out_json;
    std::string dump_logits;
    std::string prompt_ids;
    std::string eval_nll_bin;
    std::string eval_lens_bin;
    std::string eval_last_logits;
    KVMode kv_mode = KVMode::HAD163_3B3B;
    int eval_b = 16;
    int eval_t = 64;
    int rot_mode = 1;
    int dump_b = 1;
};

static std::vector<int32_t> parse_csv_ints(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

static bool parse_args(int argc, char** argv, BenchConfig& c) {
    auto need = [&](int& i, const char* flag) -> std::string {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "Missing value for %s\n", flag);
            std::exit(2);
        }
        return std::string(argv[++i]);
    };
    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        if (a == "--cpu-selftest") c.cpu_selftest = true;
        else if (a == "--gpu-selftest") c.gpu_selftest = true;
        else if (a == "--verify") c.verify_only = true;
        else if (a == "--run-slqw") c.run_slqw = need(i, "--run-slqw");
        else if (a == "--out-json") c.out_json = need(i, "--out-json");
        else if (a == "--dump-logits") c.dump_logits = need(i, "--dump-logits");
        else if (a == "--prompt-ids") c.prompt_ids = need(i, "--prompt-ids");
        else if (a == "--eval-nll") c.eval_nll_bin = need(i, "--eval-nll");
        else if (a == "--eval-lens") c.eval_lens_bin = need(i, "--eval-lens");
        else if (a == "--eval-last-logits") c.eval_last_logits = need(i, "--eval-last-logits");
        else if (a == "--eval-b") c.eval_b = std::stoi(need(i, "--eval-b"));
        else if (a == "--eval-t") c.eval_t = std::stoi(need(i, "--eval-t"));
        else if (a == "--rot-mode") c.rot_mode = std::stoi(need(i, "--rot-mode"));
        else if (a == "--dump-b") c.dump_b = std::stoi(need(i, "--dump-b"));
        else if (a == "--kv-mode") c.kv_mode = parse_kv_mode_str(need(i, "--kv-mode"));
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return false;
        }
    }
    return true;
}

struct GraphPerf {
    double med_ms = 0.0;
    double toks = 0.0;
    double nvml_window_toks = 0.0;
    double avg_power_w = 0.0;
    double min_power_w = 0.0;
    double peak_power_w = 0.0;
    double energy_j_per_tok = 0.0;
    double energy_tok_per_j = 0.0;
    double energy_wh_run = 0.0;
    double temp_mean_c = 0.0;
    double peak_temp_c = 0.0;
    double nvml_hz = 0.0;
    uint32_t nvml_samples = 0u;
    uint64_t throttle_mask = 0ULL;
    uint64_t unknown_bits = 0ULL;
    bool telemetry_complete = false;
};

}  // namespace siliqwen3

int main(int argc, char** argv) {
    using namespace siliqwen3;
    BenchConfig cfg{};
    if (!parse_args(argc, argv, cfg)) return 2;

    if (cfg.cpu_selftest) {
        return run_cpu_selftest();
    }

    GpuSelftestStats st_stats{};
    if (cfg.gpu_selftest) {
        return run_gpu_selftest(st_stats);
    }

    if (cfg.run_slqw.empty()) {
        std::fprintf(stderr, "Usage: --cpu-selftest | --gpu-selftest | --run-slqw <path> [--verify] ...\n");
        return 2;
    }

    if (cfg.verify_only) {
        int fd = -1;
        struct stat st{};
        if (!open_regular_nofollow_strict(cfg.run_slqw, fd, st)) return 2;
        SlqwRuntimeHeader hdr{};
        if (!read_exact_fd(fd, &hdr, sizeof(hdr))) { ::close(fd); return 2; }
        if (!validate_slqw_header_and_sizes(hdr, static_cast<uint64_t>(st.st_size))) {
            ::close(fd);
            return 2;
        }
        // Stream-verify FULL payload CRC-32 BEFORE allocating descriptor vectors!
        {
            std::vector<uint8_t> buf(1 << 20);
            uint32_t pcrc = 0u;
            uint64_t rem = hdr.total_payload_bytes;
            while (rem > 0ULL) {
                const size_t want = static_cast<size_t>(std::min<uint64_t>(rem, buf.size()));
                if (!read_exact_fd(fd, buf.data(), want)) { ::close(fd); return 2; }
                pcrc = crc32_ieee_cpu(buf.data(), want, pcrc);
                rem -= want;
            }
            if (pcrc != hdr.total_payload_crc32) {
                std::fprintf(stderr, "FAIL: --verify payload CRC-32 mismatch calc=0x%08x hdr=0x%08x\n",
                             pcrc, hdr.total_payload_crc32);
                ::close(fd);
                return 2;
            }
            if (::lseek(fd, 128, SEEK_SET) != 128) { ::close(fd); return 2; }
        }
        std::vector<SlqwRuntimeLinearDesc> linears(hdr.num_linears);
        std::vector<SlqwRuntimeLayerDesc> layers(hdr.num_layers);
        std::vector<float> inv_freq(QWEN2_HEAD_DIM / 2u);
        if (!read_exact_fd(fd, linears.data(), linears.size() * sizeof(SlqwRuntimeLinearDesc)) ||
            !read_exact_fd(fd, layers.data(), layers.size() * sizeof(SlqwRuntimeLayerDesc)) ||
            !read_exact_fd(fd, inv_freq.data(), inv_freq.size() * sizeof(float)) ||
            !verify_post_read_stat(fd, st)) {
            ::close(fd);
            return 2;
        }
        ::close(fd);
        if (!validate_slqw_metadata_descriptors(hdr, linears, layers, inv_freq)) return 2;
        std::printf("SLQW_VERIFY_PASS magic=0x%08x ver=%u bytes=%llu crc32=0x%08x step_iris=0x%08x full_iris=0x%08x\n",
                    hdr.magic, hdr.version, static_cast<unsigned long long>(st.st_size),
                    hdr.total_payload_crc32, hdr.iris_step_device_fmix32, hdr.iris_full_device_fmix32);
        return 0;
    }

    if (run_gpu_selftest(st_stats) != 0) return 1;

    Qwen2SlqwModel model;
    const int init_kv_cap = (!cfg.dump_logits.empty() || !cfg.eval_nll_bin.empty()) ? 256 : 2048;
    const KVMode init_kv_mode = (!cfg.dump_logits.empty() || !cfg.eval_nll_bin.empty()) ? cfg.kv_mode : KVMode::HAD163_3B3B;
    if (!model.load(cfg.run_slqw, init_kv_cap, 16u, init_kv_mode)) return 2;

    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreate(&st));
    const int rot_mode = cfg.rot_mode;

    uint64_t live_sec_cnt_sum = 0ULL;
    uint64_t live_ded_cnt_sum = 0ULL;
    uint64_t live_poisoned_sum = 0ULL;
    uint64_t live_iris_mismatch_sum = 0ULL;
    uint64_t live_bos_sum = 0ULL;
    uint32_t last_step_ctr_obs = 0u;
    bool last_checksum_ok = true;

    auto verify_canary = [&](const char* label, uint32_t exp_iris, bool check_iris, bool strict_zero_sec = true) {
        HoloSphereRazorCanary64 hcan{};
        CUDA_CHECK(cudaMemcpy(&hcan, model.d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
        live_sec_cnt_sum += uint64_t(hcan.sec_cnt);
        live_ded_cnt_sum += uint64_t(hcan.ded_cnt);
        live_poisoned_sum += uint64_t(hcan.poisoned);
        live_iris_mismatch_sum += uint64_t(hcan.iris_mismatch_count_u32);
        live_bos_sum += uint64_t(hcan.bos_violations);
        last_step_ctr_obs = hcan.step_ctr;
        if (hcan.checksum != compute_canary_checksum(hcan)) last_checksum_ok = false;
        const WatchdogAction act = evaluate_canary_watchdog(hcan, exp_iris, check_iris);
        if (act != WatchdogAction::CONTINUE || (strict_zero_sec && hcan.sec_cnt != 0u)) {
            std::fprintf(stderr, "FAIL watchdog [%s]: sec=%u ded=%u pois=%u bos=%u mis=%u rt=0x%08x exp=0x%08x step=%u chk_ok=%d\n",
                         label, hcan.sec_cnt, hcan.ded_cnt, hcan.poisoned, hcan.bos_violations,
                         hcan.iris_mismatch_count_u32, hcan.iris_runtime_digest_u32, exp_iris,
                         hcan.step_ctr, int(hcan.checksum == compute_canary_checksum(hcan)));
            std::exit(3);
        }
    };

    auto verify_full_iris_gpu = [&](const char* label) {
        CUDA_CHECK(cudaMemset(model.d_can, 0, sizeof(HoloSphereRazorCanary64)));
        iris_full_reset_sm86<<<1, 1, 0, st>>>(model.d_can);
        iris_full_accum_sm86<<<136, 256, 0, st>>>(model.d_iris_full_segs, model.n_iris_full_segs, model.d_can);
        iris_full_finalize_sm86<<<1, 128, 0, st>>>(model.hdr.iris_full_device_fmix32, 1, model.d_can);
        CUDA_CHECK(cudaStreamSynchronize(st));
        verify_canary(label, model.hdr.iris_full_device_fmix32, true, true);
    };

    if (!cfg.eval_nll_bin.empty()) {
        if (cfg.eval_lens_bin.empty() || cfg.eval_b < 1 || cfg.eval_b > 16 || cfg.eval_t < 2 || cfg.eval_t > init_kv_cap) {
            std::fprintf(stderr, "FAIL: invalid --eval-nll params B=%d T=%d\n", cfg.eval_b, cfg.eval_t);
            return 2;
        }
        const int B = cfg.eval_b, T = cfg.eval_t;
        std::vector<int32_t> tok_mat(static_cast<size_t>(B) * static_cast<size_t>(T), 0);
        std::vector<int32_t> vlens(static_cast<size_t>(B), 0);
        {
            int fdt = -1, fdl = -1;
            struct stat stt{}, stl{};
            if (!open_regular_nofollow_strict(cfg.eval_nll_bin, fdt, stt, 8)) return 2;
            if (!open_regular_nofollow_strict(cfg.eval_lens_bin, fdl, stl, 4)) { ::close(fdt); return 2; }
            const size_t exp_t_bytes = tok_mat.size() * sizeof(int32_t);
            const size_t exp_l_bytes = vlens.size() * sizeof(int32_t);
            if (static_cast<size_t>(stt.st_size) != exp_t_bytes || static_cast<size_t>(stl.st_size) != exp_l_bytes ||
                !read_exact_fd(fdt, tok_mat.data(), exp_t_bytes) ||
                !read_exact_fd(fdl, vlens.data(), exp_l_bytes) ||
                !verify_post_read_stat(fdt, stt) || !verify_post_read_stat(fdl, stl)) {
                ::close(fdt); ::close(fdl);
                return 2;
            }
            ::close(fdt); ::close(fdl);
        }
        double loss_sum = 0.0;
        uint64_t target_tokens = 0ULL;
        std::vector<float> hlog(size_t(B) * QWEN2_VOCAB_SIZE);
        std::vector<float> last_step_logits;
        CUDA_CHECK(cudaMemset(model.d_p5, 0, model.p5_bytes));
        CUDA_CHECK(cudaMemset(model.d_hid, 0, size_t(B) * QWEN2_HIDDEN_SIZE * sizeof(float)));
        CUDA_CHECK(cudaMemset(model.d_can, 0, sizeof(HoloSphereRazorCanary64)));
        for (int t = 0; t < T - 1; ++t) {
            std::vector<int32_t> hpos(B, t), htok(B);
            for (int b = 0; b < B; ++b) htok[b] = tok_mat[size_t(b) * size_t(T) + size_t(t)];
            CUDA_CHECK(cudaMemcpy(model.d_pos, hpos.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(model.d_tok_ids, htok.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
            model.emit_step_dyn(st, rot_mode, cfg.kv_mode, B, (B == 1) ? 1 : 0, 1, model.hdr.iris_step_device_fmix32, 1);
            CUDA_CHECK(cudaStreamSynchronize(st));
            CUDA_CHECK(cudaMemcpy(hlog.data(), model.d_logits, hlog.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int b = 0; b < B; ++b) {
                if (t + 1 < vlens[b]) {
                    const int tgt = tok_mat[size_t(b) * size_t(T) + size_t(t + 1)];
                    if (tgt < 0 || tgt >= int(QWEN2_VOCAB_SIZE)) return 2;
                    const float* row = hlog.data() + size_t(b) * QWEN2_VOCAB_SIZE;
                    double mx = -1e30;
                    for (size_t v = 0; v < QWEN2_VOCAB_SIZE; ++v) mx = std::max(mx, double(row[v]));
                    double sum_e = 0.0;
                    for (size_t v = 0; v < QWEN2_VOCAB_SIZE; ++v) sum_e += std::exp(double(row[v]) - mx);
                    const double lsm = (double(row[tgt]) - mx) - std::log(sum_e);
                    loss_sum -= lsm;
                    ++target_tokens;
                }
            }
            if (t == T - 2) last_step_logits = hlog;
        }
        verify_canary("eval_nll", model.hdr.iris_step_device_fmix32, true, true);
        if (!cfg.eval_last_logits.empty()) {
            std::ofstream flg(cfg.eval_last_logits, std::ios::binary);
            flg.write(reinterpret_cast<const char*>(last_step_logits.data()), last_step_logits.size() * sizeof(float));
        }
        const double mean_nll = (target_tokens > 0ULL) ? (loss_sum / double(target_tokens)) : 0.0;
        std::ostringstream njs;
        njs.setf(std::ios::fixed);
        njs.precision(9);
        njs << "{\n"
            << "  \"nll\": " << mean_nll << ",\n"
            << "  \"ppl\": " << std::exp(mean_nll) << ",\n"
            << "  \"target_tokens\": " << target_tokens << ",\n"
            << "  \"step_ctr\": " << last_step_ctr_obs << "\n"
            << "}\n";
        if (!cfg.out_json.empty()) {
            std::ofstream oj(cfg.out_json);
            oj << njs.str();
        } else {
            std::cout << njs.str();
        }
        model.free_all();
        CUDA_CHECK(cudaStreamDestroy(st));
        return 0;
    }

    if (!cfg.dump_logits.empty()) {
        std::vector<int32_t> pids = parse_csv_ints(cfg.prompt_ids);
        if (pids.empty() || uint32_t(pids[0]) != QWEN2_BOS_TOKEN_ID) {
            std::fprintf(stderr, "FAIL: prompt_ids must start with BOS=%u\n", QWEN2_BOS_TOKEN_ID);
            return 2;
        }
        const int B = (cfg.dump_b == 16) ? 16 : 1;
        const int T = int(pids.size());
        std::vector<float> out_logits(size_t(B) * size_t(T) * QWEN2_VOCAB_SIZE);
        CUDA_CHECK(cudaMemset(model.d_can, 0, sizeof(HoloSphereRazorCanary64)));
        for (int t = 0; t < T; ++t) {
            std::vector<int32_t> hpos(B, t), htok(B, pids[t]);
            CUDA_CHECK(cudaMemcpy(model.d_pos, hpos.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(model.d_tok_ids, htok.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
            model.emit_step_dyn(st, rot_mode, cfg.kv_mode, B, (B == 1) ? 1 : 0, 1, model.hdr.iris_step_device_fmix32, 1);
            CUDA_CHECK(cudaStreamSynchronize(st));
            CUDA_CHECK(cudaMemcpy(out_logits.data() + size_t(t) * size_t(B) * QWEN2_VOCAB_SIZE,
                                  model.d_logits, size_t(B) * QWEN2_VOCAB_SIZE * sizeof(float), cudaMemcpyDeviceToHost));
        }
        verify_canary("dump_logits", model.hdr.iris_step_device_fmix32, true, true);

        // Real loaded-model pre-commit DED rollback verification across arbitrary B (1 or 16) & t!
        if (T >= 2) {
            CUDA_CHECK(cudaMemset(model.d_p5, 0, model.p5_bytes));
            CUDA_CHECK(cudaMemset(model.d_hid, 0, size_t(B) * QWEN2_HIDDEN_SIZE * sizeof(float)));
            CUDA_CHECK(cudaMemset(model.d_can, 0, sizeof(HoloSphereRazorCanary64)));
            for (int t = 0; t < T - 1; ++t) {
                std::vector<int32_t> hpos(B, t), htok(B, pids[t]);
                CUDA_CHECK(cudaMemcpy(model.d_pos, hpos.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(model.d_tok_ids, htok.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
                model.emit_step_dyn(st, rot_mode, cfg.kv_mode, B, (B == 1) ? 1 : 0, 1, model.hdr.iris_step_device_fmix32, 1);
            }
            std::vector<int32_t> hpos_last(B, T - 1), htok_last(B, pids[T - 1]);
            CUDA_CHECK(cudaMemcpy(model.d_pos, hpos_last.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(model.d_tok_ids, htok_last.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaStreamSynchronize(st));
            model.snapshot_state(st, B);
            CUDA_CHECK(cudaStreamSynchronize(st));

            std::vector<float> snap_hid(size_t(B) * QWEN2_HIDDEN_SIZE);
            CUDA_CHECK(cudaMemcpy(snap_hid.data(), model.d_hid, snap_hid.size() * sizeof(float), cudaMemcpyDeviceToHost));

            // Inject 2-bit DED fault into L1 q_proj
            const auto& l1q = model.linears[model.layers[1].lin_q];
            uint4 orig_w{}, bad_w{};
            CUDA_CHECK(cudaMemcpy(&orig_w, model.d_u1_u4 + l1q.group_offset, sizeof(uint4), cudaMemcpyDeviceToHost));
            bad_w = orig_w;
            bad_w.x ^= 0x00100004u;
            CUDA_CHECK(cudaMemcpy(model.d_u1_u4 + l1q.group_offset, &bad_w, sizeof(uint4), cudaMemcpyHostToDevice));

            model.emit_step_dyn(st, rot_mode, cfg.kv_mode, B, (B == 1) ? 1 : 0, 1, model.hdr.iris_step_device_fmix32, 1);
            CUDA_CHECK(cudaStreamSynchronize(st));

            HoloSphereRazorCanary64 hcan{};
            std::vector<float> ded_lg(size_t(B) * QWEN2_VOCAB_SIZE, -1.0f);
            CUDA_CHECK(cudaMemcpy(&hcan, model.d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ded_lg.data(), model.d_logits, ded_lg.size() * sizeof(float), cudaMemcpyDeviceToHost));
            double mz = 0.0;
            for (float v : ded_lg) mz = std::max(mz, std::fabs(double(v)));

            // Rollback before host commit & restore weight word
            model.rollback_state(st, B);
            CUDA_CHECK(cudaMemcpy(model.d_u1_u4 + l1q.group_offset, &orig_w, sizeof(uint4), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaStreamSynchronize(st));

            std::vector<float> rb_hid(size_t(B) * QWEN2_HIDDEN_SIZE);
            CUDA_CHECK(cudaMemcpy(rb_hid.data(), model.d_hid, rb_hid.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const bool rb_exact = (std::memcmp(snap_hid.data(), rb_hid.data(), snap_hid.size() * sizeof(float)) == 0);
            if (hcan.ded_cnt == 0u || hcan.poisoned == 0u || mz != 0.0 || !rb_exact) {
                std::fprintf(stderr, "FAIL real DED rollback B=%d ded=%u pois=%u mz=%.3e rb=%d\n",
                             B, hcan.ded_cnt, hcan.poisoned, mz, int(rb_exact));
                return 3;
            }

            // Clean continuation must match last-step logits bit-for-bit!
            model.emit_step_dyn(st, rot_mode, cfg.kv_mode, B, (B == 1) ? 1 : 0, 1, model.hdr.iris_step_device_fmix32, 1);
            CUDA_CHECK(cudaStreamSynchronize(st));
            verify_canary("dump_post_rb", model.hdr.iris_step_device_fmix32, true, true);
            std::vector<float> cont_lg(size_t(B) * QWEN2_VOCAB_SIZE);
            CUDA_CHECK(cudaMemcpy(cont_lg.data(), model.d_logits, cont_lg.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const float* ref_last = out_logits.data() + size_t(T - 1) * size_t(B) * QWEN2_VOCAB_SIZE;
            double cont_diff = 0.0;
            for (size_t j = 0; j < cont_lg.size(); ++j) cont_diff = std::max(cont_diff, std::fabs(double(cont_lg[j]) - double(ref_last[j])));
            if (cont_diff != 0.0) {
                std::fprintf(stderr, "FAIL post-rollback continuation B=%d diff=%.3e\n", B, cont_diff);
                return 3;
            }
        }

        std::ofstream fout(cfg.dump_logits, std::ios::binary);
        fout.write(reinterpret_cast<const char*>(out_logits.data()), out_logits.size() * sizeof(float));
        fout.close();
        model.free_all();
        CUDA_CHECK(cudaStreamDestroy(st));
        return 0;
    }

    NvmlSampler100Hz nvml;
    if (!nvml.init(0)) {
        std::fprintf(stderr, "FATAL: NVML init failed\n");
        return 3;
    }

    auto run_graph_bench = [&](const char* arm_name, KVMode mode, int B, int T_ctx, int split_t, int iters, double nvml_target_s) -> GraphPerf {
        std::vector<int32_t> hpos(B, T_ctx - 1), htok(B, int32_t(QWEN2_BOS_TOKEN_ID) + 1);
        if (T_ctx - 1 == 0) std::fill(htok.begin(), htok.end(), int32_t(QWEN2_BOS_TOKEN_ID));
        CUDA_CHECK(cudaMemcpy(model.d_pos, hpos.data(), B * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(model.d_tok_ids, htok.data(), B * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(model.d_can, 0, sizeof(HoloSphereRazorCanary64)));

        // Single reference pass with check_iris=1 anchored strictly to header iris_step_device_fmix32!
        model.emit_step_dyn(st, rot_mode, mode, B, split_t, 1, model.hdr.iris_step_device_fmix32, 1);
        CUDA_CHECK(cudaStreamSynchronize(st));
        verify_canary((std::string(arm_name) + "_ref").c_str(), model.hdr.iris_step_device_fmix32, true, true);

        cudaGraph_t graph; cudaGraphExec_t exec;
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        model.emit_step_dyn(st, rot_mode, mode, B, split_t, 1, model.hdr.iris_step_device_fmix32, 1);
        CUDA_CHECK(cudaStreamEndCapture(st, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));

        const int n_warm = (B == 1) ? 24 : 8;
        for (int w = 0; w < n_warm; ++w) CUDA_CHECK(cudaGraphLaunch(exec, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        verify_canary((std::string(arm_name) + "_warm").c_str(), model.hdr.iris_step_device_fmix32, true, true);

        cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
        std::vector<double> ms_list;
        const int reps = 11;
        for (int r = 0; r < reps; ++r) {
            CUDA_CHECK(cudaEventRecord(e0, st));
            for (int i = 0; i < iters; ++i) CUDA_CHECK(cudaGraphLaunch(exec, st));
            CUDA_CHECK(cudaEventRecord(e1, st)); CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            ms_list.push_back(double(ms) / double(iters));
        }
        std::sort(ms_list.begin(), ms_list.end());
        GraphPerf p{};
        p.med_ms = ms_list[ms_list.size() / 2];
        p.toks = (1000.0 * double(B)) / p.med_ms;

        if (nvml_target_s > 0.0) {
            const int steps_nvml = std::max(32, int(std::ceil(nvml_target_s / (p.med_ms * 1.0e-3))));
            CUDA_CHECK(cudaStreamSynchronize(st));
            if (!nvml.start()) std::exit(3);
            for (int s = 0; s < steps_nvml; ++s) CUDA_CHECK(cudaGraphLaunch(exec, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            NvmlSampleWindow nw = nvml.stop();
            if (!nw.valid || !nw.telemetry_complete || nw.sample_count < 10u || nw.effective_hz < 95.0 || nw.unknown_bits != 0ULL) {
                std::fprintf(stderr, "FATAL: NVML invalid on %s (samples=%u hz=%.1f unk=0x%llx)\n",
                             arm_name, nw.sample_count, nw.effective_hz, static_cast<unsigned long long>(nw.unknown_bits));
                std::exit(3);
            }
            const double total_toks = double(steps_nvml) * double(B);
            p.nvml_window_toks = total_toks / nw.duration_s;
            p.avg_power_w = nw.avg_power_w;
            p.min_power_w = nw.min_power_w;
            p.peak_power_w = nw.peak_power_w;
            p.energy_j_per_tok = nw.energy_j / total_toks;
            p.energy_tok_per_j = total_toks / nw.energy_j;
            p.energy_wh_run = nw.energy_wh;
            p.temp_mean_c = nw.temp_mean_c;
            p.peak_temp_c = nw.temp_max_c;
            p.nvml_hz = nw.effective_hz;
            p.nvml_samples = nw.sample_count;
            p.throttle_mask = nw.throttle_mask;
            p.unknown_bits = nw.unknown_bits;
            p.telemetry_complete = nw.telemetry_complete;
        }
        verify_canary((std::string(arm_name) + "_final").c_str(), model.hdr.iris_step_device_fmix32, true, true);
        CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
        CUDA_CHECK(cudaGraphExecDestroy(exec)); CUDA_CHECK(cudaGraphDestroy(graph));
        return p;
    };

    // Matched symmetric 100 Hz NVML runs across BF16, 3b3b (default), 3b2b, & V720-64B
    model.reconfigure_kv_arena(KVMode::BF16, 2048, 16u);
    GraphPerf p_bf16_b1_t128  = run_graph_bench("bf16_b1_t128",   KVMode::BF16, 1, 128, 1, 8, 1.5);
    GraphPerf p_bf16_b16_t128 = run_graph_bench("bf16_b16_t128",  KVMode::BF16, 16, 128, 0, 4, 1.5);

    model.reconfigure_kv_arena(KVMode::HAD163_3B3B, 2048, 16u);
    GraphPerf p_3b3b_b1_t128  = run_graph_bench("3b3b_b1_t128",   KVMode::HAD163_3B3B, 1, 128, 1, 8, 1.5);
    GraphPerf p_3b3b_b1_t1024 = run_graph_bench("3b3b_b1_t1024",  KVMode::HAD163_3B3B, 1, 1024, 1, 4, 0.0);
    GraphPerf p_3b3b_b16_t128 = run_graph_bench("3b3b_b16_t128",  KVMode::HAD163_3B3B, 16, 128, 0, 4, 1.5);

    model.reconfigure_kv_arena(KVMode::HAD163_3B2B, 2048, 16u);
    GraphPerf p_3b2b_b1_t128  = run_graph_bench("3b2b_b1_t128",   KVMode::HAD163_3B2B, 1, 128, 1, 8, 1.5);
    GraphPerf p_3b2b_b16_t128 = run_graph_bench("3b2b_b16_t128",  KVMode::HAD163_3B2B, 16, 128, 0, 4, 1.5);

    model.reconfigure_kv_arena(KVMode::V720_64B, 2048, 16u);
    GraphPerf p_v720_b1_t128  = run_graph_bench("v720_b1_t128",   KVMode::V720_64B, 1, 128, 1, 8, 1.5);
    GraphPerf p_v720_b16_t128 = run_graph_bench("v720_b16_t128",  KVMode::V720_64B, 16, 128, 0, 4, 1.5);

    // Long-context t=16384 B=1 speedup comparison (BF16 vs 3b3b vs 3b2b) with 100 Hz NVML validation
    model.reconfigure_kv_arena(KVMode::BF16, 16384, 1u);
    GraphPerf p_bf16_b1_t16k = run_graph_bench("bf16_b1_t16k", KVMode::BF16, 1, 16384, 1, 4, 1.5);
    model.reconfigure_kv_arena(KVMode::HAD163_3B3B, 16384, 1u);
    GraphPerf p_3b3b_b1_t16k = run_graph_bench("3b3b_b1_t16k", KVMode::HAD163_3B3B, 1, 16384, 1, 4, 1.5);
    model.reconfigure_kv_arena(KVMode::HAD163_3B2B, 16384, 1u);
    GraphPerf p_3b2b_b1_t16k = run_graph_bench("3b2b_b1_t16k", KVMode::HAD163_3B2B, 1, 16384, 1, 4, 1.5);

    nvml.shutdown();

    // Restore 3b3b 2048x16 arena for full IRIS tamper, live DED rollback, and 1,000-step dynamic alloc checks
    model.reconfigure_kv_arena(KVMode::HAD163_3B3B, 2048, 16u);

    // Verify 100% full-payload GPU IRIS post-bench + prove live far-offset tamper trap on BOTH d_u1_u4 and d_u1_sc_ecc!
    verify_full_iris_gpu("post_bench_full");
    int live_iris_full_trap = 0;
    {
        bool u4_caught = false, sc_caught = false;
        const size_t far_u4_idx = std::min<size_t>(size_t(model.hdr.total_u4_groups) - 10ULL, 37500000ULL);
        uint4 orig_u4{}, bad_u4{};
        CUDA_CHECK(cudaMemcpy(&orig_u4, model.d_u1_u4 + far_u4_idx, sizeof(uint4), cudaMemcpyDeviceToHost));
        bad_u4 = orig_u4; bad_u4.z ^= 0xA5A55A5Au;
        CUDA_CHECK(cudaMemcpy(model.d_u1_u4 + far_u4_idx, &bad_u4, sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(model.d_can, 0, sizeof(HoloSphereRazorCanary64)));
        iris_full_reset_sm86<<<1, 1, 0, st>>>(model.d_can);
        iris_full_accum_sm86<<<136, 256, 0, st>>>(model.d_iris_full_segs, model.n_iris_full_segs, model.d_can);
        iris_full_finalize_sm86<<<1, 128, 0, st>>>(model.hdr.iris_full_device_fmix32, 1, model.d_can);
        CUDA_CHECK(cudaStreamSynchronize(st));
        HoloSphereRazorCanary64 hc_t1{};
        CUDA_CHECK(cudaMemcpy(&hc_t1, model.d_can, sizeof(hc_t1), cudaMemcpyDeviceToHost));
        if (hc_t1.iris_mismatch_count_u32 == 1u && hc_t1.poisoned == 1u) u4_caught = true;
        CUDA_CHECK(cudaMemcpy(model.d_u1_u4 + far_u4_idx, &orig_u4, sizeof(uint4), cudaMemcpyHostToDevice));

        const size_t far_sc_idx = std::min<size_t>(size_t(model.hdr.total_u4_groups) - 5ULL, 30000000ULL);
        uint32_t orig_sc = 0u, bad_sc = 0u;
        CUDA_CHECK(cudaMemcpy(&orig_sc, model.d_u1_sc_ecc + far_sc_idx, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        bad_sc = orig_sc ^ 0x00800001u;
        CUDA_CHECK(cudaMemcpy(model.d_u1_sc_ecc + far_sc_idx, &bad_sc, sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(model.d_can, 0, sizeof(HoloSphereRazorCanary64)));
        iris_full_reset_sm86<<<1, 1, 0, st>>>(model.d_can);
        iris_full_accum_sm86<<<136, 256, 0, st>>>(model.d_iris_full_segs, model.n_iris_full_segs, model.d_can);
        iris_full_finalize_sm86<<<1, 128, 0, st>>>(model.hdr.iris_full_device_fmix32, 1, model.d_can);
        CUDA_CHECK(cudaStreamSynchronize(st));
        HoloSphereRazorCanary64 hc_t2{};
        CUDA_CHECK(cudaMemcpy(&hc_t2, model.d_can, sizeof(hc_t2), cudaMemcpyDeviceToHost));
        if (hc_t2.iris_mismatch_count_u32 == 1u && hc_t2.poisoned == 1u) sc_caught = true;
        CUDA_CHECK(cudaMemcpy(model.d_u1_sc_ecc + far_sc_idx, &orig_sc, sizeof(uint32_t), cudaMemcpyHostToDevice));
        if (u4_caught && sc_caught) live_iris_full_trap = 1;
        verify_full_iris_gpu("post_tamper_restore");
    }

    // Live loaded-model arbitrary-(B, t) DED rollback tests in 3b3b KV mode: B=1 at t=100 AND B=16 at t=5!
    auto test_live_ded_rollback = [&](int B_test, int t_test) -> int {
        CUDA_CHECK(cudaMemset(model.d_p5, 0, model.p5_bytes));
        CUDA_CHECK(cudaMemset(model.d_hid, 0, size_t(B_test) * QWEN2_HIDDEN_SIZE * sizeof(float)));
        CUDA_CHECK(cudaMemset(model.d_can, 0, sizeof(HoloSphereRazorCanary64)));
        std::vector<int32_t> hpos(B_test, t_test), htok(B_test, 500 + t_test);
        CUDA_CHECK(cudaMemcpy(model.d_pos, hpos.data(), B_test * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(model.d_tok_ids, htok.data(), B_test * sizeof(int32_t), cudaMemcpyHostToDevice));
        model.snapshot_state(st, B_test);
        model.emit_step_dyn(st, rot_mode, KVMode::HAD163_3B3B, B_test, (B_test == 1) ? 1 : 0, 1, model.hdr.iris_step_device_fmix32, 1);
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::vector<float> ref_lg(size_t(B_test) * QWEN2_VOCAB_SIZE);
        CUDA_CHECK(cudaMemcpy(ref_lg.data(), model.d_logits, ref_lg.size() * sizeof(float), cudaMemcpyDeviceToHost));
        model.rollback_state(st, B_test);
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::vector<float> snap_hid(size_t(B_test) * QWEN2_HIDDEN_SIZE);
        CUDA_CHECK(cudaMemcpy(snap_hid.data(), model.d_hid, snap_hid.size() * sizeof(float), cudaMemcpyDeviceToHost));
        model.snapshot_state(st, B_test);
        const auto& l1q = model.linears[model.layers[1].lin_q];
        uint4 orig_w{}, bad_w{};
        CUDA_CHECK(cudaMemcpy(&orig_w, model.d_u1_u4 + l1q.group_offset, sizeof(uint4), cudaMemcpyDeviceToHost));
        bad_w = orig_w; bad_w.x ^= 0x00100004u;
        CUDA_CHECK(cudaMemcpy(model.d_u1_u4 + l1q.group_offset, &bad_w, sizeof(uint4), cudaMemcpyHostToDevice));
        model.emit_step_dyn(st, rot_mode, KVMode::HAD163_3B3B, B_test, (B_test == 1) ? 1 : 0, 1, model.hdr.iris_step_device_fmix32, 1);
        CUDA_CHECK(cudaStreamSynchronize(st));
        HoloSphereRazorCanary64 hcan{};
        std::vector<float> ded_lg(size_t(B_test) * QWEN2_VOCAB_SIZE, -1.0f);
        CUDA_CHECK(cudaMemcpy(&hcan, model.d_can, sizeof(hcan), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ded_lg.data(), model.d_logits, ded_lg.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double mz = 0.0;
        for (float v : ded_lg) mz = std::max(mz, std::fabs(double(v)));
        model.rollback_state(st, B_test);
        CUDA_CHECK(cudaMemcpy(model.d_u1_u4 + l1q.group_offset, &orig_w, sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::vector<float> rb_hid(size_t(B_test) * QWEN2_HIDDEN_SIZE);
        CUDA_CHECK(cudaMemcpy(rb_hid.data(), model.d_hid, rb_hid.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const bool rb_exact = (std::memcmp(snap_hid.data(), rb_hid.data(), snap_hid.size() * sizeof(float)) == 0);
        if (hcan.ded_cnt == 0u || hcan.poisoned == 0u || mz != 0.0 || !rb_exact) return 0;
        model.emit_step_dyn(st, rot_mode, KVMode::HAD163_3B3B, B_test, (B_test == 1) ? 1 : 0, 1, model.hdr.iris_step_device_fmix32, 1);
        CUDA_CHECK(cudaStreamSynchronize(st));
        verify_canary(B_test == 1 ? "rb_b1_cont" : "rb_b16_cont", model.hdr.iris_step_device_fmix32, true, true);
        std::vector<float> cont_lg(size_t(B_test) * QWEN2_VOCAB_SIZE);
        CUDA_CHECK(cudaMemcpy(cont_lg.data(), model.d_logits, cont_lg.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double cd = 0.0;
        for (size_t j = 0; j < cont_lg.size(); ++j) cd = std::max(cd, std::fabs(double(cont_lg[j]) - double(ref_lg[j])));
        return (cd == 0.0) ? 1 : 0;
    };
    const int loaded_ded_rb_b1 = test_live_ded_rollback(1, 100);
    const int loaded_ded_rb_b16 = test_live_ded_rollback(16, 5);

    // 1,000-step 0-byte dynamic VRAM allocation check in 3b3b
    int64_t dynamic_vram_delta = 0;
    {
        size_t fb = 0, fa = 0, tm = 0;
        int32_t pos_g = 0, tok_g = int32_t(QWEN2_BOS_TOKEN_ID);
        CUDA_CHECK(cudaMemcpy(model.d_pos, &pos_g, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(model.d_tok_ids, &tok_g, sizeof(int32_t), cudaMemcpyHostToDevice));
        cudaGraph_t graph; cudaGraphExec_t exec;
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        model.emit_step_dyn(st, rot_mode, KVMode::HAD163_3B3B, 1, 1, 1, model.hdr.iris_step_device_fmix32, 1);
        CUDA_CHECK(cudaStreamEndCapture(st, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
        CUDA_CHECK(cudaGraphLaunch(exec, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaMemGetInfo(&fb, &tm));
        CUDA_CHECK(cudaMemset(model.d_can, 0, sizeof(HoloSphereRazorCanary64)));
        for (int step = 0; step < 1000; ++step) {
            int32_t adv_pos = step % 128;
            int32_t adv_tok = (adv_pos == 0) ? int32_t(QWEN2_BOS_TOKEN_ID) : (100 + (step % 500));
            CUDA_CHECK(cudaMemcpyAsync(model.d_pos, &adv_pos, sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(model.d_tok_ids, &adv_tok, sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaGraphLaunch(exec, st));
        }
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaMemGetInfo(&fa, &tm));
        dynamic_vram_delta = int64_t(fb) - int64_t(fa);
        verify_canary("dyn_1k", model.hdr.iris_step_device_fmix32, true, true);
        CUDA_CHECK(cudaGraphExecDestroy(exec)); CUDA_CHECK(cudaGraphDestroy(graph));
    }

    // Static arena checks: B=1 @ 128K (3b3b <= 2,200 MiB) + B=16 @ 32K (3b3b <= 5,939.2 MiB) + B=16 @ 128K rejected
    const auto lay_bf16_b1_128k  = compute_qwen2_v3_arena_layout(QWEN2_EXT_CTX_128K, 1u, model.hdr.total_u4_groups, model.hdr.total_mxfp8_groups, KVMode::BF16);
    const auto lay_3b3b_b1_128k  = compute_qwen2_v3_arena_layout(QWEN2_EXT_CTX_128K, 1u, model.hdr.total_u4_groups, model.hdr.total_mxfp8_groups, KVMode::HAD163_3B3B);
    const auto lay_3b2b_b1_128k  = compute_qwen2_v3_arena_layout(QWEN2_EXT_CTX_128K, 1u, model.hdr.total_u4_groups, model.hdr.total_mxfp8_groups, KVMode::HAD163_3B2B);
    const auto lay_v720_b1_128k  = compute_qwen2_v3_arena_layout(QWEN2_EXT_CTX_128K, 1u, model.hdr.total_u4_groups, model.hdr.total_mxfp8_groups, KVMode::V720_64B);
    const auto lay_3b3b_b16_32k  = compute_qwen2_v3_arena_layout(QWEN2_NATIVE_CTX, 16u, model.hdr.total_u4_groups, model.hdr.total_mxfp8_groups, KVMode::HAD163_3B3B);
    const auto lay_3b3b_b16_128k = compute_qwen2_v3_arena_layout(QWEN2_EXT_CTX_128K, 16u, model.hdr.total_u4_groups, model.hdr.total_mxfp8_groups, KVMode::HAD163_3B3B);
    const bool arena_b16_128k_rejected = !validate_qwen2_v3_arena_budget(lay_3b3b_b16_128k, MAX_ARENA_VRAM_MIB);
    if (!validate_qwen2_v3_arena_budget(lay_3b3b_b1_128k, MAX_128K_3B3B_VRAM_MIB) ||
        !validate_qwen2_v3_arena_budget(lay_3b3b_b16_32k, MAX_ARENA_VRAM_MIB) ||
        !arena_b16_128k_rejected) {
        std::fprintf(stderr, "FAIL: arena budget check in main\n");
        return 3;
    }

    // Live B=1 @ 128K in 3b3b (pos=32767, pos=131071 verified; pos=131072 OOB rejected)
    model.reconfigure_kv_arena(KVMode::HAD163_3B3B, int(QWEN2_EXT_CTX_128K), 1u);
    bool pos32767_ok = false, pos131071_ok = false, pos131072_rejected = false;
    for (int pos_val : {int(QWEN2_NATIVE_CTX - 1u), int(QWEN2_EXT_CTX_128K - 1u)}) {
        int tok_val = 42;
        CUDA_CHECK(cudaMemcpy(model.d_pos, &pos_val, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(model.d_tok_ids, &tok_val, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(model.d_can, 0, sizeof(HoloSphereRazorCanary64)));
        model.emit_step_dyn(st, rot_mode, KVMode::HAD163_3B3B, 1, 1, 1, model.hdr.iris_step_device_fmix32, 1);
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::vector<float> hlog(QWEN2_VOCAB_SIZE);
        CUDA_CHECK(cudaMemcpy(hlog.data(), model.d_logits, hlog.size() * sizeof(float), cudaMemcpyDeviceToHost));
        bool all_fin = true;
        for (float v : hlog) if (!std::isfinite(v)) all_fin = false;
        if (!all_fin) return 3;
        verify_canary(pos_val > 40000 ? "128k_pos131071" : "32k_pos32767", model.hdr.iris_step_device_fmix32, true, true);
        if (pos_val == int(QWEN2_NATIVE_CTX - 1u)) pos32767_ok = true;
        if (pos_val == int(QWEN2_EXT_CTX_128K - 1u)) pos131071_ok = true;
    }
    {
        int bad_pos = int(QWEN2_EXT_CTX_128K), tok_val = 42;
        CUDA_CHECK(cudaMemcpy(model.d_pos, &bad_pos, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(model.d_tok_ids, &tok_val, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(model.d_can, 0, sizeof(HoloSphereRazorCanary64)));
        model.emit_step_dyn(st, rot_mode, KVMode::HAD163_3B3B, 1, 1, 1, model.hdr.iris_step_device_fmix32, 1);
        CUDA_CHECK(cudaStreamSynchronize(st));
        HoloSphereRazorCanary64 hcan_oob{};
        CUDA_CHECK(cudaMemcpy(&hcan_oob, model.d_can, sizeof(hcan_oob), cudaMemcpyDeviceToHost));
        if (hcan_oob.bos_violations > 0u && hcan_oob.poisoned == 1u) pos131072_rejected = true;
    }
    size_t free_128k = 0, total_mem = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_128k, &total_mem));
    const double device_mem_b1_128k_3b3b_mib = double(total_mem - free_128k) / (1024.0 * 1024.0);

    // Live B=16 @ 32K in 3b3b (multi-batch long-context unlock on 8 GiB GPU)
    model.reconfigure_kv_arena(KVMode::HAD163_3B3B, int(QWEN2_NATIVE_CTX), 16u);
    bool b16_32k_live_ok = false;
    {
        std::vector<int32_t> hpos16(16, int(QWEN2_NATIVE_CTX - 1u)), htok16(16, 42);
        CUDA_CHECK(cudaMemcpy(model.d_pos, hpos16.data(), 16 * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(model.d_tok_ids, htok16.data(), 16 * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(model.d_can, 0, sizeof(HoloSphereRazorCanary64)));
        model.emit_step_dyn(st, rot_mode, KVMode::HAD163_3B3B, 16, 0, 1, model.hdr.iris_step_device_fmix32, 1);
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::vector<float> hlog16(16ULL * QWEN2_VOCAB_SIZE);
        CUDA_CHECK(cudaMemcpy(hlog16.data(), model.d_logits, hlog16.size() * sizeof(float), cudaMemcpyDeviceToHost));
        bool all_fin = true;
        for (float v : hlog16) if (!std::isfinite(v)) all_fin = false;
        if (!all_fin) return 3;
        verify_canary("b16_32k_pos32767", model.hdr.iris_step_device_fmix32, true, true);
        b16_32k_live_ok = true;
    }
    size_t free_b16_32k = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b16_32k, &total_mem));
    const double device_mem_b16_32k_3b3b_mib = double(total_mem - free_b16_32k) / (1024.0 * 1024.0);

    auto emit_perf_json = [](const GraphPerf& p) -> std::string {
        std::ostringstream os;
        os.setf(std::ios::fixed);
        os.precision(6);
        os << "{\"med_ms\": " << p.med_ms
           << ", \"toks\": " << p.toks
           << ", \"nvml_window_toks\": " << p.nvml_window_toks
           << ", \"nvml_avg_power_w\": " << p.avg_power_w
           << ", \"min_power_w\": " << p.min_power_w
           << ", \"peak_power_w\": " << p.peak_power_w
           << ", \"energy_j_per_tok\": " << p.energy_j_per_tok
           << ", \"energy_tok_per_j\": " << p.energy_tok_per_j
           << ", \"energy_wh_run\": " << p.energy_wh_run
           << ", \"temp_mean_c\": " << p.temp_mean_c
           << ", \"peak_temp_c\": " << p.peak_temp_c
           << ", \"nvml_hz\": " << p.nvml_hz
           << ", \"nvml_samples\": " << p.nvml_samples
           << ", \"throttle_mask\": " << p.throttle_mask
           << ", \"unknown_bits\": " << p.unknown_bits
           << ", \"telemetry_complete\": " << (p.telemetry_complete ? "true" : "false")
           << ", \"provenance_tag\": \"UNCONTROLLED_LAPTOP_NOT_CLAIMED\"}";
        return os.str();
    };

    std::ostringstream js;
    js.setf(std::ios::fixed);
    js.precision(6);
    js << "{\n";
    js << "  \"schema\": \"siliqwen.v3.sm86_bench.v1\",\n";
    js << "  \"rot_mode\": " << rot_mode << ",\n";
    js << "  \"d2d_rw_effective_gbps\": " << st_stats.rw_effective_gbps << ",\n";
    js << "  \"d2d_copy_gbps\": " << st_stats.copy_gbps << ",\n";
    js << "  \"arms\": {\n";
    js << "    \"bf16_b1_t128\": " << emit_perf_json(p_bf16_b1_t128) << ",\n";
    js << "    \"bf16_b16_t128\": " << emit_perf_json(p_bf16_b16_t128) << ",\n";
    js << "    \"3b3b_b1_t128\": " << emit_perf_json(p_3b3b_b1_t128) << ",\n";
    js << "    \"3b3b_b16_t128\": " << emit_perf_json(p_3b3b_b16_t128) << ",\n";
    js << "    \"3b2b_b1_t128\": " << emit_perf_json(p_3b2b_b1_t128) << ",\n";
    js << "    \"3b2b_b16_t128\": " << emit_perf_json(p_3b2b_b16_t128) << ",\n";
    js << "    \"v720_b1_t128\": " << emit_perf_json(p_v720_b1_t128) << ",\n";
    js << "    \"v720_b16_t128\": " << emit_perf_json(p_v720_b16_t128) << "\n";
    js << "  },\n";
    js << "  \"b1_t1024_3b3b_ms\": " << p_3b3b_b1_t1024.med_ms << ",\n";
    js << "  \"b1_t1024_3b3b_toks\": " << p_3b3b_b1_t1024.toks << ",\n";
    js << "  \"b1_t16384_bf16_ms\": " << p_bf16_b1_t16k.med_ms << ",\n";
    js << "  \"b1_t16384_bf16_toks\": " << p_bf16_b1_t16k.toks << ",\n";
    js << "  \"b1_t16384_3b3b_ms\": " << p_3b3b_b1_t16k.med_ms << ",\n";
    js << "  \"b1_t16384_3b3b_toks\": " << p_3b3b_b1_t16k.toks << ",\n";
    js << "  \"b1_t16384_3b2b_ms\": " << p_3b2b_b1_t16k.med_ms << ",\n";
    js << "  \"b1_t16384_3b2b_toks\": " << p_3b2b_b1_t16k.toks << ",\n";
    js << "  \"dynamic_vram_delta_bytes_1k\": " << dynamic_vram_delta << ",\n";
    js << "  \"arena_bf16_b1_128k_layout_mib\": " << (double(lay_bf16_b1_128k.total_arena_bytes) / (1024.0 * 1024.0)) << ",\n";
    js << "  \"arena_3b3b_b1_128k_layout_mib\": " << (double(lay_3b3b_b1_128k.total_arena_bytes) / (1024.0 * 1024.0)) << ",\n";
    js << "  \"arena_3b2b_b1_128k_layout_mib\": " << (double(lay_3b2b_b1_128k.total_arena_bytes) / (1024.0 * 1024.0)) << ",\n";
    js << "  \"arena_v720_b1_128k_layout_mib\": " << (double(lay_v720_b1_128k.total_arena_bytes) / (1024.0 * 1024.0)) << ",\n";
    js << "  \"arena_3b3b_b16_32k_layout_mib\": " << (double(lay_3b3b_b16_32k.total_arena_bytes) / (1024.0 * 1024.0)) << ",\n";
    js << "  \"device_mem_info_b1_128k_3b3b_mib\": " << device_mem_b1_128k_3b3b_mib << ",\n";
    js << "  \"device_mem_info_b16_32k_3b3b_mib\": " << device_mem_b16_32k_3b3b_mib << ",\n";
    js << "  \"b16_32k_3b3b_live_verified\": " << (b16_32k_live_ok ? "true" : "false") << ",\n";
    js << "  \"arena_b16_128k_rejected\": " << (arena_b16_128k_rejected ? "true" : "false") << ",\n";
    js << "  \"pos32767_verified\": " << (pos32767_ok ? "true" : "false") << ",\n";
    js << "  \"pos131071_verified\": " << (pos131071_ok ? "true" : "false") << ",\n";
    js << "  \"pos131072_rejected\": " << (pos131072_rejected ? "true" : "false") << ",\n";
    js << "  \"secded_b1_sec\": " << st_stats.sec_b1 << ",\n";
    js << "  \"secded_b16_sec\": " << st_stats.sec_b16 << ",\n";
    js << "  \"secded_ecc_sec\": " << st_stats.ecc_sec << ",\n";
    js << "  \"selftest_secded_ded\": " << st_stats.ded_b1 << ",\n";
    js << "  \"loaded_ded_rollback_b1\": " << loaded_ded_rb_b1 << ",\n";
    js << "  \"loaded_ded_rollback_b16\": " << loaded_ded_rb_b16 << ",\n";
    js << "  \"iris_fmix32_trap\": " << st_stats.iris_trap << ",\n";
    js << "  \"iris_full_trap\": " << (st_stats.iris_full_trap == 1 && live_iris_full_trap == 1 ? 1 : 0) << ",\n";
    js << "  \"mxfp8_secded_sec\": " << st_stats.mxfp8_data_sec << ",\n";
    js << "  \"mxfp8_scale_secded_sec\": " << st_stats.mxfp8_scale_sec << ",\n";
    js << "  \"bos_multi_row_trap\": " << st_stats.bos_trap << ",\n";
    js << "  \"pos_oob_trap\": " << st_stats.pos_oob_trap << ",\n";
    js << "  \"kv_3b3b_rt\": " << st_stats.kv_3b3b_rt << ",\n";
    js << "  \"kv_3b2b_rt\": " << st_stats.kv_3b2b_rt << ",\n";
    js << "  \"kv_v720_rt\": " << st_stats.kv_v720_rt << ",\n";
    js << "  \"kv_oob_trap\": " << st_stats.kv_oob_trap << ",\n";
    js << "  \"iris_poisoned\": " << live_poisoned_sum << ",\n";
    js << "  \"iris_mismatch_cnt\": " << live_iris_mismatch_sum << ",\n";
    js << "  \"bos_violations_cnt\": " << live_bos_sum << ",\n";
    js << "  \"secded_sec_cnt\": " << live_sec_cnt_sum << ",\n";
    js << "  \"secded_ded_cnt\": " << live_ded_cnt_sum << ",\n";
    js << "  \"canary_step_ctr_last\": " << last_step_ctr_obs << ",\n";
    js << "  \"canary_checksum_ok\": " << (last_checksum_ok ? "true" : "false") << "\n";
    js << "}\n";

    if (!cfg.out_json.empty()) {
        std::ofstream oj(cfg.out_json);
        oj << js.str();
        oj.close();
    } else {
        std::cout << js.str();
    }

    model.free_all();
    CUDA_CHECK(cudaStreamDestroy(st));
    return 0;
}
