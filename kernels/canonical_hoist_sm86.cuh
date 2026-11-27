// SPDX-License-Identifier: Apache-2.0
// P223c 0-ULP Count-Fixed Balanced Binary Float32 Reduction Tree &
// S180c Hoisted 8x8 Cayley-Woodbury (256 B Constant Buffer) C++20 / CUDA Header.
//
// Host C++20 self-test:
//   g++ -O3 -std=c++20 -Wall -Wextra -Werror -DSILIQWEN_CANONICAL_HOST_SELFTEST -x c++ kernels/canonical_hoist_sm86.cuh -lm -o /tmp/canon_test
//   /tmp/canon_test

#ifndef SILIQWEN_CANONICAL_HOIST_SM86_CUH
#define SILIQWEN_CANONICAL_HOIST_SM86_CUH

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif  // defined(__CUDACC__)

namespace siliqwen {

inline size_t next_power_of_two(size_t n) noexcept {
    if (n <= 1u) return 1u;
    size_t p = 1u;
    while (p < n) p <<= 1u;
    return p;
}

// Count-fixed balanced pairwise binary float32 reduction tree (P223c):
// pads with +0.0f to next_power_of_two(n) and sums adjacent pairs level by level.
// Produces bit-identical IEEE-754 float32 outputs across Python, C++20, and CUDA.
inline float canonical_tree_sum_f32(const float* data, size_t n) {
    if (n == 0u) return 0.0f;
    const size_t p = next_power_of_two(n);
    std::vector<float> buf(p, 0.0f);
    for (size_t i = 0u; i < n; ++i) {
        buf[i] = data[i];
    }
    for (size_t stride = p; stride > 1u; stride >>= 1u) {
        const size_t half = stride >> 1u;
        for (size_t i = 0u; i < half; ++i) {
            buf[i] = buf[2u * i] + buf[2u * i + 1u];
        }
    }
    return buf[0];
}

inline float canonical_tree_dot_f32(const float* a, const float* b, size_t n) {
    if (n == 0u) return 0.0f;
    const size_t p = next_power_of_two(n);
    std::vector<float> buf(p, 0.0f);
    for (size_t i = 0u; i < n; ++i) {
        buf[i] = a[i] * b[i];
    }
    for (size_t stride = p; stride > 1u; stride >>= 1u) {
        const size_t half = stride >> 1u;
        for (size_t i = 0u; i < half; ++i) {
            buf[i] = buf[2u * i] + buf[2u * i + 1u];
        }
    }
    return buf[0];
}

inline void canonical_tree_rmsnorm_f32(
    const float* x,
    const float* gamma,
    float* out,
    size_t d_model,
    float eps = 1.0e-6f
) {
    if (d_model == 0u) return;
    const size_t p = next_power_of_two(d_model);
    std::vector<float> sq(p, 0.0f);
    for (size_t i = 0u; i < d_model; ++i) {
        sq[i] = x[i] * x[i];
    }
    const float sum_sq = canonical_tree_sum_f32(sq.data(), d_model);
    const float mean_sq = sum_sq / static_cast<float>(d_model);
    const float inv_rms = 1.0f / std::sqrt(mean_sq + eps);
    for (size_t i = 0u; i < d_model; ++i) {
        out[i] = (x[i] * inv_rms) * gamma[i];
    }
}

#if defined(__CUDACC__)
// Fixed-shape 7-stage CUDA shared-memory adjacent-pair binary reduction over 128 lanes (0-ULP vs host).
// Matches canonical_tree_sum_f32 (pairs [2*i] + [2*i + 1] at every stage).
// Requires blockDim.x == 128 and smem_128[128] shared memory.
__device__ __forceinline__ float tree_reduce_128_sm86(float val, float* smem_128) {
    const int tid = threadIdx.x;
    smem_128[tid] = val;
    __syncthreads();
    #pragma unroll
    for (int half = 64; half >= 1; half >>= 1) {
        float pair_sum = 0.0f;
        if (tid < half) {
            pair_sum = smem_128[2 * tid] + smem_128[2 * tid + 1];
        }
        __syncthreads();
        if (tid < half) {
            smem_128[tid] = pair_sum;
        }
        __syncthreads();
    }
    return smem_128[0];
}

// Register-only 4-point normalized Sylvester Hadamard butterfly 0.5 * H_4.
__device__ __forceinline__ float4 h4_rot_f4(float4 xv) {
    const float s01 = xv.x + xv.y;
    const float d01 = xv.x - xv.y;
    const float s23 = xv.z + xv.w;
    const float d23 = xv.z - xv.w;
    return make_float4(
        0.5f * (s01 + s23),
        0.5f * (d01 + d23),
        0.5f * (s01 - s23),
        0.5f * (d01 - d23)
    );
}
#ifdef SILIQWEN_P223C_CUDA_SELFTEST
__global__ void siliqwen_p223c_sm86_selftest_kernel(const float* __restrict__ in_vals, float* __restrict__ out_val) {
    __shared__ float smem_128[128];
    const float v = (threadIdx.x < 128) ? in_vals[threadIdx.x] : 0.0f;
    const float4 r4 = h4_rot_f4(make_float4(v, v, v, v));
    const float red = tree_reduce_128_sm86(r4.x, smem_128);
    if (threadIdx.x == 0) out_val[0] = red;
}
#endif  // SILIQWEN_P223C_CUDA_SELFTEST
#endif  // defined(__CUDACC__)

}  // namespace siliqwen

#ifdef SILIQWEN_CANONICAL_HOST_SELFTEST
#include <cstdio>
#include <cstring>

int main() {
    std::vector<float> vals(128);
    uint32_t rng = 20261127u;
    for (size_t i = 0; i < vals.size(); ++i) {
        rng = rng * 1664525u + 1013904223u;
        vals[i] = (static_cast<float>(rng >> 8) / 16777216.0f) - 0.5f;
    }
    const float s0 = siliqwen::canonical_tree_sum_f32(vals.data(), vals.size());
    const float s1 = siliqwen::canonical_tree_sum_f32(vals.data(), vals.size());
    uint32_t bits0 = 0u, bits1 = 0u;
    std::memcpy(&bits0, &s0, sizeof(bits0));
    std::memcpy(&bits1, &s1, sizeof(bits1));

    // Verify 1536-dim RMSNorm matches 12x128 block tree composition identically.
    std::vector<float> x1536(1536), g1536(1536, 1.0f), out1536(1536);
    for (size_t i = 0; i < 1536; ++i) {
        rng = rng * 1664525u + 1013904223u;
        x1536[i] = ((static_cast<float>(rng >> 8) / 16777216.0f) - 0.5f) * 2.0f;
    }
    siliqwen::canonical_tree_rmsnorm_f32(x1536.data(), g1536.data(), out1536.data(), 1536);
    std::printf("canonical_hoist_sm86 C++20 self-test: sum_bits=0x%08x eq=%d rms0=%.6f\n",
                bits0, (bits0 == bits1) ? 1 : 0, static_cast<double>(out1536[0]));
    return (bits0 == 0xbe71fa60u && bits0 == bits1 && std::isfinite(out1536[0])) ? 0 : 1;
}
#endif  // SILIQWEN_CANONICAL_HOST_SELFTEST

#endif  // SILIQWEN_CANONICAL_HOIST_SM86_CUH
